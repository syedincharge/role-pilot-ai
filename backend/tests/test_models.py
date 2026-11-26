"""Schema tests. Needs the db up and migrated: alembic upgrade head.

Every test runs inside a transaction that is rolled back, so the tests leave
no rows behind and can run in any order.
"""

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_engine
from app.loops import selector_loop_factory
from app.models import EMBEDDING_DIMENSIONS, Base, Candidate, Job, ResumeChunk, User


def run[T](coro: Awaitable[T]) -> T:
    """Run one coroutine on a loop psycopg accepts (see app/loops.py)."""
    return asyncio.run(coro, loop_factory=selector_loop_factory())


def in_rolled_back_session[T](work: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Run `work` against the real database, then undo everything.

    The session is bound to an outer transaction we never commit, so even
    session.commit() inside `work` only flushes to that transaction.
    """

    async def go() -> T:
        async with get_engine().connect() as connection:
            transaction = await connection.begin()
            session = AsyncSession(bind=connection, expire_on_commit=False)
            try:
                return await work(session)
            finally:
                await session.close()
                await transaction.rollback()

    return run(go())


def make_fixtures(session: AsyncSession) -> Callable[[], Awaitable[Candidate]]:
    """Insert user -> job -> candidate and return the candidate."""

    async def build() -> Candidate:
        user = User(email="recruiter@example.com", full_name="Ada Recruiter")
        session.add(user)
        await session.flush()

        job = Job(owner_id=user.id, title="Senior Python Engineer", description="FastAPI, Postgres")
        session.add(job)
        await session.flush()

        candidate = Candidate(job_id=job.id, full_name="Grace Dev", resume_text="10 years Python")
        session.add(candidate)
        await session.flush()
        return candidate

    return build


def test_all_four_tables_exist() -> None:
    async def go() -> list[str]:
        async with get_engine().connect() as connection:
            return await connection.run_sync(lambda c: inspect(c).get_table_names())

    tables = run(go())
    for expected in ("users", "jobs", "candidates", "resume_chunks"):
        assert expected in tables, f"{expected} missing - did you run `alembic upgrade head`?"


def test_models_match_the_database() -> None:
    """Guards the classic drift: a model edited without a new migration."""

    async def go() -> list:
        from alembic.autogenerate import compare_metadata
        from alembic.migration import MigrationContext

        async with get_engine().connect() as connection:
            return await connection.run_sync(
                lambda c: compare_metadata(
                    MigrationContext.configure(c, opts={"compare_type": True}),
                    Base.metadata,
                )
            )

    diff = run(go())
    assert diff == [], f"models and database disagree, generate a migration: {diff}"


def test_insert_and_read_back_the_whole_graph() -> None:
    async def work(session: AsyncSession) -> tuple[str, str]:
        candidate = await make_fixtures(session)()
        loaded = await session.get(Candidate, candidate.id)
        assert loaded is not None
        job = await session.get(Job, loaded.job_id)
        assert job is not None
        owner = await session.get(User, job.owner_id)
        assert owner is not None
        return job.title, owner.email

    title, email = in_rolled_back_session(work)
    assert title == "Senior Python Engineer"
    assert email == "recruiter@example.com"


def test_job_status_defaults_to_open() -> None:
    """server_default means Postgres fills it, so we must re-read to see it."""

    async def work(session: AsyncSession) -> str:
        user = User(email="d@example.com", full_name="D")
        session.add(user)
        await session.flush()
        job = Job(owner_id=user.id, title="T", description="D")
        session.add(job)
        await session.flush()
        await session.refresh(job)
        return job.status

    assert in_rolled_back_session(work) == "open"


def test_duplicate_chunk_index_is_rejected() -> None:
    """The unique constraint stops a re-embed creating a second chunk 0."""

    async def work(session: AsyncSession) -> None:
        candidate = await make_fixtures(session)()
        vector = [0.1] * EMBEDDING_DIMENSIONS
        session.add(
            ResumeChunk(candidate_id=candidate.id, chunk_index=0, content="a", embedding=vector)
        )
        await session.flush()
        # begin_nested() is a SAVEPOINT: the IntegrityError rolls back only
        # this block, so the surrounding transaction stays usable. Without it
        # Postgres aborts everything and the outer rollback warns.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    ResumeChunk(
                        candidate_id=candidate.id, chunk_index=0, content="b", embedding=vector
                    )
                )

    in_rolled_back_session(work)


def test_deleting_a_candidate_cascades_to_chunks() -> None:
    """ON DELETE CASCADE is enforced by Postgres, not by Python."""

    async def work(session: AsyncSession) -> int:
        candidate = await make_fixtures(session)()
        session.add(
            ResumeChunk(
                candidate_id=candidate.id,
                chunk_index=0,
                content="x",
                embedding=[0.2] * EMBEDDING_DIMENSIONS,
            )
        )
        await session.flush()

        await session.execute(
            Candidate.__table__.delete().where(Candidate.id == candidate.id)
        )
        remaining = await session.execute(
            select(func.count()).select_from(ResumeChunk).where(
                ResumeChunk.candidate_id == candidate.id
            )
        )
        return remaining.scalar_one()

    assert in_rolled_back_session(work) == 0


def test_cosine_similarity_search_ranks_the_nearest_chunk_first() -> None:
    """The point of the whole schema: find the chunk closest to a query vector.

    Uses distinct unit vectors on different axes so the expected order is
    arithmetic, not a guess. `.cosine_distance()` comes from pgvector and
    compiles to the `<=>` operator, which is what the HNSW index serves.
    """

    def unit_vector(axis: int) -> list[float]:
        vector = [0.0] * EMBEDDING_DIMENSIONS
        vector[axis] = 1.0
        return vector

    async def work(session: AsyncSession) -> list[str]:
        candidate = await make_fixtures(session)()
        session.add_all(
            [
                ResumeChunk(
                    candidate_id=candidate.id,
                    chunk_index=index,
                    content=content,
                    embedding=unit_vector(index),
                )
                for index, content in enumerate(["kubernetes", "pytorch", "accounting"])
            ]
        )
        await session.flush()

        # Query vector identical to chunk 1 ("pytorch"), so it must rank first.
        query = unit_vector(1)
        rows = await session.execute(
            select(ResumeChunk.content)
            .where(ResumeChunk.candidate_id == candidate.id)
            .order_by(ResumeChunk.embedding.cosine_distance(query))
            .limit(3)
        )
        return list(rows.scalars())

    ranked = in_rolled_back_session(work)
    assert ranked[0] == "pytorch", f"nearest chunk should rank first, got {ranked}"
    assert len(ranked) == 3


def test_embedding_rejects_the_wrong_number_of_dimensions() -> None:
    """vector(1536) is a fixed width: a 3-float embedding must not be stored."""

    async def work(session: AsyncSession) -> None:
        candidate = await make_fixtures(session)()
        with pytest.raises(Exception) as caught:
            async with session.begin_nested():
                session.add(
                    ResumeChunk(
                        candidate_id=candidate.id,
                        chunk_index=0,
                        content="too short",
                        embedding=[0.1, 0.2, 0.3],
                    )
                )
                await session.flush()
        assert "dimension" in str(caught.value).lower()

    in_rolled_back_session(work)
