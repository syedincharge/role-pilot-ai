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
from app.models import EMBEDDING_DIMENSIONS, Base, Candidate, Job, ResumeChunk, User, include_name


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

        candidate = Candidate(
            job_id=job.id,
            full_name="Grace Dev",
            resume_text="10 years Python",
            file_name="grace-dev.pdf",
            file_hash="0" * 64,
            file_path="uploads/1/" + "0" * 64 + ".pdf",
        )
        session.add(candidate)
        await session.flush()
        return candidate

    return build


def make_chunk(
    *,
    candidate_id: int,
    chunk_index: int,
    content: str,
    embedding: list[float],
    page: int = 1,
    section: str = "experience",
    skills: list[str] | None = None,
) -> ResumeChunk:
    """A ResumeChunk with `page` and `section` defaulted.

    Step 4 made both NOT NULL so a citation can name a page. These tests are
    about chunk_index, embeddings, skills and tsv, so they take the defaults
    rather than restating them twelve times; a test that cares passes its own.
    """
    optional = {} if skills is None else {"skills": skills}
    return ResumeChunk(
        candidate_id=candidate_id,
        chunk_index=chunk_index,
        content=content,
        embedding=embedding,
        page=page,
        section=section,
        **optional,
    )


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
                    MigrationContext.configure(
                        c,
                        opts={"compare_type": True, "include_name": include_name},
                    ),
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
            make_chunk(candidate_id=candidate.id, chunk_index=0, content="a", embedding=vector)
        )
        await session.flush()
        # begin_nested() is a SAVEPOINT: the IntegrityError rolls back only
        # this block, so the surrounding transaction stays usable. Without it
        # Postgres aborts everything and the outer rollback warns.
        with pytest.raises(IntegrityError):
            async with session.begin_nested():
                session.add(
                    make_chunk(
                        candidate_id=candidate.id, chunk_index=0, content="b", embedding=vector
                    )
                )

    in_rolled_back_session(work)


def test_deleting_a_candidate_cascades_to_chunks() -> None:
    """ON DELETE CASCADE is enforced by Postgres, not by Python."""

    async def work(session: AsyncSession) -> int:
        candidate = await make_fixtures(session)()
        session.add(
            make_chunk(
                candidate_id=candidate.id,
                chunk_index=0,
                content="x",
                embedding=[0.2] * EMBEDDING_DIMENSIONS,
            )
        )
        await session.flush()

        await session.execute(Candidate.__table__.delete().where(Candidate.id == candidate.id))
        remaining = await session.execute(
            select(func.count())
            .select_from(ResumeChunk)
            .where(ResumeChunk.candidate_id == candidate.id)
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
                make_chunk(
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
                    make_chunk(
                        candidate_id=candidate.id,
                        chunk_index=0,
                        content="too short",
                        embedding=[0.1, 0.2, 0.3],
                    )
                )
                await session.flush()
        assert "dimension" in str(caught.value).lower()

    in_rolled_back_session(work)


def test_skills_defaults_to_an_empty_array_not_null() -> None:
    """server_default='{}' keeps `skills @> ARRAY[...]` two-valued.

    If skills were nullable, a chunk with no extracted skills would make every
    containment filter return NULL for that row rather than false - which
    reads the same in a WHERE clause but not inside NOT or a CASE.
    """

    async def work(session: AsyncSession) -> list[str]:
        candidate = await make_fixtures(session)()
        chunk = make_chunk(
            candidate_id=candidate.id,
            chunk_index=0,
            content="no skills named here",
            embedding=[0.1] * EMBEDDING_DIMENSIONS,
        )
        session.add(chunk)
        await session.flush()
        await session.refresh(chunk)
        return chunk.skills

    assert in_rolled_back_session(work) == []


def test_skills_containment_filter_needs_no_cast() -> None:
    """The reason skills is text[] and not varchar(n)[].

    `varchar(100)[] @> text[]` has no operator in Postgres, so this exact
    query would fail with "operator does not exist" if the column type ever
    regressed to String(n).
    """

    async def work(session: AsyncSession) -> list[int]:
        candidate = await make_fixtures(session)()
        session.add_all(
            [
                make_chunk(
                    candidate_id=candidate.id,
                    chunk_index=0,
                    content="streaming on Kafka",
                    embedding=[0.1] * EMBEDDING_DIMENSIONS,
                    skills=["Kafka", "Kubernetes"],
                ),
                make_chunk(
                    candidate_id=candidate.id,
                    chunk_index=1,
                    content="Django monolith",
                    embedding=[0.2] * EMBEDDING_DIMENSIONS,
                    skills=["Django"],
                ),
            ]
        )
        await session.flush()

        found = await session.execute(
            select(ResumeChunk.chunk_index)
            .where(ResumeChunk.candidate_id == candidate.id)
            .where(ResumeChunk.skills.contains(["Kafka"]))
            .order_by(ResumeChunk.chunk_index)
        )
        return list(found.scalars())

    assert in_rolled_back_session(work) == [0]


def test_tsv_is_generated_by_postgres_and_follows_content() -> None:
    """We never write tsv. The database derives it, on insert and on update."""

    async def work(session: AsyncSession) -> tuple[str, str]:
        candidate = await make_fixtures(session)()
        chunk = make_chunk(
            candidate_id=candidate.id,
            chunk_index=0,
            content="Built streaming services on Kafka",
            embedding=[0.1] * EMBEDDING_DIMENSIONS,
        )
        session.add(chunk)
        await session.flush()

        read = await session.execute(select(ResumeChunk.tsv).where(ResumeChunk.id == chunk.id))
        on_insert = read.scalar_one()

        await session.execute(
            ResumeChunk.__table__.update()
            .where(ResumeChunk.id == chunk.id)
            .values(content="Rewrote it all in Terraform")
        )
        read = await session.execute(select(ResumeChunk.tsv).where(ResumeChunk.id == chunk.id))
        return on_insert, read.scalar_one()

    on_insert, after_update = in_rolled_back_session(work)
    assert "kafka" in on_insert
    # The old lexemes are gone, not merged: the column is derived, not appended.
    assert "terraform" in after_update
    assert "kafka" not in after_update


def test_tsv_uses_the_simple_config_so_skill_names_are_not_stemmed() -> None:
    """'english' would store "services" as "servic". We index words as written."""

    async def work(session: AsyncSession) -> str:
        candidate = await make_fixtures(session)()
        chunk = make_chunk(
            candidate_id=candidate.id,
            chunk_index=0,
            content="Ran microservices and services",
            embedding=[0.1] * EMBEDDING_DIMENSIONS,
        )
        session.add(chunk)
        await session.flush()
        read = await session.execute(select(ResumeChunk.tsv).where(ResumeChunk.id == chunk.id))
        return read.scalar_one()

    tsv = in_rolled_back_session(work)
    assert "services" in tsv
    assert "servic:" not in tsv
    # 'and' is a stop word under 'english' and would be dropped entirely.
    assert "and" in tsv


def test_keyword_search_matches_on_tsv() -> None:
    """The keyword half of hybrid search, through the GIN index."""

    async def work(session: AsyncSession) -> list[int]:
        candidate = await make_fixtures(session)()
        session.add_all(
            [
                make_chunk(
                    candidate_id=candidate.id,
                    chunk_index=0,
                    content="Operated Kafka clusters in production",
                    embedding=[0.1] * EMBEDDING_DIMENSIONS,
                ),
                make_chunk(
                    candidate_id=candidate.id,
                    chunk_index=1,
                    content="Wrote React components",
                    embedding=[0.2] * EMBEDDING_DIMENSIONS,
                ),
            ]
        )
        await session.flush()

        found = await session.execute(
            select(ResumeChunk.chunk_index)
            .where(ResumeChunk.candidate_id == candidate.id)
            .where(ResumeChunk.tsv.op("@@")(func.to_tsquery("simple", "kafka")))
            .order_by(ResumeChunk.chunk_index)
        )
        return list(found.scalars())

    assert in_rolled_back_session(work) == [0]


def test_tsv_cannot_be_written_directly() -> None:
    """A generated column is the database's to maintain, and it says so."""

    async def work(session: AsyncSession) -> None:
        candidate = await make_fixtures(session)()
        with pytest.raises(Exception) as caught:
            async with session.begin_nested():
                await session.execute(
                    ResumeChunk.__table__.insert().values(
                        candidate_id=candidate.id,
                        chunk_index=0,
                        page=1,
                        section="experience",
                        content="honest text",
                        embedding=[0.1] * EMBEDDING_DIMENSIONS,
                        tsv=func.to_tsvector("simple", "a lie"),
                    )
                )
        assert "generated column" in str(caught.value).lower()

    in_rolled_back_session(work)


def test_ingest_status_is_restricted_by_a_check_constraint() -> None:
    """The CHECK is a hand edit: `alembic revision --autogenerate` does not
    diff CHECK constraints on a table that already exists, so nothing but this
    test would notice it missing after a future re-generate."""

    async def work(session: AsyncSession) -> None:
        candidate = await make_fixtures(session)()
        with pytest.raises(IntegrityError) as caught:
            async with session.begin_nested():
                await session.execute(
                    Candidate.__table__.update()
                    .where(Candidate.id == candidate.id)
                    .values(ingest_status="almost_done")
                )
        assert "ck_candidates_ingest_status" in str(caught.value)

    in_rolled_back_session(work)


def test_ingest_status_accepts_every_state_the_pipeline_sets() -> None:
    """The other half: a CHECK that rejected a real state would break ingest."""

    async def work(session: AsyncSession) -> list[str]:
        candidate = await make_fixtures(session)()
        seen = []
        for status in ("pending", "indexed", "needs_ocr", "failed"):
            await session.execute(
                Candidate.__table__.update()
                .where(Candidate.id == candidate.id)
                .values(ingest_status=status)
            )
            read = await session.execute(
                select(Candidate.ingest_status).where(Candidate.id == candidate.id)
            )
            seen.append(read.scalar_one())
        return seen

    assert in_rolled_back_session(work) == ["pending", "indexed", "needs_ocr", "failed"]


def test_the_same_file_cannot_be_uploaded_twice_for_one_job() -> None:
    """uq_candidates_job_file is what makes re-uploading idempotent, and it is
    the only guard that survives two concurrent uploads racing past a SELECT."""

    async def work(session: AsyncSession) -> None:
        first = await make_fixtures(session)()
        with pytest.raises(IntegrityError) as caught:
            async with session.begin_nested():
                session.add(
                    Candidate(
                        job_id=first.job_id,
                        full_name="Grace Dev (again)",
                        file_name="resent.pdf",
                        file_hash=first.file_hash,
                        file_path="uploads/1/resent.pdf",
                    )
                )
        assert "uq_candidates_job_file" in str(caught.value)

    in_rolled_back_session(work)


def test_the_same_file_may_be_uploaded_for_a_different_job() -> None:
    """The constraint is per (job, file), not per file: one person applying to
    two postings is two candidates, and that has to keep working."""

    async def work(session: AsyncSession) -> int:
        first = await make_fixtures(session)()
        other_job = Job(
            owner_id=(
                await session.execute(select(Job.owner_id).where(Job.id == first.job_id))
            ).scalar_one(),
            title="Staff Platform Engineer",
            description="Kubernetes, Terraform",
        )
        session.add(other_job)
        await session.flush()

        session.add(
            Candidate(
                job_id=other_job.id,
                full_name="Grace Dev",
                file_name="grace-dev.pdf",
                file_hash=first.file_hash,
                file_path=first.file_path,
            )
        )
        await session.flush()

        rows = await session.execute(
            select(func.count())
            .select_from(Candidate)
            .where(Candidate.file_hash == first.file_hash)
        )
        return rows.scalar_one()

    assert in_rolled_back_session(work) == 2


def test_both_gin_indexes_exist_on_resume_chunks() -> None:
    """An unindexed tsv or skills column is a sequential scan per search."""

    async def go() -> dict[str, str]:
        async with get_engine().connect() as connection:
            indexes = await connection.run_sync(lambda c: inspect(c).get_indexes("resume_chunks"))
        return {
            index["name"]: (index.get("dialect_options") or {}).get("postgresql_using", "btree")
            for index in indexes
        }

    using = run(go())
    assert using.get("ix_resume_chunks_tsv_gin") == "gin"
    assert using.get("ix_resume_chunks_skills_gin") == "gin"
