"""Tables. Java comparison: JPA @Entity classes, but declared explicitly.

SQLAlchemy 2.0 style: `Mapped[...]` + `mapped_column(...)`. The Python type
annotation is what drives the column type, so `Mapped[str]` is NOT NULL and
`Mapped[str | None]` is nullable. Get the annotation wrong and the column is
wrong - unlike Java, nothing else will catch it.
"""

# Required on Python 3.12/3.13. Relationships below name classes defined later
# in this file (`Mapped[list[Job]]` inside `User`), and without this import
# those annotations are evaluated at class-creation time and raise NameError.
#
# Python 3.14 made deferred evaluation the default (PEP 649), which is why this
# file worked without the import on 3.14 and broke the moment we moved to 3.12.
# Keeping it is correct on both: SQLAlchemy resolves the string annotations
# later, when the mappers are configured and every class exists.
from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)

# The dialect ARRAY, not sqlalchemy.ARRAY: only this one implements
# .contains() as the Postgres `@>` operator. The generic type raises
# NotImplementedError the moment you try to filter with it.
from sqlalchemy.dialects.postgresql import ARRAY, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Decided by scripts/check_openrouter.py in Step 1: text-embedding-3-small
# returns 1536 floats. The column width is fixed at migration time, so changing
# embedding model later means a migration, not a config tweak.
EMBEDDING_DIMENSIONS = 1536


class Base(DeclarativeBase):
    """One shared declarative base. Java comparison: nothing - JPA scans for
    @Entity. Here every model must inherit this, or Alembic cannot see it."""


class TimestampMixin:
    """created_at filled by the DATABASE, not Python.

    server_default=func.now() means Postgres writes the timestamp. If Python
    wrote it, a wrong clock on the app machine would silently corrupt ordering.
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class User(Base, TimestampMixin):
    """A recruiter who owns job postings."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)

    jobs: Mapped[list[Job]] = relationship(back_populates="owner", cascade="all, delete-orphan")


class Job(Base, TimestampMixin):
    """A role being hired for. The text we match resumes against."""

    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # ondelete="CASCADE" is enforced by Postgres; the `cascade` on the
    # relationship above is enforced by Python. They are different mechanisms
    # and you generally want both.
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    location: Mapped[str | None] = mapped_column(String(200))
    # Free text rather than a DB enum: a new status should not need a migration
    # while the product is still moving.
    status: Mapped[str] = mapped_column(String(32), nullable=False, server_default="open")

    owner: Mapped[User] = relationship(back_populates="jobs")
    candidates: Mapped[list[Candidate]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class Candidate(Base, TimestampMixin):
    """A person, their resume file, and how far ingestion got.

    job_id was nullable in Step 2 to allow a general talent pool. Step 4 makes
    it REQUIRED: a resume is always uploaded against one posting, and the
    duplicate guard below is per (job, file). A talent pool would now need its
    own table rather than a null here.
    """

    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    email: Mapped[str | None] = mapped_column(String(320))
    # The whole resume as extracted. resume_chunks holds the embedded pieces;
    # this stays so we can re-chunk later without re-uploading the file.
    resume_text: Mapped[str | None] = mapped_column(Text)

    # The uploaded file. file_name is the name the recruiter saw and is what a
    # citation shows; file_path points at uploads/<job_id>/<hash>.pdf, so the
    # stored name cannot collide and cannot carry a hostile path.
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)

    # Ingestion is multi-step and the paid embedding call can fail, so the row
    # records where it stopped. Free text guarded by a CHECK rather than a DB
    # enum: adding a state stays a one-line migration.
    ingest_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending")
    ingest_error: Mapped[str | None] = mapped_column(Text)

    job: Mapped[Job] = relationship(back_populates="candidates")
    chunks: Mapped[list[ResumeChunk]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )

    __table_args__ = (
        # Re-uploading the same bytes for the same job is a duplicate, not a
        # second candidate. This also catches the race two concurrent uploads
        # create, which the pre-check SELECT cannot.
        UniqueConstraint("job_id", "file_hash", name="uq_candidates_job_file"),
        CheckConstraint(
            "ingest_status IN ('pending', 'indexed', 'needs_ocr', 'failed')",
            name="ck_candidates_ingest_status",
        ),
    )


class ResumeChunk(Base, TimestampMixin):
    """One embedded slice of a resume. This is what similarity search reads.

    Why chunks and not one vector per resume: an embedding averages everything
    it is given, so a whole resume blurs into a vague point. Chunks keep
    "5 years Kubernetes" as its own searchable fact.
    """

    __tablename__ = "resume_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # Position within the resume, so chunks can be put back in order.
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    # 1-based page the chunk came from. A citation has to name a page the
    # recruiter can turn to, which is why chunking never spans a page break.
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    # Which resume section this came from: experience, skills, education, ...
    section: Mapped[str] = mapped_column(String(50), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)

    # Extracted skill tags, for hard filters ("has Kafka") that run BEFORE the
    # vector search instead of hoping similarity surfaces them. NOT NULL with
    # an empty-array default so `skills @> ARRAY['Kafka']` is never NULL - a
    # nullable array makes every containment query three-valued.
    #
    # Text, not String(n): a varchar(n)[] has no `@>` operator against the
    # text[] that ARRAY['Kafka'] produces, so every containment query would
    # need an explicit ::varchar[] cast. Postgres stores both identically, so
    # the length limit buys nothing and costs that.
    skills: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, server_default="{}")
    # Keyword half of hybrid search. GENERATED ALWAYS means POSTGRES derives
    # this from `content`, so it can never drift out of sync the way an
    # application-maintained column would after a direct SQL UPDATE.
    #
    # Config is 'simple', not 'english', on purpose: English stemming rewrites
    # "services" to "servic" and drops stop words, which mangles exact skill
    # names. We want tokens kept as written.
    #
    # The two-argument to_tsvector(regconfig, text) is IMMUTABLE; the
    # one-argument form is only STABLE and Postgres rejects it here.
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('simple', content)", persisted=True),
        nullable=False,
    )

    candidate: Mapped[Candidate] = relationship(back_populates="chunks")

    __table_args__ = (
        # Re-embedding a resume must not silently create a second chunk 0.
        UniqueConstraint("candidate_id", "chunk_index", name="uq_resume_chunks_candidate_index"),
        # HNSW index for cosine distance. Unlike ivfflat, HNSW can be built on
        # an empty table, so it belongs in the migration rather than a later
        # "remember to index this" step.
        Index(
            "ix_resume_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # GIN, not btree: both of these are containment searches over many
        # values per row (lexemes, skill tags), which is exactly what an
        # inverted index is for. A btree here would be unused.
        Index("ix_resume_chunks_tsv_gin", "tsv", postgresql_using="gin"),
        Index("ix_resume_chunks_skills_gin", "skills", postgresql_using="gin"),
    )


def include_name(name: str | None, type_: str, parent_names: dict) -> bool:
    """Hide tables this project does not own from Alembic's autogenerate diff.

    LangGraph's Postgres checkpointer creates and migrates its own tables
    (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`,
    `checkpoint_migrations`) through `saver.setup()`. They are real tables in
    the same database but they are not in `Base.metadata`, so a diff that can
    see them reads them as tables to DROP - and `alembic revision
    --autogenerate` would happily write that migration, deleting every paused
    run the next time anyone upgrades.

    Matched by prefix rather than a fixed list because the checkpointer adds
    tables across versions, and a new one appearing must not turn into a drop.
    """
    if type_ == "table" and name is not None:
        return not name.startswith("checkpoint")
    return True


class SentEmail(Base, TimestampMixin):
    """One row per email actually sent. The unique pair is the idempotency key."""

    __tablename__ = "sent_emails"
    __table_args__ = (UniqueConstraint("thread_id", "candidate_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(100))
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id"))
    to_email: Mapped[str] = mapped_column(String(255))
    subject: Mapped[str] = mapped_column(String(255))
