"""Step 1 of a question: retrieve wide, before any judging.

Deliberately generous. The judge throws away what does not hold up, so the
cost of retrieving a chunk that turns out to be noise is one cheap LLM call,
while the cost of NOT retrieving the one chunk that proves a candidate did the
work is a candidate missing from the shortlist entirely. Recall first,
precision second.
"""

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# 40, not 20, on eval evidence: scripts/eval_retrieval at k=20 scores mean
# recall 0.68, and most of that gap is the ceiling rather than the judge - the
# relevant person's chunk was never retrieved at all. k=40 lifts recall to
# 0.96 with precision flat at 0.93, because the judge rejects the extra noise.
#
# It is not free. Trap leaks went 1 -> 4 across the same ten questions, and a
# leaked hard negative is a confident wrong recommendation with a quote
# attached. Raise this further only against an eval run, never on a hunch.
DEFAULT_K = 40

# `skills` chunks are excluded on purpose: a skills list is the archetypal
# thing that LOOKS like evidence and proves nothing. Dropping it here saves a
# judge call that would almost always come back relevant=false.
#
# The job filter lives on candidates, which is why the join is here at all:
# resume_chunks has no job_id of its own.
SQL = text("""
    SELECT rc.candidate_id,
           c.full_name AS candidate_name,
           rc.page,
           rc.section,
           rc.content,
           rc.embedding <=> CAST(:q AS vector) AS distance
    FROM resume_chunks rc
    JOIN candidates c ON c.id = rc.candidate_id
    WHERE c.job_id = :job_id
      AND rc.section <> 'skills'
    ORDER BY distance
    LIMIT :k
""")


@dataclass(frozen=True)
class RetrievedChunk:
    """One candidate chunk, with where it came from so a citation can name it."""

    candidate_id: int
    candidate_name: str
    page: int
    section: str
    content: str
    distance: float


async def retrieve(
    session: AsyncSession,
    *,
    job_id: int,
    query_vector: list[float],
    k: int = DEFAULT_K,
) -> list[RetrievedChunk]:
    """The k nearest non-skills chunks for one job, nearest first."""
    rows = await session.execute(SQL, {"q": str(query_vector), "job_id": job_id, "k": k})
    return [
        RetrievedChunk(
            candidate_id=row.candidate_id,
            candidate_name=row.candidate_name,
            page=row.page,
            section=row.section,
            content=row.content,
            distance=float(row.distance),
        )
        for row in rows
    ]
