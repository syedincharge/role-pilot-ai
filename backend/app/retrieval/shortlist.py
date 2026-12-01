"""Steps 2-3 of a question: judge every retrieved chunk, then group by person.

The fan-out is the whole point. Twenty judge calls run concurrently, so the
question costs about one round trip instead of twenty, and `asyncio.gather`
over a list of coroutines is all it takes - no thread pool, no executor.

What `gather` does by DEFAULT is the trap. With `return_exceptions=False` the
first JudgeError propagates and the other nineteen verdicts are discarded,
including the ones that already came back clean. For a hiring tool that is
the wrong failure: one rate-limit blip would blank an entire shortlist and
say nothing about why. So exceptions are collected instead, a chunk that
failed to judge counts as no evidence, and the count of failures travels with
the result - a shortlist built from 17 of 20 chunks is still delivered, and
never silently passed off as complete.
"""

import asyncio
from dataclasses import dataclass

import httpx

from app.retrieval.judge import JudgeError, Verdict, judge
from app.retrieval.search import RetrievedChunk


@dataclass(frozen=True)
class Citation:
    """One quote that survived the judge, with the page a recruiter can check."""

    page: int
    section: str
    quote: str
    reason: str


@dataclass(frozen=True)
class CandidateHits:
    candidate_id: int
    candidate_name: str
    citations: list[Citation]


@dataclass(frozen=True)
class Shortlist:
    """The answer to one question, plus what it cost to be honest about it."""

    candidates: list[CandidateHits]
    retrieved: list[int]
    """Distinct candidate ids the retrieval reached, before any judging.

    The honest denominator for "could this question have been answered". A
    candidate absent from here was never shown to the judge at all, so k - not
    the judge - is what dropped them, and no prompt change will bring them
    back.
    """
    judged: int
    """Chunks sent to the judge."""
    rejected: int
    """Judged and found not to be evidence."""
    failed: int
    """Judge calls that raised; counted as no evidence, NOT as a rejection."""

    @property
    def is_complete(self) -> bool:
        """False when any chunk went unjudged, so the caller can say so."""
        return self.failed == 0


async def judge_all(
    client: httpx.AsyncClient,
    question: str,
    chunks: list[RetrievedChunk],
) -> list[Verdict | JudgeError]:
    """Judge every chunk at once. A failed call comes back as its exception."""
    results = await asyncio.gather(
        *(judge(client, question, chunk.content) for chunk in chunks),
        return_exceptions=True,
    )
    # gather with return_exceptions=True types as BaseException; anything that
    # is not a JudgeError is a bug (or a CancelledError) and must not be
    # swallowed into "this candidate had no evidence".
    for result in results:
        if isinstance(result, BaseException) and not isinstance(result, JudgeError):
            raise result
    return list(results)  # type: ignore[arg-type]


async def build_shortlist(
    client: httpx.AsyncClient,
    question: str,
    chunks: list[RetrievedChunk],
) -> Shortlist:
    """Retrieved chunks in, evidence-cited candidates out.

    Candidates keep retrieval order, so the person whose nearest chunk ranked
    highest is listed first; within a candidate, citations keep that order
    too. A candidate appears only if at least one of their chunks survived.
    """
    verdicts = await judge_all(client, question, chunks)

    grouped: dict[int, CandidateHits] = {}
    rejected = 0
    failed = 0

    for chunk, verdict in zip(chunks, verdicts, strict=True):
        if isinstance(verdict, JudgeError):
            failed += 1
            continue
        if not verdict.relevant:
            rejected += 1
            continue
        hits = grouped.setdefault(
            chunk.candidate_id,
            CandidateHits(chunk.candidate_id, chunk.candidate_name, []),
        )
        hits.citations.append(Citation(chunk.page, chunk.section, verdict.evidence, verdict.reason))

    return Shortlist(
        candidates=list(grouped.values()),
        retrieved=list(dict.fromkeys(chunk.candidate_id for chunk in chunks)),
        judged=len(chunks),
        rejected=rejected,
        failed=failed,
    )
