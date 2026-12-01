"""One question in, an evidence-cited shortlist out: the whole retrieval path.

This is the seam every caller uses - the CLI today, the API endpoint and the
eval harness next - and it is deliberately thin. Each step it composes is
tested on its own:

    embed    -> app.ingest.embeddings
    retrieve -> app.retrieval.search      (wide, non-skills, scoped to the job)
    judge    -> app.retrieval.shortlist   (fanned out, grouped by candidate)

`session`, `client` and `embedder` are arguments, not things this module
builds. Same reason `judge` takes a client: a caller that owns the connection
can share one across a whole eval run, and a test can pass a fake without
monkeypatching anything.

Two shapes come out of one implementation. `judged_shortlist` returns
everything - names, pages, reasons, the rejected and failed counts - which is
what a recruiter-facing caller prints. `shortlist` flattens that to candidate
id and evidence lines, which is all a scorer needs. Neither re-runs the work.
"""

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.ingest.embeddings import Embedder
from app.retrieval.search import DEFAULT_K, retrieve
from app.retrieval.shortlist import Shortlist, build_shortlist


async def judged_shortlist(
    session: AsyncSession,
    client: httpx.AsyncClient,
    embedder: Embedder,
    *,
    job_id: int,
    question: str,
    k: int = DEFAULT_K,
) -> Shortlist:
    """Steps 1 to 3 for one question. Returns data, prints nothing."""
    [vector] = await embedder.embed([question])
    chunks = await retrieve(session, job_id=job_id, query_vector=vector, k=k)
    return await build_shortlist(client, question, chunks)


async def shortlist(
    session: AsyncSession,
    client: httpx.AsyncClient,
    embedder: Embedder,
    *,
    job_id: int,
    question: str,
    k: int = DEFAULT_K,
) -> tuple[dict[int, list[str]], int]:
    """Returns ({candidate_id: [evidence]}, judge_error_count).

    A plain dict, not a defaultdict: a scorer asking about a candidate who is
    not on the shortlist should raise KeyError, not silently get `[]` and
    record a miss that reads like the pipeline considered them.

    Candidates keep retrieval order - nearest surviving chunk first - because
    dict preserves insertion order, so the caller can render the mapping as a
    ranked list without re-sorting it.
    """
    judged = await judged_shortlist(
        session, client, embedder, job_id=job_id, question=question, k=k
    )
    evidence = {
        hits.candidate_id: [
            f"p{citation.page} {citation.section}: {citation.quote}" for citation in hits.citations
        ]
        for hits in judged.candidates
    }
    return evidence, judged.failed
