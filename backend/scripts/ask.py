"""Ask one question of one job's resumes and get an evidence-cited shortlist.

    uv run python -m scripts.ask --job-id 809 "Who has used Kafka in production?"

All the logic lives in app.retrieval.pipeline, which returns data and prints
nothing. This file opens a session and an HTTP client, calls it, and prints -
so the eval harness can call the same pipeline without going through a CLI.

Run with --chunks to see retrieval on its own, unjudged, which is what you
want when a candidate you expected is missing and you need to know whether
retrieval or the judge dropped them.
"""

import argparse
import asyncio
import sys

import httpx

from app.db import get_sessionmaker
from app.ingest.embeddings import get_embedder
from app.retrieval.pipeline import judged_shortlist
from app.retrieval.search import DEFAULT_K, RetrievedChunk, retrieve
from app.retrieval.shortlist import Shortlist

# Resume text carries bullets and accented names, and a redirected stdout on
# Windows still defaults to cp1252 - printing one of those would raise
# UnicodeEncodeError halfway through a shortlist. Degrade the character,
# not the run.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_chunks(chunks: list[RetrievedChunk]) -> None:
    print(f"{len(chunks)} chunks retrieved (nearest first)\n")
    for chunk in chunks:
        preview = " ".join(chunk.content.split())[:80]
        print(
            f"{chunk.distance:.3f}  cand={chunk.candidate_id} p{chunk.page} "
            f"{chunk.section:<14} {preview}"
        )


def print_shortlist(shortlist: Shortlist, question: str) -> None:
    print(f"\nQ: {question}\n")

    if not shortlist.candidates:
        print("No candidate had evidence that survived the judge.")
    for hits in shortlist.candidates:
        print(f"{hits.candidate_name}  (candidate {hits.candidate_id})")
        for citation in hits.citations:
            print(f'  p{citation.page} {citation.section}: "{citation.quote}"')
            print(f"      {citation.reason}")
        print()

    summary = (
        f"{len(shortlist.candidates)} candidates from {shortlist.judged} chunks "
        f"({shortlist.rejected} rejected"
    )
    # Never hide an incomplete answer behind a clean-looking shortlist.
    if shortlist.failed:
        summary += f", {shortlist.failed} FAILED to judge - shortlist may be incomplete"
    print(summary + ")")


async def main(job_id: int, question: str, k: int, chunks_only: bool) -> None:
    embedder = get_embedder()

    if chunks_only:
        [vector] = await embedder.embed([question])
        async with get_sessionmaker()() as session:
            chunks = await retrieve(session, job_id=job_id, query_vector=vector, k=k)
        print_chunks(chunks)
        return

    async with get_sessionmaker()() as session, httpx.AsyncClient() as client:
        shortlist = await judged_shortlist(
            session, client, embedder, job_id=job_id, question=question, k=k
        )

    if shortlist.judged == 0:
        print(f"No chunks for job {job_id}. Has anything been ingested?")
        return
    print_shortlist(shortlist, question)


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--job-id", type=int, required=True)
parser.add_argument("--k", type=int, default=DEFAULT_K, help="chunks to retrieve")
parser.add_argument("--chunks", action="store_true", help="show raw retrieval, skip the judge")
parser.add_argument("question")

if __name__ == "__main__":
    args = parser.parse_args()
    asyncio.run(
        main(args.job_id, args.question, args.k, args.chunks),
        loop_factory=asyncio.SelectorEventLoop,
    )
