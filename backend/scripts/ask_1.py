"""Ask one question of one job's resumes and get an evidence-cited shortlist.

    uv run python -m scripts.ask --job-id 809 "Who has used Kafka in production?"

The pipeline, in four steps:

    1. embed the question
    2. retrieve the k nearest non-skills chunks   (app.retrieval.search)
    3. judge all k at once, keep what is grounded (app.retrieval.shortlist)
    4. print one block per surviving candidate

Run with --chunks to see step 2 on its own - the raw retrieval, unjudged,
which is what you want when a candidate you expected is missing and you need
to know whether retrieval or the judge dropped them.
"""

import argparse
import asyncio
import sys

import httpx

from app.db import get_sessionmaker
from app.ingest.embeddings import get_embedder
from app.retrieval.search import DEFAULT_K, RetrievedChunk, retrieve
from app.retrieval.shortlist import Shortlist, build_shortlist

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
    [vector] = await get_embedder().embed([question])

    async with get_sessionmaker()() as session:
        chunks = await retrieve(session, job_id=job_id, query_vector=vector, k=k)

    if not chunks:
        print(f"No chunks for job {job_id}. Has anything been ingested?")
        return
    if chunks_only:
        print_chunks(chunks)
        return

    async with httpx.AsyncClient() as client:
        shortlist = await build_shortlist(client, question, chunks)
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
