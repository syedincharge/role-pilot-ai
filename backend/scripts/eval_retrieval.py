"""Score the retrieval pipeline against eval/labels.json.

    uv run python -m scripts.eval_retrieval --job-id 809 --k 20

Per question it reports recall (how many of the relevant people were found),
precision (how much of the shortlist was relevant), and trap leaks (hard
negatives that got through the judge). Traps are the number to watch: recall
and precision both improve by retrieving more, but a leak means the judge
accepted text that only LOOKS like evidence, which is the failure a recruiter
would never catch.

`ceiling` is reported next to recall because the two are easy to confuse, and
it is MEASURED, not inferred from k. The pipeline judges k CHUNKS, and several
of those land on the same person, on a trap, or on filler, so the people the
judge ever gets to see are usually far fewer than k. The ceiling is the share
of relevant people who appeared in retrieval at all.

That split is the whole diagnostic. A recall of 0.60 against a ceiling of 0.60
is a perfect judge starved of slots - raise k. The same 0.60 against a ceiling
of 1.00 is a judge throwing away real evidence it was handed - fix the prompt.
Averaging the two numbers into one score would hide which of those you have.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
from sqlalchemy import text

from app.db import get_sessionmaker
from app.ingest.embeddings import get_embedder
from app.retrieval.pipeline import judged_shortlist
from app.retrieval.search import DEFAULT_K

LABELS_PATH = Path(__file__).resolve().parents[1] / "eval" / "labels.json"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_labels() -> dict[str, dict]:
    """Read the answer key. Explicit encoding: the default is cp1252 on Windows."""
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if not labels:
        raise SystemExit(f"{LABELS_PATH} has no questions in it")
    return labels


async def file_names_by_id(session, job_id: int) -> dict[int, str]:
    """Map candidate id to file name, so ids can be scored against labels.

    Rejects duplicate file names rather than scoring through them. `candidates`
    is unique on (job_id, file_hash), NOT on file_name, so two different PDFs
    could share a name - and then one name maps to two ids, every lookup
    silently picks one, and recall is wrong in a way no output would reveal.
    """
    rows = await session.execute(
        text("SELECT id, file_name FROM candidates WHERE job_id = :job_id"),
        {"job_id": job_id},
    )
    pairs = [(row.id, row.file_name) for row in rows]
    if not pairs:
        raise SystemExit(f"No candidates for job {job_id}. Has anything been ingested?")

    by_name: dict[str, list[int]] = {}
    for candidate_id, file_name in pairs:
        by_name.setdefault(file_name, []).append(candidate_id)
    collisions = {name: ids for name, ids in by_name.items() if len(ids) > 1}
    if collisions:
        raise SystemExit(f"Duplicate file names in job {job_id}, cannot score: {collisions}")

    return dict(pairs)


def check_labels_match_corpus(labels: dict[str, dict], known: set[str]) -> None:
    """Fail loudly if the answer key names a file the corpus does not have.

    Without this, a renamed or un-ingested PDF just never appears in a
    shortlist, which looks exactly like a retrieval miss and quietly drags
    recall down for a reason that has nothing to do with retrieval.
    """
    missing = {
        qid: sorted((set(label["relevant"]) | set(label["hard_negatives"])) - known)
        for qid, label in labels.items()
    }
    missing = {qid: names for qid, names in missing.items() if names}
    if missing:
        raise SystemExit(f"labels.json names files not in the corpus: {missing}")


def score(got: set[str], reached: set[str], relevant: set[str]) -> tuple[float, float, float]:
    """(recall, precision, ceiling) for one question.

    `got` is who survived the judge; `reached` is who retrieval surfaced at
    all. Precision is 0.0 for an empty shortlist, not 1.0: precision is
    formally undefined with no predictions, and scoring it as perfect would
    let a pipeline that found nobody average out looking flawless.
    """
    hits = got & relevant
    recall = len(hits) / len(relevant) if relevant else 1.0
    precision = len(hits) / len(got) if got else 0.0
    ceiling = len(reached & relevant) / len(relevant) if relevant else 1.0
    return recall, precision, ceiling


async def main(job_id: int, k: int) -> int:
    labels = load_labels()
    embedder = get_embedder()

    async with get_sessionmaker()() as session, httpx.AsyncClient() as client:
        file_of = await file_names_by_id(session, job_id)
        check_labels_match_corpus(labels, set(file_of.values()))

        recalls: list[float] = []
        precisions: list[float] = []
        total_traps = 0
        total_errors = 0

        # Sequential on purpose: each question already fans out to k judge
        # calls, so running ten questions at once would be 200 in flight and
        # the rate limiter, not retrieval, would decide the score.
        for qid, label in labels.items():
            judged = await judged_shortlist(
                session,
                client,
                embedder,
                job_id=job_id,
                question=label["question"],
                k=k,
            )
            errors = judged.failed
            got = {file_of[hits.candidate_id] for hits in judged.candidates}
            reached = {file_of[candidate_id] for candidate_id in judged.retrieved}
            relevant = set(label["relevant"])
            leaks = got & set(label["hard_negatives"])

            recall, precision, ceiling = score(got, reached, relevant)
            recalls.append(recall)
            precisions.append(precision)
            total_traps += len(leaks)
            total_errors += errors

            print(
                f"{qid}  R={recall:.2f}/{ceiling:.2f}  P={precision:.2f}  "
                f"traps={len(leaks)}  err={errors}  {label['question']}"
            )
            for name in sorted(leaks):
                print("      TRAP:", name)

    print(
        f"\nMEAN  R={sum(recalls) / len(recalls):.2f}  "
        f"P={sum(precisions) / len(precisions):.2f}  "
        f"traps={total_traps}  (k={k}, {len(labels)} questions)"
    )
    print(
        "R is recall/ceiling. The ceiling is the share of relevant people retrieval "
        "reached at all: recall below it is the judge, the gap above it is k."
    )

    if total_errors:
        print(
            f"\nWARNING: {total_errors} judge calls failed. Those chunks counted as "
            "no evidence, so recall is a FLOOR, not a measurement. Re-run before "
            "trusting these numbers."
        )
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job-id", type=int, default=809)
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="chunks retrieved per question")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.job_id, args.k), loop_factory=asyncio.SelectorEventLoop))
