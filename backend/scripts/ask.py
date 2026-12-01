import argparse, asyncio
from collections import defaultdict

import httpx
from sqlalchemy import text

from app.db import get_sessionmaker
from app.ingest.embeddings import get_embedder
from app.retrieval.judge import JudgeError, judge

SQL = text("""
    SELECT rc.candidate_id, rc.page, rc.section, rc.content,
           rc.embedding <=> CAST(:q AS vector) AS distance
    FROM resume_chunks rc
    JOIN candidates c ON c.id = rc.candidate_id
    WHERE c.job_id = :job_id AND rc.section <> 'skills'
    ORDER BY distance
    LIMIT :k
""")


async def main(job_id: int, question: str, k: int) -> None:
    # Step 1: retrieve wide
    [vec] = await get_embedder().embed([question])
    async with get_sessionmaker()() as session:
        rows = (
            await session.execute(SQL, {"q": str(vec), "job_id": job_id, "k": k})
        ).all()

    # Step 2: judge all chunks in parallel
    async with httpx.AsyncClient() as client:
        verdicts = await asyncio.gather(
            *(judge(client, question, r.content) for r in rows),
            return_exceptions=True,
        )

    # Step 3: keep relevant, group by candidate
    shortlist: dict[int, list[str]] = defaultdict(list)
    errors = 0
    for r, v in zip(rows, verdicts):
        if isinstance(v, JudgeError):
            errors += 1
            print(f"  judge failed for cand={r.candidate_id}: {v}")
            continue
        if isinstance(v, BaseException):
            raise v  # a real bug, not an LLM hiccup: crash loudly
        if v.relevant:
            shortlist[r.candidate_id].append(f"p{r.page} {r.section}: {v.evidence}")

    print(f"retrieved={len(rows)} candidates={len(shortlist)} judge_errors={errors}\n")
    for cand, quotes in shortlist.items():
        print(f"cand={cand}")
        for q in quotes:
            print("   -", q)


p = argparse.ArgumentParser()
p.add_argument("--job-id", type=int, required=True)
p.add_argument("--k", type=int, default=20)
p.add_argument("question")
a = p.parse_args()
asyncio.run(main(a.job_id, a.question, a.k), loop_factory=asyncio.SelectorEventLoop)
