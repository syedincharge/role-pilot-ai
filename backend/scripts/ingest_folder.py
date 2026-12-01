import argparse, asyncio, sys
from collections import Counter
from pathlib import Path
from app.db import get_sessionmaker
from app.ingest.embeddings import get_embedder
from app.ingest.service import ingest_pdf

async def main(job_id: int, folder: Path) -> int:
    embedder = get_embedder()
    counts: Counter[str] = Counter()
    for pdf in sorted(folder.glob("*.pdf")):
        async with get_sessionmaker()() as session:
            result = await ingest_pdf(
                session, job_id=job_id, file_name=pdf.name,
                data=pdf.read_bytes(), embedder=embedder,
            )
            await session.commit()
        counts[result.status] += 1
        print(pdf.name, result.status, result.chunk_count)
        print(dict(counts))
    return 1 if counts["failed"] else 0


    # TODO 3: return 1 if any failed, else 0

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job-id", type=int, required=True)
    p.add_argument("--folder", type=Path, default=Path("data/resumes"))
    a = p.parse_args()
    sys.exit(asyncio.run(main(a.job_id, a.folder), loop_factory=asyncio.SelectorEventLoop))
