import asyncio, inspect
from pathlib import Path
from app.db import get_sessionmaker
from app.ingest.service import ingest_pdf
from app.ingest.embeddings import get_embedder


async def main() -> None:
    print("signature:", inspect.signature(ingest_pdf))
    pdf = Path("data/resumes/02-bjarne-shaw.pdf")
    async with get_sessionmaker()() as session:
        result = await ingest_pdf(
            session, job_id=809, data=pdf.read_bytes(), file_name=pdf.name, embedder=get_embedder()
        )
        await session.commit()
        print("result:", result)


asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
