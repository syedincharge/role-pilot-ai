import asyncio
from app.db import get_sessionmaker
from app.ingest.embeddings import get_embedder
from app.ingest.service import reingest


async def main() -> None:
    async with get_sessionmaker()() as session:
        result = await reingest(session, candidate_id=800, embedder=get_embedder())
        await session.commit()
        print("result:", result)


asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
