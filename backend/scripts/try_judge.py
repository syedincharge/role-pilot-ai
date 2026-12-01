import asyncio

import httpx
from sqlalchemy import text

from app.db import get_sessionmaker
from app.retrieval.judge import judge

Q = "Who has used Kafka in production?"
SQL = text("SELECT content FROM resume_chunks WHERE candidate_id = :c AND section = :s")
CASES = [(800, "projects", False), (807, "experience", True)]  # trap, real


async def main() -> None:
    async with get_sessionmaker()() as session, httpx.AsyncClient() as client:
        for cand, sec, expected in CASES:
            chunk = (await session.execute(SQL, {"c": cand, "s": sec})).scalar_one()
            v = await judge(client, Q, chunk)
            print(f"cand={cand} {sec}: expected={expected} got={v.relevant}")
            print("   evidence:", v.evidence)
            print("   reason:  ", v.reason)


if __name__ == "__main__":
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
