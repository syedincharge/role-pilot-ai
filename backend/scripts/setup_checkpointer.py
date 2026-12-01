import asyncio

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import get_settings


def pg_url() -> str:
    # LangGraph wants plain postgresql://, without SQLAlchemy's +psycopg part
    return get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")


async def main() -> None:
    async with AsyncPostgresSaver.from_conn_string(pg_url()) as saver:
        await saver.setup()
    print("checkpoint tables created")


if __name__ == "__main__":
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
