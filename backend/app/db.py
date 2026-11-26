"""Async SQLAlchemy engine + health probe. Java comparison: DataSource + JdbcTemplate."""

from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings


def describe_target() -> str:
    """Which server are we ACTUALLY dialing, with the password stripped.

    Reported by /health because a stale process is otherwise invisible: the
    running server keeps the settings it cached at startup, so editing .env
    changes the file but not the live app. Seeing the host:port in the response
    makes that mismatch obvious instead of a mystery auth failure.
    """
    url = make_url(get_settings().database_url)
    return f"{url.host}:{url.port}/{url.database}"


@lru_cache
def get_engine() -> AsyncEngine:
    """The connection pool. Created once, shared by every request.

    `async def` is NOT a thread: everything runs on one event loop. A blocking
    driver (the old psycopg2) would freeze the server for every user, which is
    why DATABASE_URL uses postgresql+psycopg (psycopg 3, async-capable).
    """
    settings = get_settings()
    return create_async_engine(
        settings.database_url,
        # Verify a pooled connection is still alive before handing it out,
        # so a restarted Postgres does not surface as a random 500.
        pool_pre_ping=True,
        echo=False,
    )


async def check_database() -> dict[str, object]:
    """Can we reach Postgres, and is pgvector actually installed?

    Returns a plain dict instead of raising, so /health can report WHICH half
    is broken. Never raises: a probe that crashes tells you nothing.
    """
    result: dict[str, object] = {
        "connected": False,
        "pgvector": False,
        "target": describe_target(),
        "error": None,
    }
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            # SELECT 1 proves the socket, auth and database all work.
            await conn.execute(text("SELECT 1"))
            result["connected"] = True

            # pg_extension lists extensions enabled in THIS database.
            # db/init.sql ran CREATE EXTENSION vector on first container start.
            extension = await conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            )
            result["pgvector"] = extension.scalar_one_or_none() is not None
    except Exception as exc:  # noqa: BLE001 - a health probe reports, it does not crash
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Factory for database sessions. Java comparison: an EntityManagerFactory.

    expire_on_commit=False because the default re-fetches every attribute after
    a commit, which in async code means a surprise await (and often an error)
    the first time you touch an attribute of a committed object.
    """
    return async_sessionmaker(get_engine(), expire_on_commit=False)
