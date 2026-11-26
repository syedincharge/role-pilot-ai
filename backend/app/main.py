"""FastAPI app with GET /health. Java comparison: a @RestController."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db import check_database, get_engine


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup / shutdown. Java comparison: @PostConstruct + @PreDestroy.

    Touching get_settings() here means a missing DATABASE_URL kills the process
    at boot, not on the first request.
    """
    get_settings()
    yield
    # Close the pool so Postgres does not keep orphaned connections.
    await get_engine().dispose()


app = FastAPI(
    title="RolePilot API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> JSONResponse:
    """Readiness probe.

    200 only when Postgres answers AND pgvector is installed. Otherwise 503:
    every later step stores embeddings, so an app without pgvector is NOT ready
    to serve, even though the process itself is alive. A 200 here would lie to
    a load balancer and send it traffic it cannot handle.
    """
    db = await check_database()
    healthy = bool(db["connected"]) and bool(db["pgvector"])
    body = {
        "status": "ok" if healthy else "unhealthy",
        "app_env": get_settings().app_env,
        "database": db,
    }
    return JSONResponse(content=body, status_code=200 if healthy else 503)
