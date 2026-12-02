"""FastAPI app with GET /health. Java comparison: a @RestController."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db import check_database, get_engine
import uuid
from contextlib import asynccontextmanager
from langgraph.types import Command
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import BaseModel

from app.config import get_settings
from app.graph.graph import build_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
    async with AsyncPostgresSaver.from_conn_string(url) as saver:
        app.state.graph = build_graph(saver)
        yield


app = FastAPI(title="RolePilot AI", version="0.1.0", lifespan=lifespan)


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


class StartRun(BaseModel):
    job_id: int
    jd_text: str


@app.post("/runs")
async def start_run(body: StartRun) -> dict:
    thread_id = f"job{body.job_id}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    result = await app.state.graph.ainvoke(
        {"job_id": body.job_id, "jd_text": body.jd_text}, config
    )
    return {"thread_id": thread_id, **result["__interrupt__"][0].value}


@app.get("/runs/{thread_id}")
async def get_run(thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snap = await app.state.graph.aget_state(config)
    if "approve" not in snap.next:
        raise HTTPException(404, f"No run '{thread_id}' is waiting for approval.")
    return {"thread_id": thread_id, **snap.tasks[0].interrupts[0].value}


class Approve(BaseModel):
    selected_ids: list[int]
    notes: str = ""


@app.post("/runs/{thread_id}/approve")
async def approve_run(thread_id: str, body: Approve) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    snap = await app.state.graph.aget_state(config)
    if "approve" not in snap.next:
        raise HTTPException(404, f"No run '{thread_id}' is waiting for approval.")
    decision = {
        "status": "approved",
        "selected_ids": body.selected_ids,
        "notes": body.notes,
    }
    result = await app.state.graph.ainvoke(Command(resume=decision), config)
    if "__interrupt__" in result:
        # approve() asked again: an id had no draft. The run stays paused.
        raise HTTPException(400, result["__interrupt__"][0].value["error"])
    return {"thread_id": thread_id, "sent": result.get("sent", [])}
