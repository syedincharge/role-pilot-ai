"""First test. Needs the DB running: docker compose up -d db.

Java comparison: a @SpringBootTest hitting a real datasource.

We drive the app through httpx's ASGITransport on a loop we create ourselves,
instead of fastapi's TestClient. TestClient builds its own event loop, which on
Windows is a ProactorEventLoop that psycopg cannot use.
"""

import asyncio

import httpx
import pytest

from app.loops import selector_loop_factory
from app.main import app


def call(path: str) -> httpx.Response:
    """Send one request to the ASGI app, on a psycopg-compatible loop."""

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(go(), loop_factory=selector_loop_factory())


@pytest.fixture(scope="module")
def health_body() -> dict:
    return call("/health").json()


def test_database_is_reachable(health_body: dict) -> None:
    assert health_body["database"]["error"] is None, health_body["database"]["error"]
    assert health_body["database"]["connected"] is True, (
        "Postgres unreachable - is the db container up?"
    )


def test_pgvector_is_installed(health_body: dict) -> None:
    assert health_body["database"]["pgvector"] is True, "pgvector missing - check db/init.sql"


def test_health_returns_ok() -> None:
    response = call("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_openapi_schema_is_served() -> None:
    """FastAPI generates the OpenAPI schema for free. Java comparison: springdoc."""
    response = call("/openapi.json")
    assert response.status_code == 200
    assert "/health" in response.json()["paths"]
