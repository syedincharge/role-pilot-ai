"""Reliable server entrypoint:  uv run python -m app

Why this exists instead of just `uvicorn app.main:app`:
`uvicorn` creates the event loop itself, before our code is imported, so on
Windows it hands psycopg a ProactorEventLoop it cannot use. Here we create the
loop ourselves and hand uvicorn's server coroutine to it.

(`uvicorn app.main:app --reload` happens to work too, because the reloader
spawns a subprocess that sets a selector loop - but that is a side effect, not
a guarantee.)
"""

import asyncio

import uvicorn

from app.config import get_settings
from app.loops import selector_loop_factory


def main() -> None:
    settings = get_settings()
    config = uvicorn.Config(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.log_level.lower(),
    )
    server = uvicorn.Server(config)
    asyncio.run(server.serve(), loop_factory=selector_loop_factory())


if __name__ == "__main__":
    main()
