# RolePilot backend

FastAPI + Postgres 16/pgvector. Run every command from `backend/`.

## Setup

    # from the repo root, once:
    docker compose up -d db          # Postgres on host port 55432
    cp .env.example .env             # then put your OpenRouter key in .env

    # from backend/:
    uv sync

## Run

    uv run python -m app             # http://127.0.0.1:8000  (use this on Windows)
    uv run uvicorn app.main:app --reload   # auto-reload while editing

- `GET /health`  - 200 only if Postgres answers AND pgvector is installed, else 503
- `GET /docs`    - Swagger UI, generated for free

`/health` reports `database.target` (`host:port/db`, no credentials) so you can
see which server the app is actually dialing.

### After editing .env, restart the server

`--reload` watches `.py` files only, and `get_settings()` is `@lru_cache`d, so a
running server keeps the settings it read at startup. Editing `.env` changes the
file and nothing else - the live app will keep using the old value and fail with
a confusing error (for example authenticating against the wrong Postgres port).
Stop it with Ctrl+C and start it again. `database.target` in `/health` tells you
which value is live.

## Migrations

    uv run alembic upgrade head      # apply
    uv run alembic current           # which revision is applied
    uv run alembic check             # do the models still match the database?
    uv run alembic downgrade -1      # undo the last one

After editing app/models.py, generate a migration and READ IT before running
it - autogenerate misses third-party imports and extensions:

    uv run alembic revision --autogenerate -m "what changed"

## Test and lint

    uv run pytest -q                 # needs the db container running
    uv run ruff check .

## Check the OpenRouter key

    uv run python -m scripts.check_openrouter

## Layout

| Path | Role |
| --- | --- |
| `app/config.py` | settings from env/.env, fails fast if one is missing |
| `app/db.py` | async engine + the DB/pgvector probe |
| `app/main.py` | the FastAPI app and `/health` |
| `app/loops.py` | selector event loop (psycopg needs it on Windows) |
| `app/__main__.py` | server entrypoint, `python -m app` |
| `scripts/check_openrouter.py` | does the key do chat and embeddings? |
| `app/models.py` | the four tables, incl. `embedding vector(1536)` |
| `alembic/` | migrations; `env.py` supplies the URL from .env |
| `tests/test_health.py` | first test, needs the db up |
| `tests/test_models.py` | schema + cosine similarity search |
