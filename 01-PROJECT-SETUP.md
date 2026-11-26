"role-pilot-ai" 
# Step 1: Project skeleton, database and health check

**Goal of this step:** a FastAPI app that proves it can reach Postgres and that pgvector is
installed, plus a script that tells us whether your OpenRouter key can do chat and embeddings.
No AI logic yet. Every later step stands on this one.

## What you build and why

| File | What it does | Java comparison |
| --- | --- | --- |
| `docker-compose.yml` | Runs Postgres 16 with pgvector in a container | Like a Testcontainers setup, but long-running |
| `db/init.sql` | Enables the `vector` extension on first start | A Flyway `V0__` script |
| `.env.example` | Lists every setting the app needs. You copy it to `.env` | `application.properties` template |
| `backend/pyproject.toml` | Dependencies and tool config, managed by `uv` | `pom.xml` |
| `backend/uv.lock` | Exact versions of every dependency | Maven has no direct equivalent; like a lockfile in npm |
| `backend/app/config.py` | Reads settings from env vars, fails fast if one is missing | `@ConfigurationProperties` |
| `backend/app/db.py` | Async SQLAlchemy engine + a DB check function | `DataSource` + `JdbcTemplate` |
| `backend/app/main.py` | FastAPI app with `GET /health` | A `@RestController` |
| `backend/scripts/check_openrouter.py` | Day 1 decision: do chat and embeddings work on your key? | A throwaway `main()` |
| `backend/tests/test_health.py` | First test, needs the DB running | A `@SpringBootTest` |

## Do it yourself, in this order

1. **Install tools:** Docker Desktop, and `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh` on Mac/Linux,
   or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows). `uv` replaces pip, venv and
   pyenv in one tool. It also downloads the right Python for you.
2. **Create the backend project:** `uv init --app --vcs none --name rolepilot-backend backend -p 3.12` (`--vcs none` stops uv from creating a second git repo inside `backend/`), then inside
   `backend/`: `uv add fastapi "uvicorn[standard]" "sqlalchemy[asyncio]>=2" "psycopg[binary]>=3" pydantic-settings httpx`
   and `uv add --dev pytest ruff`. Look at how `pyproject.toml` changed after each command.
3. **Write `docker-compose.yml` and `db/init.sql`**, then `docker compose up -d db`. Check it with
   `docker compose ps` (look for `healthy`).
4. **Write `config.py`, `db.py`, `main.py`.** Type them, don't paste. Read the comments.
5. **Run it:** `cp .env.example .env`, then from `backend/`: `uv run uvicorn app.main:app --reload`.
   Open http://localhost:8000/health and http://localhost:8000/docs (free Swagger UI).
6. **Run the test:** `uv run pytest -q`. Then `uv run ruff check .` for lint.
7. **Put your OpenRouter key in `.env`** and run `uv run python -m scripts.check_openrouter`.
   Send me its output. That decides our embedding model.
8. **Commit:** `git add . && git commit -m "Step 1: project skeleton and health check"`. Check that
   `.env` is NOT in the commit (`git show --stat`).

## Things that will trip a Java developer

- **`async def` is not a thread.** It runs on one event loop. If you call a blocking function inside it
  (for example `time.sleep` or the old `psycopg2` driver), the whole server stops for every user.
  That is why we use `psycopg` 3 with SQLAlchemy's async engine.
- **Imports depend on where you run from.** We always run from `backend/`, so `app` is a top-level
  package. That is why the script runs with `python -m scripts.check_openrouter`, not by file path.
- **Type hints are not enforced at runtime.** `def f(x: int)` accepts a string happily. Pydantic is
  what actually validates data, so we use it at every boundary (settings, API input, LLM output).
- **No dependency injection container.** `@lru_cache` on `get_settings()` gives us one shared
  instance, which is the Python habit for a singleton.

## Check your understanding

Answer these in the chat before we move to Step 2. Short answers are fine.

1. What happens if `DATABASE_URL` is missing from `.env` when the app starts? Why is that better
   than failing on the first request?
2. Why does `/health` return 503 instead of 200 when pgvector is missing?
3. Why does `.env` go in `.gitignore`, but `.env.example` gets committed?

## Next: Step 2

Alembic migrations and the first tables (`users`, `jobs`, `candidates`, `resume_chunks`).

