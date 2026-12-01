"""Settings, read from env vars / .env. Java comparison: @ConfigurationProperties."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# __file__ is backend/app/config.py -> parent is app/, parent.parent is backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Every setting the app needs.

    Fields WITHOUT a default are required. If DATABASE_URL is missing, building
    Settings raises a ValidationError and the process dies at startup instead of
    on the first request. Fail fast beats a half-working server.
    """

    model_config = SettingsConfigDict(
        # A tuple, so it works whether .env sits at the repo root or in backend/.
        # Later files win over earlier ones.
        env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        # Ignore unrelated env vars instead of exploding on them.
        extra="ignore",
    )

    # Required. Note: field name database_url <- env var DATABASE_URL (case-insensitive).
    database_url: str

    # Optional until step 7.
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # The embedding model, and the width it returns. The width is NOT a setting:
    # `models.EMBEDDING_DIMENSIONS` is baked into the column by a migration, so
    # changing model to one with a different width is a schema change. Named
    # here anyway so the model is configurable and the mismatch is checked at
    # the call rather than surfacing as a Postgres error on insert.

    # The LLM that judges whether a chunk is real evidence. Cheap and fast,
    # because it runs once per chunk (about 20 calls per question).
    chat_model: str = "openai/gpt-4o-mini"
    chat_timeout_seconds: float = 30.0

    embedding_model: str = "text-embedding-3-small"
    # How many texts go in one request. See app/ingest/embeddings.py: one
    # request per chunk would be ~250 round trips for a 30-resume corpus.
    embedding_batch_size: int = 64
    embedding_timeout_seconds: float = 60.0

    # Where uploaded resumes are kept, as `uploads/<job_id>/<sha256>.pdf`.
    # The file survives ingestion on purpose: `reingest` re-reads it, so a
    # failed embedding call can be retried without asking the recruiter to
    # upload the same PDF again.
    uploads_dir: Path = BACKEND_DIR / "uploads"

    app_env: str = "local"
    log_level: str = "INFO"
    
    # MailTrap is a free SMTP server for testing. See https://www.mailtrap.io/ for a free account.
    mailtrap_host: str = "sandbox.smtp.mailtrap.io"
    mailtrap_port: int = 2525
    mailtrap_user: str = ""
    mailtrap_password: str = ""

    # Where `uv run python -m app` binds.
    app_host: str = "127.0.0.1"
    app_port: int = 8000


@lru_cache
def get_settings() -> Settings:
    """One shared Settings instance.

    Python has no DI container; @lru_cache on a factory is the idiomatic
    singleton. Call get_settings() anywhere and you get the same object.
    """
    return Settings()
