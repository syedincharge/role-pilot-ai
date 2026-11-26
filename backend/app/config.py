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

    app_env: str = "local"
    log_level: str = "INFO"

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
