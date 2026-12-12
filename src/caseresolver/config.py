"""Typed application settings, loaded from environment variables and `.env`.

Secrets are stored as `SecretStr`, so printing or logging the settings shows `**********` instead of the key.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from caseresolver.errors import ConfigurationError

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


class Settings(BaseSettings):
    """All configuration. Values come from the environment, then `.env`, then the defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # "provider:model"; the provider decides which of the keys below is needed (see caseresolver.llm)
    model: str = Field(default=DEFAULT_MODEL, validation_alias="CASERESOLVER_MODEL")
    model_timeout_seconds: float = Field(default=60, gt=0, validation_alias="CASERESOLVER_MODEL_TIMEOUT_SECONDS")
    # retries for rate limits and temporary failures: the first try plus (attempts - 1) retries, waits growing from
    # the first wait, doubling, up to the longest wait
    model_attempts: int = Field(default=4, ge=1, le=10, validation_alias="CASERESOLVER_MODEL_ATTEMPTS")
    retry_first_wait_seconds: float = Field(default=5, ge=0, validation_alias="CASERESOLVER_RETRY_FIRST_WAIT_SECONDS")
    retry_longest_wait_seconds: float = Field(
        default=30, ge=0, validation_alias="CASERESOLVER_RETRY_LONGEST_WAIT_SECONDS"
    )

    # the providers' own standard names, so a key that is already in the environment just works
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    # only for other services with an OpenAI-compatible API
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")

    # where results are stored: cases, win posts, feedback, message records (a SQLite file inside this folder)
    data_dir: Path = Field(default=Path(".caseresolver-data"), validation_alias="CASERESOLVER_DATA_DIR")

    # JSON logs on stderr (ids, kinds, counts, error types; never message text). OFF keeps the CLI output clean.
    log_level: Literal["OFF", "DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="OFF", validation_alias="CASERESOLVER_LOG_LEVEL"
    )

    # LangSmith tracing, off by default. LangSmith's own variable names.
    langsmith_tracing: bool = Field(default=False, validation_alias="LANGSMITH_TRACING")
    langsmith_api_key: SecretStr | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="case-resolver", min_length=1, validation_alias="LANGSMITH_PROJECT")

    def require_langsmith_api_key(self) -> SecretStr:
        """The LangSmith key, or an error saying how to fix it (never shows a value)."""
        if self.langsmith_api_key is None or not self.langsmith_api_key.get_secret_value().strip():
            raise ConfigurationError(
                "LANGSMITH_TRACING is true but LANGSMITH_API_KEY is not set. Add your key from "
                "https://smith.langchain.com (Settings > API Keys), or set LANGSMITH_TRACING=false"
            )
        return self.langsmith_api_key

    # ---------- the HTTP API (caseresolver serve) ----------
    # named keys, "name:key,name:key"; the name is recorded as who decided on a win post. No keys: no API.
    api_keys: SecretStr | None = Field(default=None, validation_alias="CASERESOLVER_API_KEYS")
    api_requests_per_minute: int = Field(default=60, ge=1, validation_alias="CASERESOLVER_API_REQUESTS_PER_MINUTE")
    # caps on messages processed with the server's own model key (a caller's own key isn't capped), per UTC day
    daily_message_limit: int = Field(default=100, ge=0, validation_alias="CASERESOLVER_DAILY_MESSAGE_LIMIT")
    daily_limit_per_visitor: int = Field(default=10, ge=0, validation_alias="CASERESOLVER_DAILY_LIMIT_PER_VISITOR")

    @property
    def store_db(self) -> Path:
        return self.data_dir / "cases.db"  # the name from step 04, kept so existing data is upgraded, not lost
