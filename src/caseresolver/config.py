"""Typed application settings, loaded from environment variables and `.env`.

Secrets are stored as `SecretStr`, so printing or logging the settings shows `**********` instead of the key.
"""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


class Settings(BaseSettings):
    """All configuration. Values come from the environment, then `.env`, then the defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # "provider:model"; the provider decides which of the keys below is needed (see caseresolver.llm)
    model: str = Field(default=DEFAULT_MODEL, validation_alias="CASERESOLVER_MODEL")
    model_timeout_seconds: float = Field(default=60, gt=0, validation_alias="CASERESOLVER_MODEL_TIMEOUT_SECONDS")

    # the providers' own standard names, so a key that is already in the environment just works
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    # only for other services with an OpenAI-compatible API
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")

    # where results are stored: cases, win posts, feedback, message records (a SQLite file inside this folder)
    data_dir: Path = Field(default=Path(".caseresolver-data"), validation_alias="CASERESOLVER_DATA_DIR")

    @property
    def store_db(self) -> Path:
        return self.data_dir / "cases.db"  # the name from step 04, kept so existing data is upgraded, not lost
