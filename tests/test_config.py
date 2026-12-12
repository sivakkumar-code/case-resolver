from pathlib import Path

import pytest
from pydantic import ValidationError

from caseresolver.config import DEFAULT_MODEL, Settings


def test_defaults_when_nothing_is_configured() -> None:
    settings = Settings()
    assert settings.model == DEFAULT_MODEL
    assert settings.google_api_key is None


def test_reads_dotenv_file_in_current_folder(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-file\nCASERESOLVER_MODEL=openai:file-model\n")
    settings = Settings()
    assert settings.model == "openai:file-model"
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "from-file"


def test_environment_wins_over_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("CASERESOLVER_MODEL=openai:file-model\n")
    monkeypatch.setenv("CASERESOLVER_MODEL", "openai:env-model")
    assert Settings().model == "openai:env-model"


@pytest.mark.parametrize("name", ["GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"])
def test_keys_are_never_shown_when_printed(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "super-secret-value")
    settings = Settings()
    assert "super-secret-value" not in repr(settings)
    assert "**********" in repr(settings)


def test_timeout_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValidationError):
        Settings()
