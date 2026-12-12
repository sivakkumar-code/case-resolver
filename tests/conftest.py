"""Test isolation: tests never see the developer's real .env file, API keys or settings."""

import os
from pathlib import Path

import pytest

PREFIXES = ("CASERESOLVER_", "GOOGLE_", "GEMINI_", "OPENAI_", "ANTHROPIC_", "LANGSMITH_", "LANGCHAIN_")


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # Settings reads ".env" from the current folder: an empty temp folder here
    for name in list(os.environ):
        if name.startswith(PREFIXES):
            monkeypatch.delenv(name)
