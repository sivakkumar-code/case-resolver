"""Test isolation: tests never see the developer's real .env file, API keys or settings; no retries, no waiting;
logging is reset after each test."""

import logging
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from caseresolver import resilience
from caseresolver.logs import LOGGER_NAME

PREFIXES = ("CASERESOLVER_", "GOOGLE_", "GEMINI_", "OPENAI_", "ANTHROPIC_", "LANGSMITH_", "LANGCHAIN_")


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # Settings reads ".env" from the current folder: an empty temp folder here
    for name in list(os.environ):
        if name.startswith(PREFIXES):
            monkeypatch.delenv(name)
    # one attempt per model call: a simulated failure fails at once (the CLI reads this when it starts);
    # tests of retries turn them on with waits of 0
    monkeypatch.setenv("CASERESOLVER_MODEL_ATTEMPTS", "1")


@pytest.fixture(autouse=True)
def no_retries() -> Iterator[None]:
    resilience.configure(resilience.Retries(attempts=1, initial_wait=0, max_wait=0, jitter=0))
    yield
    resilience.configure(resilience.Retries())


@pytest.fixture(autouse=True)
def reset_logging() -> Iterator[None]:
    """The CLI configures the caseresolver logger (JSON to stderr, no propagation); undo that for the next test."""
    yield
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.propagate = True
    logger.setLevel(logging.NOTSET)
