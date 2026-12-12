"""LangSmith tracing (optional, off by default): one trace per processed message, every model call nested in it.

LangChain decides whether to trace from environment variables only. Values in `.env` are read by `Settings` but not
exported to the environment, so `configure_tracing` copies them there before anything runs.

Privacy: a trace contains the prompts, so the message text and the sender's name are sent to LangSmith. Keep tracing
off for data that must not leave your machine.
"""

import os
from collections.abc import Callable, MutableMapping
from typing import Any, cast

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import traceable

from caseresolver.config import Settings


def configure_tracing(settings: Settings, environ: MutableMapping[str, str] = os.environ) -> bool:
    """Turn tracing on if the settings ask for it. Returns whether it is on. Fails early if the key is missing."""
    if not settings.langsmith_tracing:
        return False
    key = settings.require_langsmith_api_key()  # before any change: a missing key changes nothing
    environ["LANGSMITH_TRACING"] = "true"
    environ["LANGSMITH_API_KEY"] = key.get_secret_value()
    environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return True


def flush_traces() -> None:
    """Traces are sent in the background; wait for them before the program exits, or the last ones are lost."""
    wait_for_all_tracers()


def _only_ids(inputs: dict[str, Any]) -> dict[str, Any]:
    """The trace's own inputs: ids, not the objects (the store and model aren't useful in a trace)."""
    message = inputs.get("message")
    return {
        "message_id": getattr(message, "id", None) or inputs.get("message_id"),
        "has_reply": inputs.get("reply") is not None,
    }


def traced[F: Callable[..., Any]](name: str) -> Callable[[F], F]:
    """A root run for one operation (no cost when tracing is off). Model calls inside it nest under it."""

    def decorate(function: F) -> F:
        # traceable returns a wrapper with the same call signature, typed as its own protocol
        return cast(F, traceable(run_type="chain", name=name, process_inputs=_only_ids)(function))

    return decorate
