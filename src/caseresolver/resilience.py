"""Retries for model calls, in one place: every structured call goes through `structured()`.

Only errors the provider marks as retryable are retried (`ModelError.is_retryable`: rate limits, timeouts, connection
and server errors), never a bad key or a bad request, which would fail the same way again. The wait grows: about 5 s,
10 s, 20 s (at most 30 s), with jitter so parallel callers don't retry in step.

The providers' own SDK retries are switched off in `llm.py` (measured: the OpenAI and Claude clients otherwise make
3 requests per call), so the two layers don't multiply the requests and make a rate limit worse.

The retry settings are set once when the program starts (`configure`), like logging; tests set waits of 0.
"""

from dataclasses import dataclass
from typing import Any

from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from caseresolver.logs import get_logger


@dataclass(frozen=True)
class Retries:
    attempts: int = 4  # the first try and 3 retries
    initial_wait: float = 5.0
    max_wait: float = 30.0
    jitter: float = 1.0


_current = Retries()


def configure(retries: Retries) -> None:
    global _current
    _current = retries


def is_retryable(error: BaseException) -> bool:
    retry = isinstance(error, ModelError) and error.is_retryable
    get_logger().warning("model.call_failed", extra={"error": type(error).__name__, "retryable": retry})
    return retry


def structured(model: BaseChatModel, schema: type) -> Runnable[Any, Any]:
    """`model.with_structured_output(schema, include_raw=True)`, retried on retryable provider errors."""
    runnable = model.with_structured_output(schema, include_raw=True)
    retries = _current
    if retries.attempts <= 1:
        return runnable
    return runnable.with_retry(
        retry_if_exception_type=is_retryable,
        wait_exponential_jitter=True,
        exponential_jitter_params={
            "initial": retries.initial_wait,
            "max": retries.max_wait,
            "exp_base": 2,
            "jitter": retries.jitter,
        },
        stop_after_attempt=retries.attempts,
    )
