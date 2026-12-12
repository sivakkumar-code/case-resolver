"""Step 10: retries, held messages, JSON logs, tracing settings."""

import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import ModelAuthenticationError, ModelRateLimitError, ModelTimeoutError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from caseresolver import cli, resilience
from caseresolver.config import Settings
from caseresolver.dataset import Company, load_directory, load_policy
from caseresolver.domain import Analysis, Message
from caseresolver.errors import ConfigurationError
from caseresolver.help import HelpIndex
from caseresolver.llm import build_chat_model
from caseresolver.logs import JsonFormatter, configure_logging, get_logger
from caseresolver.processing import NotHeldError, answer, process_message, retry_held
from caseresolver.store import SQLiteStore
from caseresolver.tracing import _only_ids, configure_tracing, traced
from fakes import StructuredFake, analysis, item

DIRECTORY = load_directory()
COMPANY = Company(DIRECTORY, load_policy(DIRECTORY), HelpIndex(()))
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)
MESSAGE = Message.model_validate(
    {
        "id": "msg-1",
        "channel": "query",
        "sender": {"name": "Ana"},
        "body": "My invoice shows the wrong seats.",
        "received_at": "2026-12-01T09:00:00Z",
    }
)
PROMPT = [HumanMessage("Analyse this.")]
CLEAR = analysis(item("issue", quotes=["wrong seats"], team="billing", priority="normal"))
VAGUE = analysis(item("issue", quotes=["wrong seats"], team="billing", priority="normal", needs_details=True))


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "cases.db")


def with_retries(attempts: int = 3) -> None:
    resilience.configure(resilience.Retries(attempts=attempts, initial_wait=0, max_wait=0, jitter=0))


# ---------- retries ----------


@pytest.mark.parametrize("error", [ModelRateLimitError("slow down"), ModelTimeoutError("too slow")])
def test_retryable_errors_are_retried(error: Exception) -> None:
    with_retries(3)
    model = StructuredFake([error, error, CLEAR])
    result = resilience.structured(model, Analysis).invoke(PROMPT)
    assert isinstance(result["parsed"], Analysis)
    assert len(model.received) == 3


def test_retries_stop_after_the_last_attempt() -> None:
    with_retries(2)
    model = StructuredFake([ModelRateLimitError("a"), ModelRateLimitError("b"), CLEAR])
    with pytest.raises(ModelRateLimitError):
        resilience.structured(model, Analysis).invoke(PROMPT)
    assert len(model.received) == 2


def test_a_bad_key_is_not_retried() -> None:
    with_retries(4)
    model = StructuredFake([ModelAuthenticationError("bad key"), CLEAR])
    with pytest.raises(ModelAuthenticationError):
        resilience.structured(model, Analysis).invoke(PROMPT)
    assert len(model.received) == 1


def test_one_attempt_means_no_retry_wrapper() -> None:
    model = StructuredFake([ModelRateLimitError("a"), CLEAR])  # the default in tests: attempts=1
    with pytest.raises(ModelRateLimitError):
        resilience.structured(model, Analysis).invoke(PROMPT)


def test_every_failure_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with_retries(2)
    with caplog.at_level(logging.WARNING, logger="caseresolver"):
        resilience.structured(StructuredFake([ModelRateLimitError("a"), CLEAR]), Analysis).invoke(PROMPT)
    (record,) = caplog.records
    assert (record.getMessage(), record.error, record.retryable) == (  # type: ignore[attr-defined]
        "model.call_failed",
        "ModelRateLimitError",
        True,
    )


@pytest.mark.parametrize(
    ("provider", "key", "model_class", "single_attempt"),
    [
        ("google_genai", "GOOGLE_API_KEY", ChatGoogleGenerativeAI, 1),  # becomes the Google client's attempts
        ("openai", "OPENAI_API_KEY", ChatOpenAI, 0),
        ("anthropic", "ANTHROPIC_API_KEY", ChatAnthropic, 0),
    ],
)
def test_sdk_retries_are_off(
    monkeypatch: pytest.MonkeyPatch, provider: str, key: str, model_class: type[BaseChatModel], single_attempt: int
) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL", f"{provider}:m")
    monkeypatch.setenv(key, "dummy")
    model = build_chat_model(Settings())
    assert isinstance(model, model_class)
    assert model.max_retries == single_attempt  # type: ignore[attr-defined]


def test_retry_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL_ATTEMPTS", "6")
    monkeypatch.setenv("CASERESOLVER_RETRY_FIRST_WAIT_SECONDS", "2")
    settings = Settings()
    assert (settings.model_attempts, settings.retry_first_wait_seconds, settings.retry_longest_wait_seconds) == (
        6,
        2,
        30,
    )


# ---------- a message is never lost ----------


@pytest.mark.parametrize(
    ("replies", "reason"),
    [
        ([ModelRateLimitError("down")], "ModelRateLimitError"),
        ([analysis(item(quotes=["never said"]))] * 2, "no valid analysis after 2 tries"),
        ([VAGUE, ModelTimeoutError("slow")], "ModelTimeoutError"),  # the questions to the sender failed
    ],
)
def test_a_failed_message_is_held(store: SQLiteStore, replies: list[Any], reason: str) -> None:
    outcome = process_message(MESSAGE, model=StructuredFake(replies), company=COMPANY, store=store, now=lambda: NOW)
    assert outcome.result is None
    assert outcome.held is not None
    assert outcome.held.reason.startswith(reason)
    assert outcome.held.attempts == 1
    held = store.held_for("msg-1")
    assert held is not None
    assert held.message == MESSAGE
    assert store.list_cases() == ()


def test_held_attempts_are_counted_and_a_retry_completes_it(store: SQLiteStore) -> None:
    down = StructuredFake([ModelRateLimitError("down")])
    process_message(MESSAGE, model=down, company=COMPANY, store=store)
    again = process_message(MESSAGE, model=StructuredFake([ModelRateLimitError("down")]), company=COMPANY, store=store)
    assert again.held is not None
    assert again.held.attempts == 2
    assert [h.message.id for h in store.list_held()] == ["msg-1"]

    done = retry_held("msg-1", model=StructuredFake([CLEAR]), company=COMPANY, store=store)
    assert done.result is not None
    assert [c.team for c in done.result.cases] == ["billing"]
    assert store.held_for("msg-1") is None  # removed in the same transaction that stored the result


def test_a_failed_reply_is_kept_with_the_message(store: SQLiteStore) -> None:
    process_message(
        MESSAGE, model=StructuredFake([VAGUE, {"questions": ["Which seats?"]}]), company=COMPANY, store=store
    )
    failed = answer(
        "msg-1",
        "We have 18 people, not 25.",
        model=StructuredFake([ModelRateLimitError("x")]),
        company=COMPANY,
        store=store,
    )
    assert failed.held is not None
    assert failed.held.reply == "We have 18 people, not 25."
    clear = analysis(item("issue", quotes=["18 people, not 25"], team="billing", priority="normal"))
    done = retry_held("msg-1", model=StructuredFake([clear]), company=COMPANY, store=store)
    assert done.result is not None
    assert done.result.record.follow_up is not None
    assert done.result.record.follow_up.reply == "We have 18 people, not 25."
    assert store.held_for("msg-1") is None
    assert store.waiting_for("msg-1") is None


def test_a_held_reply_is_kept_when_a_later_attempt_fails_earlier(store: SQLiteStore) -> None:
    process_message(
        MESSAGE, model=StructuredFake([VAGUE, {"questions": ["Which seats?"]}]), company=COMPANY, store=store
    )
    answer("msg-1", "18, not 25", model=StructuredFake([ModelRateLimitError("x")]), company=COMPANY, store=store)
    again = retry_held("msg-1", model=StructuredFake([ModelRateLimitError("x")]), company=COMPANY, store=store)
    assert again.held is not None
    assert (again.held.reply, again.held.attempts) == ("18, not 25", 2)


def test_retry_of_a_message_that_is_not_held(store: SQLiteStore) -> None:
    with pytest.raises(NotHeldError, match="msg-1 isn't held"):
        retry_held("msg-1", model=StructuredFake([]), company=COMPANY, store=store)


def test_hold_after_another_process_finished_it(store: SQLiteStore, tmp_path: Path) -> None:
    other = SQLiteStore(tmp_path / "cases.db")

    class Racing(SQLiteStore):
        def hold(self, held: Any) -> Any:  # noqa: ANN401
            process_message(MESSAGE, model=StructuredFake([CLEAR]), company=COMPANY, store=other)
            return super().hold(held)

    outcome = process_message(
        MESSAGE, model=StructuredFake([ModelRateLimitError("x")]), company=COMPANY, store=Racing(tmp_path / "cases.db")
    )
    assert (outcome.held, outcome.result is not None) == (None, True)
    assert store.list_held() == ()


def test_held_in_the_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    replies: list[Any] = [ModelRateLimitError("down"), analysis(item("question", quotes=["How do I add"]))]
    fake = StructuredFake(replies)

    def build(settings: object) -> BaseChatModel:
        return fake

    monkeypatch.setattr(cli, "build_chat_model", build)
    monkeypatch.setattr(cli, "load_company", lambda: COMPANY)
    assert cli.main(["process", "--id", "msg-015"]) == 2
    assert capsys.readouterr().out == (
        "msg-015: held, not processed: the model failed on the message (ModelRateLimitError), 1 time so far.\n"
        "It is kept, nothing is lost. Try again later:  caseresolver retry msg-015\n"
    )
    assert cli.main(["held"]) == 0
    listing = capsys.readouterr().out
    assert listing.startswith("msg-015  message  held ")
    assert listing.endswith(" UTC  tries: 1  ModelRateLimitError\n1 held message(s)\n")
    assert cli.main(["retry", "msg-015"]) == 0
    assert capsys.readouterr().out.startswith("msg-015: processed\n")
    assert cli.main(["retry", "msg-015"]) == 1
    assert capsys.readouterr().err == "error: msg-015 isn't held\n"


def test_held_reply_view() -> None:
    from caseresolver.domain import HeldMessage
    from caseresolver.views import held_row, render_held

    held = HeldMessage(message=MESSAGE, reply="18", reason="ModelTimeoutError", held_at=NOW, attempts=3)
    assert render_held(held).startswith(
        "msg-1: held, not processed: the model failed on the sender's reply (ModelTimeoutError), 3 times so far."
    )
    assert held_row(held) == "msg-1  reply    held 2026-12-13 10:00 UTC  tries: 3  ModelTimeoutError"


# ---------- JSON logs ----------


def test_json_log_lines(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    get_logger().info("message.processed", extra={"message_id": "msg-1", "cases": 2})
    line = json.loads(capsys.readouterr().err)
    assert set(line) == {"time", "level", "event", "message_id", "cases"}
    assert (line["level"], line["event"], line["message_id"], line["cases"]) == (
        "INFO",
        "message.processed",
        "msg-1",
        2,
    )


def test_logs_are_off_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("OFF")
    get_logger().error("anything")
    assert capsys.readouterr().err == ""


def test_exceptions_are_logged_with_their_traceback() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.LogRecord("caseresolver", logging.ERROR, "f", 1, "tool.failed", None, sys.exc_info())
    assert "ValueError: boom" in json.loads(JsonFormatter().format(record))["exception"]


def test_processing_logs_ids_and_counts_never_text(store: SQLiteStore, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    process_message(MESSAGE, model=StructuredFake([CLEAR]), company=COMPANY, store=store)
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert (line["event"], line["message_id"], line["cases"]) == ("message.processed", "msg-1", 1)
    assert "wrong seats" not in json.dumps(line)


def test_log_level_from_settings(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("CASERESOLVER_LOG_LEVEL", "INFO")
    replies: list[Any] = [ModelRateLimitError("down")]
    fake = StructuredFake(replies)

    def build(settings: object) -> BaseChatModel:
        return fake

    monkeypatch.setattr(cli, "build_chat_model", build)
    monkeypatch.setattr(cli, "load_company", lambda: COMPANY)
    cli.main(["process", "--id", "msg-015"])
    events = [json.loads(line)["event"] for line in capsys.readouterr().err.splitlines()]
    assert events == ["message.held"]  # one attempt in tests: no retry, so no model.call_failed line


# ---------- tracing ----------


def test_tracing_is_off_by_default() -> None:
    environ: dict[str, str] = {}
    assert configure_tracing(Settings(), environ) is False
    assert environ == {}


def test_tracing_sets_langsmith_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-key")
    environ: dict[str, str] = {}
    assert configure_tracing(Settings(), environ) is True
    assert environ == {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "ls-key", "LANGSMITH_PROJECT": "case-resolver"}


@pytest.mark.parametrize("key", [None, "  "])
def test_tracing_without_a_key_fails_early(monkeypatch: pytest.MonkeyPatch, key: str | None) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    if key is not None:
        monkeypatch.setenv("LANGSMITH_API_KEY", key)
    environ: dict[str, str] = {}
    with pytest.raises(ConfigurationError, match="LANGSMITH_API_KEY is not set"):
        configure_tracing(Settings(), environ)
    assert environ == {}


def test_the_trace_records_ids_not_objects() -> None:
    assert _only_ids({"message": MESSAGE, "store": object(), "model": object()}) == {
        "message_id": "msg-1",
        "has_reply": False,
    }
    assert _only_ids({"message_id": "msg-2", "reply": "yes"}) == {"message_id": "msg-2", "has_reply": True}


def test_a_traced_function_works_with_tracing_off() -> None:
    assert os.environ.get("LANGSMITH_TRACING") is None

    @traced("double")
    def double(value: int) -> int:
        return value * 2

    assert double(21) == 42
