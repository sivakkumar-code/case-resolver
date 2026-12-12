"""Questions answered from the help articles, and suggested fixes on cases, through processing, storage and the CLI."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.language_models import BaseChatModel

from caseresolver import cli
from caseresolver.dataset import Company, load_company
from caseresolver.domain import Message
from caseresolver.processing import process_message
from caseresolver.routing import RoutingPolicy
from caseresolver.store import SQLiteStore
from fakes import StructuredFake, analysis, item

COMPANY = load_company()  # the demo company, with its help articles
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)

MESSAGE = Message.model_validate(
    {
        "id": "msg-1",
        "channel": "query",
        "sender": {"name": "Dev", "company": "Quanta"},
        "body": "Does the projects endpoint support pagination? Also the CSV export misses the Notes column.",
        "received_at": "2026-12-05T08:15:00Z",
    }
)
ANALYSIS = analysis(
    item("question", summary="Asks whether the projects endpoint supports pagination.", quotes=["pagination"]),
    item(
        "issue",
        summary="The CSV export misses the Notes column.",
        quotes=["CSV export misses the Notes column"],
        team="product-engineering",
        priority="normal",
    ),
)
PAGINATION = {
    "answered": True,
    "answer": "Yes. Send next_cursor as the cursor parameter to get the next page.",
    "sources": ["api > Pagination"],
    "support": ["List endpoints, such as /projects, return 100 results per page."],
}
CSV_FIX = {
    "answered": True,
    "answer": "Only visible columns are exported: show all columns, then export again.",
    "sources": ["exports > Columns missing from a CSV export"],
    "support": ["A CSV export includes only the columns that are visible in the report."],
}
NOT_ANSWERED = {"answered": False}


def process(tmp_path: Path, *replies: Any, company: Company = COMPANY) -> Any:  # noqa: ANN401
    store = SQLiteStore(tmp_path / "cases.db")
    model = StructuredFake(list(replies))
    outcome = process_message(MESSAGE, model=model, company=company, store=store, now=lambda: NOW)
    return outcome.result, store, model


def test_a_question_is_answered_and_an_issue_gets_a_suggested_fix(tmp_path: Path) -> None:
    result, store, model = process(tmp_path, ANALYSIS, PAGINATION, CSV_FIX)
    (answered,) = result.answers
    assert (answered.ref, answered.item_number, answered.question) == (
        "ANS-0001",
        1,
        "Asks whether the projects endpoint supports pagination.",
    )
    assert answered.reply.sources == ("api > Pagination",)
    (case,) = result.cases  # the answered question doesn't become a case
    assert case.suggested_fix is not None
    assert case.suggested_fix.sources == ("exports > Columns missing from a CSV export",)
    assert "[api > Pagination]" in model.received[1][1].text  # the answer call saw the found sections
    assert [a.ref for a in store.list_answers()] == ["ANS-0001"]


def test_unanswered_question_becomes_a_case_and_an_issue_without_a_fix(tmp_path: Path) -> None:
    result, _, _ = process(tmp_path, ANALYSIS, NOT_ANSWERED, NOT_ANSWERED)
    question, issue = result.cases
    assert (question.kind, question.team, question.routing[0]) == (
        "question",
        "customer-success",
        "no help article answers it",
    )
    assert issue.suggested_fix is None
    assert result.answers == ()


def test_failed_lookups_are_noted_and_nothing_is_lost(tmp_path: Path) -> None:
    error = ModelRateLimitError("slow down")
    result, _, _ = process(tmp_path, ANALYSIS, error, error)
    question, issue = result.cases
    assert question.routing[0] == "couldn't search the help articles (ModelRateLimitError)"
    assert issue.routing[-1] == "couldn't search the help articles (ModelRateLimitError)"


def test_no_team_for_unanswered_questions_means_no_case(tmp_path: Path) -> None:
    policy = RoutingPolicy.model_validate({})
    company = Company(COMPANY.directory, policy, COMPANY.help)
    result, _, _ = process(tmp_path, ANALYSIS, NOT_ANSWERED, NOT_ANSWERED, company=company)
    assert [c.kind for c in result.cases] == ["issue"]


# ---------- the CLI ----------


def use_model(monkeypatch: pytest.MonkeyPatch, *replies: Any) -> None:  # noqa: ANN401
    fake = StructuredFake(list(replies))

    def build(settings: object) -> BaseChatModel:
        return fake

    monkeypatch.setattr(cli, "build_chat_model", build)


def test_help_answers_in_the_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    question = item("question", summary="Asks about pagination.", quotes=["support pagination"])
    use_model(monkeypatch, analysis(question), PAGINATION)
    assert cli.main(["process", "--id", "msg-016"]) == 0
    assert capsys.readouterr().out == (
        "msg-016: processed\n"
        "\n"
        "1. ANS-0001  question → answered from the help articles\n"
        "   Asks about pagination.\n"
        "   answer: Yes. Send next_cursor as the cursor parameter to get the next page.\n"
        "   sources: api > Pagination\n"
    )
    assert cli.main(["answers"]) == 0
    assert capsys.readouterr().out == (
        "ANS-0001  msg-016  Asks about pagination.  [api > Pagination]\n1 answered question(s)\n"
    )


def test_a_suggested_fix_in_the_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    issue = item(
        "issue",
        summary="CSV export misses Notes.",
        quotes=["the last column (Notes) is missing"],
        team="product-engineering",
        priority="normal",
    )
    use_model(monkeypatch, analysis(issue), CSV_FIX)
    assert cli.main(["process", "--id", "msg-004"]) == 0
    out = capsys.readouterr().out
    assert "   suggested fix: Only visible columns are exported: show all columns, then export again.\n" in out
    assert out.endswith("   sources: exports > Columns missing from a CSV export\n")
    assert cli.main(["cases", "--number", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["suggested_fix"]["sources"] == [
        "exports > Columns missing from a CSV export"
    ]


def test_help_search(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["help-search", "I lost my phone, two-factor"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].endswith("  two-factor > Lost your phone")
    assert out.endswith(" section(s)\n")


def test_no_team_for_unanswered_questions_in_the_view() -> None:
    from caseresolver.views import _NO_ACTION

    assert _NO_ACTION["question"] == "not answered, and no case was opened"
