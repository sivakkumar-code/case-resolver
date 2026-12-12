from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from langchain_core.exceptions import ModelRateLimitError

from caseresolver.domain import CaseDraft, Item
from caseresolver.similar import MAX_CANDIDATES, WINDOW, candidates_for, link_same_problems
from caseresolver.store import SQLiteStore
from fakes import StructuredFake

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
ITEM = Item.model_validate(
    {
        "kind": "issue",
        "summary": "x" * 10,
        "quotes": ["x"],
        "team": "platform",
        "priority": "high",
        "confidence": "high",
    }
)


def draft(message_id: str, summary: str = "Every page shows error 503.", **fields: Any) -> CaseDraft:  # noqa: ANN401
    return CaseDraft.model_validate(
        {
            "message_id": message_id,
            "item_number": 1,
            "kind": "issue",
            "team": "platform",
            "priority": "urgent",
            "status": "open",
            "summary": summary,
            "quotes": ["error 503"],
            "channel": "email",
            "sender": {},
            "routing": ["platform owns it (the model's choice)"],
            **fields,
        }
    )


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "cases.db")


def stored(store: SQLiteStore, message_id: str, when: datetime = NOW, **fields: Any) -> int:  # noqa: ANN401
    result, _ = store.save_result(message_id, [ITEM], [draft(message_id, **fields)], [], [], when)
    return result.cases[0].number


def same(case_number: int | None, reason: str = "Both are the 503 outage.") -> dict[str, Any]:
    return {"case_number": case_number, "reason": reason}


# ---------- which open cases are compared ----------


def test_candidates_are_recent_open_issues_of_the_same_team(store: SQLiteStore) -> None:
    keep = stored(store, "m-recent")
    stored(store, "m-old", when=NOW - WINDOW - timedelta(minutes=1))
    stored(store, "m-other-team", team="billing")
    stored(store, "m-vague", status="needs_review")  # waiting for review: not compared
    stored(store, "m-refund", kind="refund_request")
    assert [c.number for c in candidates_for(draft("new"), store, NOW)] == [keep]


def test_only_the_most_recent_candidates(store: SQLiteStore) -> None:
    for n in range(MAX_CANDIDATES + 2):
        stored(store, f"m-{n}")
    found = candidates_for(draft("new"), store, NOW)
    assert len(found) == MAX_CANDIDATES
    assert found[0].number == MAX_CANDIDATES + 2  # newest first


def test_no_candidates_for_other_kinds_or_without_a_team(store: SQLiteStore) -> None:
    stored(store, "m-1")
    assert candidates_for(draft("new", kind="complaint"), store, NOW) == []
    assert candidates_for(draft("new", team=None, status="needs_review"), store, NOW) == []
    assert candidates_for(draft("m-1"), store, NOW) == []  # never compared with its own message


# ---------- linking ----------


def test_links_to_the_case_the_model_names(store: SQLiteStore) -> None:
    first = stored(store, "m-1")
    model = StructuredFake([same(first)])
    (linked,) = link_same_problems(model, [draft("new")], store, NOW)
    assert linked.same_problem_as == first
    assert linked.routing[-1] == "same problem as CASE-0001: Both are the 503 outage."
    prompt = model.received[0][1].text
    assert "<open_cases>\n- 1: Every page shows error 503.\n</open_cases>" in prompt
    assert 'The sender\'s words: "error 503"' in prompt


def test_a_repeat_of_a_repeat_links_to_the_first_report(store: SQLiteStore) -> None:
    first = stored(store, "m-1")
    stored(store, "m-2", same_problem_as=first)
    (linked,) = link_same_problems(StructuredFake([same(2)]), [draft("new")], store, NOW)
    assert linked.same_problem_as == first


def test_a_first_report_that_is_no_longer_open_is_skipped(store: SQLiteStore) -> None:
    """Found in a real run: a link to a vague case (waiting for review) must not spread to new cases."""
    vague = stored(store, "m-vague", status="needs_review", team=None)
    stored(store, "m-2", same_problem_as=vague)
    (linked,) = link_same_problems(StructuredFake([same(2)]), [draft("new")], store, NOW)
    assert linked.same_problem_as == 2


@pytest.mark.parametrize("answer", [same(None), same(99), {"case_number": "one"}])
def test_no_link_for_none_an_unknown_number_or_an_unusable_answer(store: SQLiteStore, answer: dict[str, Any]) -> None:
    stored(store, "m-1")
    new = draft("new")
    assert link_same_problems(StructuredFake([answer]), [new], store, NOW) == [new]


def test_no_model_call_without_candidates(store: SQLiteStore) -> None:
    model = StructuredFake([])  # any call would fail the test
    new = draft("new")
    assert link_same_problems(model, [new], store, NOW) == [new]


def test_a_failed_check_never_loses_the_case(store: SQLiteStore) -> None:
    stored(store, "m-1")
    (kept,) = link_same_problems(StructuredFake([ModelRateLimitError("slow down")]), [draft("new")], store, NOW)
    assert kept.same_problem_as is None
    assert kept.routing[-1] == "couldn't check for an open case about the same problem (ModelRateLimitError)"
