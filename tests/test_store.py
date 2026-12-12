import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from caseresolver.domain import CaseDraft
from caseresolver.store import SCHEMA_VERSION, SQLiteCaseStore, StoreError

NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)


def draft(message_id: str = "msg-1", item_number: int = 1, **fields: Any) -> CaseDraft:  # noqa: ANN401
    return CaseDraft.model_validate(
        {
            "message_id": message_id,
            "item_number": item_number,
            "kind": "issue",
            "team": "billing",
            "priority": "normal",
            "status": "open",
            "summary": "Charged twice.",
            "quotes": ["charged twice"],
            "channel": "email",
            "sender": {"name": "Ana", "company": "Kestrel Foods"},
            "subject": "Charged twice",
            "routing": ["billing owns it (the model's choice)"],
            **fields,
        }
    )


@pytest.fixture
def store(tmp_path: Path) -> SQLiteCaseStore:
    return SQLiteCaseStore(tmp_path / "data" / "cases.db")


def test_opens_cases_with_numbers_and_keeps_every_field(store: SQLiteCaseStore) -> None:
    first, second = draft(item_number=1), draft(item_number=2, kind="refund_request", priority="high")
    cases, created = store.open_cases("msg-1", [first, second], NOW)
    assert created
    assert [c.ref for c in cases] == ["CASE-0001", "CASE-0002"]
    assert cases[0].created_at == NOW
    assert cases[0].model_dump(exclude={"number", "created_at"}) == first.model_dump()  # nothing lost on the way
    assert store.get(2) == cases[1]


def test_the_same_message_never_gets_cases_twice(store: SQLiteCaseStore) -> None:
    first, _ = store.open_cases("msg-1", [draft()], NOW)
    again, created = store.open_cases("msg-1", [draft(summary="A different reading of it.")], NOW)
    assert not created
    assert again == first
    assert len(store.list_cases()) == 1


def test_parallel_writers_create_the_cases_once(store: SQLiteCaseStore) -> None:
    results: list[bool] = []

    def open_once() -> None:
        results.append(store.open_cases("msg-1", [draft(), draft(item_number=2)], NOW)[1])

    threads = [threading.Thread(target=open_once) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [False] * 7 + [True]
    assert len(store.list_cases()) == 2


def test_a_message_with_no_case_items_stores_nothing(store: SQLiteCaseStore) -> None:
    assert store.open_cases("msg-1", [], NOW) == ((), False)


def test_drafts_must_belong_to_the_message(store: SQLiteCaseStore) -> None:
    with pytest.raises(ValueError, match="every draft must belong to the message"):
        store.open_cases("msg-1", [draft(message_id="msg-2")], NOW)


def test_a_failed_insert_leaves_nothing_behind(store: SQLiteCaseStore) -> None:
    with pytest.raises(sqlite3.IntegrityError):  # two drafts for the same item: the unique key stops the second
        store.open_cases("msg-1", [draft(), draft()], NOW)
    assert store.list_cases() == ()


def test_list_filters(store: SQLiteCaseStore) -> None:
    store.open_cases("msg-1", [draft()], NOW)
    store.open_cases("msg-2", [draft("msg-2", team="security")], NOW)
    store.open_cases("msg-3", [draft("msg-3", team=None, status="needs_review")], NOW)
    assert [c.message_id for c in store.list_cases(team="billing")] == ["msg-1"]
    assert [c.message_id for c in store.list_cases(status="needs_review")] == ["msg-3"]
    assert [c.message_id for c in store.list_cases(team="security", status="open")] == ["msg-2"]
    assert store.cases_for_message("msg-2")[0].team == "security"
    assert store.get(99) is None


def test_data_survives_a_new_store_object(tmp_path: Path) -> None:
    SQLiteCaseStore(tmp_path / "cases.db").open_cases("msg-1", [draft()], NOW)
    assert len(SQLiteCaseStore(tmp_path / "cases.db").list_cases()) == 1


def test_refuses_a_database_from_a_newer_version(tmp_path: Path) -> None:
    path = tmp_path / "cases.db"
    SQLiteCaseStore(path)
    with closing(sqlite3.connect(path)) as db:  # `with connect()` alone commits but doesn't close
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(StoreError, match="created by a newer version"):
        SQLiteCaseStore(path)


def test_an_open_case_needs_a_team() -> None:
    with pytest.raises(ValidationError, match="an open case needs a team"):
        draft(team=None)


def test_only_case_kinds_become_cases() -> None:
    with pytest.raises(ValidationError, match="'question' item does not become a case"):
        draft(kind="question")
