import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from caseresolver.domain import CaseDraft, FeedbackDraft, Item, WinDecision, WinDraft
from caseresolver.store import SCHEMA_VERSION, SQLiteStore, StoreError

NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)


def case(message_id: str = "msg-1", item_number: int = 1, **fields: Any) -> CaseDraft:  # noqa: ANN401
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
            "routing": ["billing owns it (the model's choice)"],
            **fields,
        }
    )


def win(message_id: str = "msg-1", item_number: int = 2, **fields: Any) -> WinDraft:  # noqa: ANN401
    return WinDraft.model_validate(
        {
            "message_id": message_id,
            "item_number": item_number,
            "giver_name": "Ana",
            "giver_company": "Kestrel Foods",
            "recipient_person": "priya-raman",
            "recipient_note": "'Priya' matched Priya Raman (Billing)",
            "summary": "Ana thanks Priya.",
            "quotes": ["thanks Priya"],
            **fields,
        }
    )


def feedback(message_id: str = "msg-1", item_number: int = 3) -> FeedbackDraft:
    return FeedbackDraft(
        message_id=message_id, item_number=item_number, summary="Wants dark mode.", quotes=("dark mode",)
    )


ITEMS = [
    Item.model_validate(
        {
            "kind": "issue",
            "summary": "Charged twice.",
            "quotes": ["charged twice"],
            "team": "billing",
            "priority": "normal",
            "confidence": "high",
        }
    ),
]


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "data" / "cases.db")


def save(store: SQLiteStore, message_id: str = "msg-1", **parts: Any) -> Any:  # noqa: ANN401
    return store.save_result(
        message_id, ITEMS, parts.get("cases", []), parts.get("wins", []), parts.get("feedback", []), NOW
    )


# ---------- saving a message's result ----------


def test_saves_everything_with_numbers(store: SQLiteStore) -> None:
    result, created = save(store, cases=[case()], wins=[win()], feedback=[feedback()])
    assert created
    assert [c.ref for c in result.cases] == ["CASE-0001"]
    assert [w.ref for w in result.wins] == ["WIN-0001"]
    assert [f.ref for f in result.feedback] == ["FB-0001"]
    assert result.wins[0].status == "pending"
    assert result.record.processed_at == NOW
    assert result.record.items == tuple(ITEMS)
    assert result.cases[0].model_dump(exclude={"number", "created_at"}) == case().model_dump()  # nothing lost
    assert store.result_for_message("msg-1") == result


def test_a_message_with_nothing_to_store_is_still_recorded(store: SQLiteStore) -> None:
    result, created = save(store)
    assert created
    assert (result.cases, result.wins, result.feedback) == ((), (), ())
    assert save(store)[1] is False  # sent again: already processed


def test_the_same_message_is_saved_once(store: SQLiteStore) -> None:
    first, _ = save(store, cases=[case()])
    again, created = save(store, cases=[case(summary="A different reading of it.")])
    assert not created
    assert again == first
    assert len(store.list_cases()) == 1


def test_parallel_writers_save_it_once(store: SQLiteStore) -> None:
    results: list[bool] = []

    def save_once() -> None:
        results.append(save(store, cases=[case(), case(item_number=2)], wins=[win(item_number=3)])[1])

    threads = [threading.Thread(target=save_once) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [False] * 7 + [True]
    assert (len(store.list_cases()), len(store.list_wins())) == (2, 1)


def test_all_or_nothing(store: SQLiteStore) -> None:
    with pytest.raises(sqlite3.IntegrityError):  # two wins for one item: the unique key stops the second
        save(store, cases=[case()], wins=[win(), win()])
    assert store.list_cases() == ()
    assert store.result_for_message("msg-1") is None


def test_drafts_must_belong_to_the_message(store: SQLiteStore) -> None:
    with pytest.raises(ValueError, match="every draft must belong to the message"):
        save(store, wins=[win(message_id="msg-2")])


def test_unknown_message(store: SQLiteStore) -> None:
    assert store.result_for_message("msg-9") is None


# ---------- lists and lookups ----------


def test_case_filters(store: SQLiteStore) -> None:
    save(store, "msg-1", cases=[case()])
    save(store, "msg-2", cases=[case("msg-2", team="security")])
    save(store, "msg-3", cases=[case("msg-3", team=None, status="needs_review")])
    assert [c.message_id for c in store.list_cases(team="billing")] == ["msg-1"]
    assert [c.message_id for c in store.list_cases(status="needs_review")] == ["msg-3"]
    assert [c.message_id for c in store.list_cases(team="security", status="open")] == ["msg-2"]
    assert store.get_case(2) is not None
    assert store.get_case(99) is None


def test_feedback_list(store: SQLiteStore) -> None:
    save(store, "msg-1", feedback=[feedback()])
    assert [f.summary for f in store.list_feedback()] == ["Wants dark mode."]


# ---------- deciding on a win post ----------


def test_a_decision_is_saved(store: SQLiteStore) -> None:
    save(store, wins=[win()])
    post = store.get_win(1)
    assert post is not None
    decision = WinDecision(verdict="approved", by="maria", at=NOW)
    store.update_win(post.model_copy(update={"status": "approved", "decision": decision}))
    stored = store.get_win(1)
    assert stored is not None
    assert (stored.status, stored.decision) == ("approved", decision)
    assert [w.ref for w in store.list_wins(status="approved")] == ["WIN-0001"]
    assert store.list_wins(status="pending") == ()


def test_the_second_decision_fails(store: SQLiteStore) -> None:
    """Two people deciding at once: the second can't overwrite the first."""
    save(store, wins=[win()])
    post = store.get_win(1)
    assert post is not None
    approved = post.model_copy(
        update={"status": "approved", "decision": WinDecision(verdict="approved", by="a", at=NOW)}
    )
    rejected = post.model_copy(
        update={"status": "rejected", "decision": WinDecision(verdict="rejected", by="b", at=NOW, reason="no")}
    )
    store.update_win(approved)
    with pytest.raises(StoreError, match="WIN-0001 was already approved"):
        store.update_win(rejected)


def test_deciding_a_post_that_does_not_exist(store: SQLiteStore) -> None:
    save(store, wins=[win()])
    post = store.get_win(1)
    assert post is not None
    with pytest.raises(StoreError, match="no post WIN-0007"):
        store.update_win(post.model_copy(update={"number": 7}))


# ---------- schema versions ----------


def test_data_survives_a_new_store_object(tmp_path: Path) -> None:
    save(SQLiteStore(tmp_path / "cases.db"), cases=[case()])
    assert len(SQLiteStore(tmp_path / "cases.db").list_cases()) == 1


def test_upgrades_a_version_1_database(tmp_path: Path) -> None:
    """Version 1 (step 04) had only the cases table. Its messages must stay processed after the upgrade."""
    path = tmp_path / "cases.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE cases (number INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT NOT NULL, "
            "item_number INTEGER NOT NULL, team TEXT, status TEXT NOT NULL, priority TEXT NOT NULL, "
            "created_at TEXT NOT NULL, data TEXT NOT NULL, UNIQUE (message_id, item_number))"
        )
        for number in (1, 2):
            db.execute(
                "INSERT INTO cases (message_id, item_number, team, status, priority, created_at, data) "
                "VALUES ('msg-1', ?, 'billing', 'open', 'normal', ?, ?)",
                (number, f"2026-12-1{number}T09:00:00+00:00", case(item_number=number).model_dump_json()),
            )
        db.execute("PRAGMA user_version = 1")
        db.commit()

    store = SQLiteStore(path)
    result = store.result_for_message("msg-1")
    assert result is not None
    assert result.record.items is None  # no analysis was kept in version 1
    assert result.record.processed_at == datetime(2026, 12, 11, 9, 0, tzinfo=UTC)  # its first case's time
    assert [c.ref for c in result.cases] == ["CASE-0001", "CASE-0002"]
    assert save(store)[1] is False  # still counts as processed
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_refuses_a_database_from_a_newer_version(tmp_path: Path) -> None:
    path = tmp_path / "cases.db"
    SQLiteStore(path)
    with closing(sqlite3.connect(path)) as db:  # `with connect()` alone commits but doesn't close
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(StoreError, match="created by a newer version"):
        SQLiteStore(path)


# ---------- model rules ----------


def test_an_open_case_needs_a_team() -> None:
    with pytest.raises(ValidationError, match="an open case needs a team"):
        case(team=None)


def test_only_case_kinds_become_cases() -> None:
    with pytest.raises(ValidationError, match="'appreciation' item does not become a case"):
        case(kind="appreciation")


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"recipient_team": "billing"}, "a person or a team, not both"),
        ({"needs_recipient": True}, "doesn't need a recipient"),
    ],
)
def test_win_draft_rules(fields: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        win(**fields)
