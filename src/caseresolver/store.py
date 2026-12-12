"""Where results are kept: cases, win posts, feedback, and a record of every processed message.

Code depends on the `Store` interface; `SQLiteStore` is the first implementation (Postgres comes with deployment).

A message is processed once. `save_result` checks for the message's record and writes the record, its cases, posts
and feedback in one write transaction: all or nothing. Unique keys on (message_id, item_number) are a backstop.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from caseresolver.domain import (
    Case,
    CaseDraft,
    CaseStatus,
    Feedback,
    FeedbackDraft,
    Item,
    MessageRecord,
    WinDraft,
    WinPost,
    WinStatus,
)
from caseresolver.errors import CaseResolverError

SCHEMA_VERSION = 2


class StoreError(CaseResolverError):
    """The store can't do what was asked; the message says why."""


@dataclass(frozen=True)
class Result:
    """What happened to one message."""

    record: MessageRecord
    cases: tuple[Case, ...] = ()
    wins: tuple[WinPost, ...] = ()
    feedback: tuple[Feedback, ...] = ()


class Store(Protocol):
    def save_result(
        self,
        message_id: str,
        items: Sequence[Item],
        cases: Sequence[CaseDraft],
        wins: Sequence[WinDraft],
        feedback: Sequence[FeedbackDraft],
        now: datetime,
    ) -> tuple[Result, bool]:
        """Store everything for the message, unless it was processed before. Returns its result and whether it's new."""
        ...

    def result_for_message(self, message_id: str) -> Result | None: ...

    def list_cases(self, team: str | None = None, status: CaseStatus | None = None) -> tuple[Case, ...]: ...

    def get_case(self, number: int) -> Case | None: ...

    def list_wins(self, status: WinStatus | None = None) -> tuple[WinPost, ...]: ...

    def get_win(self, number: int) -> WinPost | None: ...

    def update_win(self, post: WinPost) -> WinPost:
        """Save a decision on a pending post. Fails if someone else decided first."""
        ...

    def list_feedback(self) -> tuple[Feedback, ...]: ...


# Each statement on its own: sqlite3's executescript() would commit the surrounding transaction first.
_CREATE = (
    """CREATE TABLE IF NOT EXISTS cases (
        number       INTEGER PRIMARY KEY AUTOINCREMENT,
        message_id   TEXT    NOT NULL,
        item_number  INTEGER NOT NULL,
        team         TEXT,
        status       TEXT    NOT NULL,
        priority     TEXT    NOT NULL,
        created_at   TEXT    NOT NULL,
        data         TEXT    NOT NULL,  -- the whole CaseDraft as JSON; the columns above are copies for filtering
        UNIQUE (message_id, item_number)
    )""",
    "CREATE INDEX IF NOT EXISTS cases_by_team ON cases (team, status)",
    """CREATE TABLE IF NOT EXISTS wins (
        number       INTEGER PRIMARY KEY AUTOINCREMENT,
        message_id   TEXT    NOT NULL,
        item_number  INTEGER NOT NULL,
        status       TEXT    NOT NULL,
        created_at   TEXT    NOT NULL,
        data         TEXT    NOT NULL,
        UNIQUE (message_id, item_number)
    )""",
    """CREATE TABLE IF NOT EXISTS feedback (
        number       INTEGER PRIMARY KEY AUTOINCREMENT,
        message_id   TEXT    NOT NULL,
        item_number  INTEGER NOT NULL,
        created_at   TEXT    NOT NULL,
        data         TEXT    NOT NULL,
        UNIQUE (message_id, item_number)
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        message_id   TEXT PRIMARY KEY,
        processed_at TEXT NOT NULL,
        items        TEXT  -- the analysis as JSON; NULL for messages processed before version 2
    )""",
)
# Version 1 stored only cases. Its messages get records without an analysis, so they still count as processed.
_UPGRADE_FROM_1 = (
    "INSERT OR IGNORE INTO messages (message_id, processed_at, items) "
    "SELECT message_id, MIN(created_at), NULL FROM cases GROUP BY message_id"
)


class SQLiteStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise StoreError(
                    f"{path} was created by a newer version of Case Resolver (schema {version}, this one knows "
                    f"{SCHEMA_VERSION})"
                )
            if version < SCHEMA_VERSION:
                with _transaction(db):
                    for statement in _CREATE:
                        db.execute(statement)
                    if version == 1:
                        db.execute(_UPGRADE_FROM_1)
                    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # ---------- processing a message ----------

    def save_result(
        self,
        message_id: str,
        items: Sequence[Item],
        cases: Sequence[CaseDraft],
        wins: Sequence[WinDraft],
        feedback: Sequence[FeedbackDraft],
        now: datetime,
    ) -> tuple[Result, bool]:
        owners = {d.message_id for d in cases} | {d.message_id for d in wins} | {d.message_id for d in feedback}
        if owners - {message_id}:
            raise ValueError("every draft must belong to the message")
        created_at = now.isoformat()
        with self._connect() as db, _transaction(db):
            existing = self._result(db, message_id)
            if existing is not None:
                return existing, False
            for case in cases:
                db.execute(
                    "INSERT INTO cases (message_id, item_number, team, status, priority, created_at, data) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        message_id,
                        case.item_number,
                        case.team,
                        case.status,
                        case.priority,
                        created_at,
                        case.model_dump_json(),
                    ),
                )
            for win in wins:
                db.execute(
                    "INSERT INTO wins (message_id, item_number, status, created_at, data) VALUES (?, ?, ?, ?, ?)",
                    (message_id, win.item_number, "pending", created_at, win.model_dump_json()),
                )
            for entry in feedback:
                db.execute(
                    "INSERT INTO feedback (message_id, item_number, created_at, data) VALUES (?, ?, ?, ?)",
                    (message_id, entry.item_number, created_at, entry.model_dump_json()),
                )
            analysis = json.dumps([item.model_dump(mode="json") for item in items])
            db.execute(
                "INSERT INTO messages (message_id, processed_at, items) VALUES (?, ?, ?)",
                (message_id, created_at, analysis),
            )
            result = self._result(db, message_id)
        if result is None:  # pragma: no cover - just written in the same transaction
            raise StoreError(f"the result for {message_id} could not be read back")
        return result, True

    def result_for_message(self, message_id: str) -> Result | None:
        with self._connect() as db:
            return self._result(db, message_id)

    # ---------- cases ----------

    def list_cases(self, team: str | None = None, status: CaseStatus | None = None) -> tuple[Case, ...]:
        where, values = _filters(team=team, status=status)
        with self._connect() as db:
            return _select(db, Case, "cases", where, values)

    def get_case(self, number: int) -> Case | None:
        with self._connect() as db:
            return _one(_select(db, Case, "cases", "WHERE number = ?", (number,)))

    # ---------- win posts ----------

    def list_wins(self, status: WinStatus | None = None) -> tuple[WinPost, ...]:
        where, values = _filters(status=status)
        with self._connect() as db:
            return _select(db, WinPost, "wins", where, values)

    def get_win(self, number: int) -> WinPost | None:
        with self._connect() as db:
            return _one(_select(db, WinPost, "wins", "WHERE number = ?", (number,)))

    def update_win(self, post: WinPost) -> WinPost:
        data = post.model_dump_json(exclude={"number", "created_at"})
        with self._connect() as db:
            # "AND status = 'pending'": if two people decide at once, the second one fails instead of overwriting
            changed = db.execute(
                "UPDATE wins SET status = ?, data = ? WHERE number = ? AND status = 'pending'",
                (post.status, data, post.number),
            ).rowcount
            if changed == 0:
                current = _one(_select(db, WinPost, "wins", "WHERE number = ?", (post.number,)))
                raise StoreError(f"{post.ref} was already {current.status}" if current else f"no post {post.ref}")
        return post

    # ---------- feedback ----------

    def list_feedback(self) -> tuple[Feedback, ...]:
        with self._connect() as db:
            return _select(db, Feedback, "feedback", "", ())

    # ---------- helpers ----------

    def _result(self, db: sqlite3.Connection, message_id: str) -> Result | None:
        row = db.execute("SELECT processed_at, items FROM messages WHERE message_id = ?", (message_id,)).fetchone()
        if row is None:
            return None
        processed_at, items = row
        record = MessageRecord.model_validate(
            {"message_id": message_id, "processed_at": processed_at, "items": json.loads(items) if items else None}
        )
        by_message = "WHERE message_id = ?"
        return Result(
            record=record,
            cases=_select(db, Case, "cases", by_message, (message_id,)),
            wins=_select(db, WinPost, "wins", by_message, (message_id,)),
            feedback=_select(db, Feedback, "feedback", by_message, (message_id,)),
        )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # isolation_level=None: no hidden transactions; the only ones are those started by _transaction
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            yield db
        finally:
            db.close()


@contextmanager
def _transaction(db: sqlite3.Connection) -> Iterator[None]:
    db.execute("BEGIN IMMEDIATE")  # take the write lock first, so two writers can't both see "not processed yet"
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")


def _filters(**columns: str | None) -> tuple[str, tuple[object, ...]]:
    used = {name: value for name, value in columns.items() if value is not None}
    where = " AND ".join(f"{name} = ?" for name in used)  # names come from our own code, never from input
    return (f"WHERE {where}" if where else ""), tuple(used.values())


def _select[M: BaseModel](
    db: sqlite3.Connection, model: type[M], table: str, where: str, values: tuple[object, ...]
) -> tuple[M, ...]:
    rows = db.execute(f"SELECT number, created_at, data FROM {table} {where} ORDER BY number", values).fetchall()  # noqa: S608 - table and where are our own fixed SQL; values are parameters
    return tuple(
        model.model_validate({**json.loads(data), "number": number, "created_at": created_at})
        for number, created_at, data in rows
    )


def _one[M](found: tuple[M, ...]) -> M | None:
    return found[0] if found else None
