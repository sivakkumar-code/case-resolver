"""Where cases are kept. Code depends on the `CaseStore` interface; `SQLiteCaseStore` is the first implementation
(Postgres comes with the deployment step).

The same message never gets its cases twice: opening cases checks for the message's existing cases and inserts the
new ones in one write transaction, and the table has a unique (message_id, item_number) key as a backstop.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Protocol

from caseresolver.domain import Case, CaseDraft, CaseStatus
from caseresolver.errors import CaseResolverError

SCHEMA_VERSION = 1


class StoreError(CaseResolverError):
    """The case store can't be used, e.g. it was created by a newer version of Case Resolver."""


class CaseStore(Protocol):
    def open_cases(self, message_id: str, drafts: Sequence[CaseDraft], now: datetime) -> tuple[tuple[Case, ...], bool]:
        """Store the message's cases, unless it already has some. Returns its cases and whether they are new."""
        ...

    def cases_for_message(self, message_id: str) -> tuple[Case, ...]: ...

    def list_cases(self, team: str | None = None, status: CaseStatus | None = None) -> tuple[Case, ...]: ...

    def get(self, number: int) -> Case | None: ...


_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    number       INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id   TEXT    NOT NULL,
    item_number  INTEGER NOT NULL,
    team         TEXT,
    status       TEXT    NOT NULL,
    priority     TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    data         TEXT    NOT NULL,  -- the whole CaseDraft as JSON; the columns above are copies for filtering
    UNIQUE (message_id, item_number)
);
CREATE INDEX IF NOT EXISTS cases_by_team ON cases (team, status);
"""
_COLUMNS = "number, created_at, data"


class SQLiteCaseStore:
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
            db.executescript(_SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def open_cases(self, message_id: str, drafts: Sequence[CaseDraft], now: datetime) -> tuple[tuple[Case, ...], bool]:
        if any(draft.message_id != message_id for draft in drafts):
            raise ValueError("every draft must belong to the message")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")  # take the write lock first, so two writers can't both see "no cases"
            try:
                existing = self._select(db, "WHERE message_id = ?", (message_id,))
                if existing or not drafts:
                    db.execute("ROLLBACK")
                    return existing, False
                for draft in drafts:
                    db.execute(
                        "INSERT INTO cases (message_id, item_number, team, status, priority, created_at, data) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            message_id,
                            draft.item_number,
                            draft.team,
                            draft.status,
                            draft.priority,
                            now.isoformat(),
                            draft.model_dump_json(),
                        ),
                    )
                created = self._select(db, "WHERE message_id = ?", (message_id,))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return created, True

    def cases_for_message(self, message_id: str) -> tuple[Case, ...]:
        with self._connect() as db:
            return self._select(db, "WHERE message_id = ?", (message_id,))

    def list_cases(self, team: str | None = None, status: CaseStatus | None = None) -> tuple[Case, ...]:
        conditions, values = [], []
        if team is not None:
            conditions.append("team = ?")
            values.append(team)
        if status is not None:
            conditions.append("status = ?")
            values.append(status)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._connect() as db:
            return self._select(db, where, tuple(values))

    def get(self, number: int) -> Case | None:
        with self._connect() as db:
            found = self._select(db, "WHERE number = ?", (number,))
        return found[0] if found else None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # isolation_level=None: no hidden transactions; open_cases starts and ends its own
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def _select(db: sqlite3.Connection, where: str, values: tuple[object, ...]) -> tuple[Case, ...]:
        rows = db.execute(f"SELECT {_COLUMNS} FROM cases {where} ORDER BY number", values).fetchall()  # noqa: S608 - only our own fixed SQL pieces; values are parameters
        return tuple(
            Case.model_validate({**json.loads(data), "number": number, "created_at": created_at})
            for number, created_at, data in rows
        )
