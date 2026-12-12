"""Where results are kept: cases, win posts, feedback, answers, a record of every processed message, and messages
waiting for the sender's reply.

Code depends on the `Store` interface; `SQLiteStore` is the first implementation (Postgres comes with deployment).

A message is processed once. `save_result` checks for the message's record and writes the record, its cases, posts
and feedback in one write transaction: all or nothing. Unique keys on (message_id, item_number) are a backstop.
"""

import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from caseresolver.domain import (
    Answer,
    AnswerDraft,
    Case,
    CaseDraft,
    CaseStatus,
    Clarification,
    Feedback,
    FeedbackDraft,
    FollowUp,
    HeldMessage,
    Item,
    MessageRecord,
    WinDraft,
    WinPost,
    WinStatus,
)
from caseresolver.errors import CaseResolverError


class StoreError(CaseResolverError):
    """The store can't do what was asked; the message says why."""


@dataclass(frozen=True)
class Result:
    """What happened to one message."""

    record: MessageRecord
    cases: tuple[Case, ...] = ()
    wins: tuple[WinPost, ...] = ()
    feedback: tuple[Feedback, ...] = ()
    answers: tuple[Answer, ...] = ()


class Store(Protocol):
    def save_result(
        self,
        message_id: str,
        items: Sequence[Item],
        cases: Sequence[CaseDraft],
        wins: Sequence[WinDraft],
        feedback: Sequence[FeedbackDraft],
        now: datetime,
        follow_up: FollowUp | None = None,
        skipped_questions: Sequence[str] = (),
        answers: Sequence[AnswerDraft] = (),
    ) -> tuple[Result, bool]:
        """Store everything for the message, unless it was processed before. Returns its result and whether it's new.

        A message that was waiting for the sender's reply stops waiting in the same transaction.
        """
        ...

    def result_for_message(self, message_id: str) -> Result | None: ...

    def ask(self, clarification: Clarification) -> bool:
        """Keep a message that waits for the sender's reply. False if it is already waiting or was processed."""
        ...

    def waiting_for(self, message_id: str) -> Clarification | None: ...

    def list_waiting(self) -> tuple[Clarification, ...]: ...

    def hold(self, held: HeldMessage) -> HeldMessage | None:
        """Keep a message whose processing failed (counting the attempts). None if it was processed meanwhile."""
        ...

    def held_for(self, message_id: str) -> HeldMessage | None: ...

    def list_held(self) -> tuple[HeldMessage, ...]: ...

    def use(self, day: str, limits: Mapping[str, int]) -> bool:
        """Count one use for every subject, only if every subject is under its limit. Returns whether it counted."""
        ...

    def usage(self, day: str) -> dict[str, int]: ...

    def list_cases(self, team: str | None = None, status: CaseStatus | None = None) -> tuple[Case, ...]: ...

    def get_case(self, number: int) -> Case | None: ...

    def list_wins(self, status: WinStatus | None = None) -> tuple[WinPost, ...]: ...

    def get_win(self, number: int) -> WinPost | None: ...

    def update_win(self, post: WinPost) -> WinPost:
        """Save a decision on a pending post. Fails if someone else decided first."""
        ...

    def list_feedback(self) -> tuple[Feedback, ...]: ...

    def list_answers(self) -> tuple[Answer, ...]: ...


# The upgrade to each schema version, applied in order from the database's version. Each statement runs on its own:
# sqlite3's executescript() would commit the surrounding transaction first.
_UPGRADES: dict[int, tuple[str, ...]] = {
    1: (  # step 04: cases
        """CREATE TABLE cases (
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
        "CREATE INDEX cases_by_team ON cases (team, status)",
    ),
    2: (  # step 05: win posts, feedback, a record per message
        """CREATE TABLE wins (
            number       INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id   TEXT    NOT NULL,
            item_number  INTEGER NOT NULL,
            status       TEXT    NOT NULL,
            created_at   TEXT    NOT NULL,
            data         TEXT    NOT NULL,
            UNIQUE (message_id, item_number)
        )""",
        """CREATE TABLE feedback (
            number       INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id   TEXT    NOT NULL,
            item_number  INTEGER NOT NULL,
            created_at   TEXT    NOT NULL,
            data         TEXT    NOT NULL,
            UNIQUE (message_id, item_number)
        )""",
        """CREATE TABLE messages (
            message_id   TEXT PRIMARY KEY,
            processed_at TEXT NOT NULL,
            items        TEXT  -- the analysis as JSON; NULL for messages processed before version 2
        )""",
        # messages processed in version 1 get records without an analysis, so they still count as processed
        "INSERT INTO messages (message_id, processed_at, items) "
        "SELECT message_id, MIN(created_at), NULL FROM cases GROUP BY message_id",
    ),
    3: (  # step 07: questions to the sender
        """CREATE TABLE questions (
            message_id   TEXT PRIMARY KEY,
            asked_at     TEXT NOT NULL,
            data         TEXT NOT NULL  -- the whole Clarification as JSON
        )""",
        "ALTER TABLE messages ADD COLUMN follow_up TEXT",  # JSON: the questions, and the reply or that none came
    ),
    4: (  # step 09: questions answered from the help articles
        """CREATE TABLE answers (
            number       INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id   TEXT    NOT NULL,
            item_number  INTEGER NOT NULL,
            created_at   TEXT    NOT NULL,
            data         TEXT    NOT NULL,
            UNIQUE (message_id, item_number)
        )""",
    ),
    5: (  # step 10: messages held because the model failed; never lost
        """CREATE TABLE held (
            message_id   TEXT PRIMARY KEY,
            held_at      TEXT NOT NULL,
            data         TEXT NOT NULL  -- the whole HeldMessage as JSON
        )""",
    ),
    6: (  # step 11: daily use of the server's model key, for the API's caps
        """CREATE TABLE usage (
            day          TEXT    NOT NULL,  -- UTC date, YYYY-MM-DD
            subject      TEXT    NOT NULL,  -- "all", or "visitor:<id>"
            count        INTEGER NOT NULL,
            PRIMARY KEY (day, subject)
        )""",
    ),
}
SCHEMA_VERSION = max(_UPGRADES)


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
                with _transaction(db):  # all or nothing: a failed upgrade leaves the old version intact
                    # read again under the write lock: another process may have upgraded it meanwhile
                    version = db.execute("PRAGMA user_version").fetchone()[0]
                    for target in range(version + 1, SCHEMA_VERSION + 1):
                        for statement in _UPGRADES[target]:
                            db.execute(statement)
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
        follow_up: FollowUp | None = None,
        skipped_questions: Sequence[str] = (),
        answers: Sequence[AnswerDraft] = (),
    ) -> tuple[Result, bool]:
        owners = (
            {d.message_id for d in cases}
            | {d.message_id for d in wins}
            | {d.message_id for d in feedback}
            | {d.message_id for d in answers}
        )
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
            for answered in answers:
                db.execute(
                    "INSERT INTO answers (message_id, item_number, created_at, data) VALUES (?, ?, ?, ?)",
                    (message_id, answered.item_number, created_at, answered.model_dump_json()),
                )
            analysis = json.dumps([item.model_dump(mode="json") for item in items])
            asked = json.dumps(
                {
                    "follow_up": follow_up.model_dump(mode="json") if follow_up else None,
                    "skipped_questions": list(skipped_questions),
                }
            )
            db.execute(
                "INSERT INTO messages (message_id, processed_at, items, follow_up) VALUES (?, ?, ?, ?)",
                (message_id, created_at, analysis, asked),
            )
            db.execute("DELETE FROM questions WHERE message_id = ?", (message_id,))
            db.execute("DELETE FROM held WHERE message_id = ?", (message_id,))
            result = self._result(db, message_id)
        if result is None:  # pragma: no cover - just written in the same transaction
            raise StoreError(f"the result for {message_id} could not be read back")
        return result, True

    def result_for_message(self, message_id: str) -> Result | None:
        with self._connect() as db:
            return self._result(db, message_id)

    # ---------- messages waiting for the sender ----------

    def ask(self, clarification: Clarification) -> bool:
        message_id = clarification.message.id
        with self._connect() as db, _transaction(db):
            processed = db.execute("SELECT 1 FROM messages WHERE message_id = ?", (message_id,)).fetchone()
            waiting = db.execute("SELECT 1 FROM questions WHERE message_id = ?", (message_id,)).fetchone()
            if processed or waiting:
                return False
            db.execute(
                "INSERT INTO questions (message_id, asked_at, data) VALUES (?, ?, ?)",
                (message_id, clarification.asked_at.isoformat(), clarification.model_dump_json()),
            )
            db.execute("DELETE FROM held WHERE message_id = ?", (message_id,))
        return True

    def waiting_for(self, message_id: str) -> Clarification | None:
        with self._connect() as db:
            row = db.execute("SELECT data FROM questions WHERE message_id = ?", (message_id,)).fetchone()
        return Clarification.model_validate_json(row[0]) if row else None

    def list_waiting(self) -> tuple[Clarification, ...]:
        with self._connect() as db:
            rows = db.execute("SELECT data FROM questions ORDER BY asked_at, message_id").fetchall()
        return tuple(Clarification.model_validate_json(data) for (data,) in rows)

    # ---------- messages held after a failure ----------

    def hold(self, held: HeldMessage) -> HeldMessage | None:
        message_id = held.message.id
        with self._connect() as db, _transaction(db):
            if db.execute("SELECT 1 FROM messages WHERE message_id = ?", (message_id,)).fetchone():
                return None
            row = db.execute("SELECT data FROM held WHERE message_id = ?", (message_id,)).fetchone()
            if row is not None:
                earlier = HeldMessage.model_validate_json(row[0])
                held = held.model_copy(update={"attempts": earlier.attempts + 1, "reply": held.reply or earlier.reply})
            db.execute(
                "INSERT OR REPLACE INTO held (message_id, held_at, data) VALUES (?, ?, ?)",
                (message_id, held.held_at.isoformat(), held.model_dump_json()),
            )
        return held

    def held_for(self, message_id: str) -> HeldMessage | None:
        with self._connect() as db:
            row = db.execute("SELECT data FROM held WHERE message_id = ?", (message_id,)).fetchone()
        return HeldMessage.model_validate_json(row[0]) if row else None

    def list_held(self) -> tuple[HeldMessage, ...]:
        with self._connect() as db:
            rows = db.execute("SELECT data FROM held ORDER BY held_at, message_id").fetchall()
        return tuple(HeldMessage.model_validate_json(data) for (data,) in rows)

    # ---------- daily usage ----------

    def use(self, day: str, limits: Mapping[str, int]) -> bool:
        with self._connect() as db, _transaction(db):  # check and count together: two requests can't both squeeze in
            for subject, limit in limits.items():
                row = db.execute("SELECT count FROM usage WHERE day = ? AND subject = ?", (day, subject)).fetchone()
                if (row[0] if row else 0) >= limit:
                    return False
            for subject in limits:
                db.execute(
                    "INSERT INTO usage (day, subject, count) VALUES (?, ?, 1) "
                    "ON CONFLICT (day, subject) DO UPDATE SET count = count + 1",
                    (day, subject),
                )
        return True

    def usage(self, day: str) -> dict[str, int]:
        with self._connect() as db:
            rows = db.execute("SELECT subject, count FROM usage WHERE day = ?", (day,)).fetchall()
        return dict(rows)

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

    # ---------- answers ----------

    def list_answers(self) -> tuple[Answer, ...]:
        with self._connect() as db:
            return _select(db, Answer, "answers", "", ())

    # ---------- helpers ----------

    def _result(self, db: sqlite3.Connection, message_id: str) -> Result | None:
        row = db.execute(
            "SELECT processed_at, items, follow_up FROM messages WHERE message_id = ?", (message_id,)
        ).fetchone()
        if row is None:
            return None
        processed_at, items, asked = row
        record = MessageRecord.model_validate(
            {
                "message_id": message_id,
                "processed_at": processed_at,
                "items": json.loads(items) if items else None,
                **(json.loads(asked) if asked else {}),  # NULL for messages processed before version 3
            }
        )
        by_message = "WHERE message_id = ?"
        return Result(
            record=record,
            cases=_select(db, Case, "cases", by_message, (message_id,)),
            wins=_select(db, WinPost, "wins", by_message, (message_id,)),
            feedback=_select(db, Feedback, "feedback", by_message, (message_id,)),
            answers=_select(db, Answer, "answers", by_message, (message_id,)),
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
