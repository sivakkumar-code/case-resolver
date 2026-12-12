from datetime import UTC, datetime
from pathlib import Path

from caseresolver.dataset import Company, load_directory, load_policy
from caseresolver.domain import Message
from caseresolver.help import HelpIndex
from caseresolver.processing import process_message
from caseresolver.store import Result, SQLiteStore
from fakes import StructuredFake, analysis, item

DIRECTORY = load_directory()
POLICY = load_policy(DIRECTORY)
COMPANY = Company(DIRECTORY, POLICY, HelpIndex(()))  # no help articles: no answer lookups in these tests
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)

MESSAGE = Message.model_validate(
    {
        "id": "msg-1",
        "channel": "email",
        "sender": {"name": "Claire", "company": "Atelier Nord"},
        "subject": "Close account",
        "body": "Thanks Sam for the help. Please close our account and refund the unused months. "
        "A dark mode would have been nice. How do I export my data?",
        "received_at": "2026-12-08T09:20:00Z",
    }
)
ANSWER = analysis(
    item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"),
    item("cancellation", quotes=["close our account"], team="billing", priority="normal"),
    item("refund_request", quotes=["refund the unused months"], team="billing", priority="normal"),
    item("feature_request", quotes=["A dark mode would have been nice"]),
    item("question", quotes=["How do I export my data?"]),
)


def run(store: SQLiteStore, model: StructuredFake) -> tuple[Result, bool]:
    outcome = process_message(MESSAGE, model=model, company=COMPANY, store=store, now=lambda: NOW)
    assert outcome.result is not None  # nothing in this message is vague, so it never waits
    return outcome.result, outcome.created


def test_every_kind_of_item_is_acted_on(tmp_path: Path) -> None:
    result, created = run(SQLiteStore(tmp_path / "cases.db"), StructuredFake([ANSWER]))
    assert created
    cancellation, refund, question = result.cases
    assert (cancellation.item_number, cancellation.team, cancellation.priority) == (2, "customer-success", "high")
    assert cancellation.routing == (
        "a cancellation always goes to customer-success (the model suggested billing)",
        "priority raised from normal to high: a cancellation is at least high",
    )
    assert (refund.item_number, refund.team) == (3, "billing")
    assert (refund.channel, refund.subject, refund.sender.company) == ("email", "Close account", "Atelier Nord")
    (win,) = result.wins
    assert (win.item_number, win.recipient_person, win.status) == (1, "sam-patel", "pending")
    (entry,) = result.feedback
    assert (entry.item_number, entry.sender_company) == (4, "Atelier Nord")
    assert result.record.items is not None
    assert [i.kind for i in result.record.items][-1] == "question"
    # no help articles in this company, so the question has no answer: it becomes a case for customer-success
    assert (question.kind, question.item_number, question.team, question.status) == (
        "question",
        5,
        "customer-success",
        "open",
    )
    assert question.routing == ("no help article answers it", "an unanswered question goes to customer-success")
    assert result.answers == ()


def test_a_message_is_analysed_once(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "cases.db")
    model = StructuredFake([ANSWER])  # one answer only: a second model call would fail the test
    first, _ = run(store, model)
    again, created = run(store, model)
    assert not created
    assert again == first
    assert len(model.received) == 1


def test_a_praise_only_message_is_not_analysed_twice(tmp_path: Path) -> None:
    """Step 04's gap: with nothing to store, a repeated message went to the model again. Now it is recorded."""
    store = SQLiteStore(tmp_path / "cases.db")
    model = StructuredFake([analysis(item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"))])
    run(store, model)
    _, created = run(store, model)
    assert not created
    assert len(model.received) == 1


def test_another_writer_got_there_first(tmp_path: Path) -> None:
    """The message wasn't processed when checked, but another process saved it before this one could."""
    store = SQLiteStore(tmp_path / "cases.db")
    other = SQLiteStore(tmp_path / "cases.db")

    class Racing(SQLiteStore):
        def result_for_message(self, message_id: str) -> Result | None:
            run(other, StructuredFake([ANSWER]))
            return None

    result, created = run(Racing(tmp_path / "cases.db"), StructuredFake([ANSWER]))
    assert not created
    assert len(store.list_cases()) == 3  # cancellation, refund, unanswered question
    assert result == store.result_for_message("msg-1")
