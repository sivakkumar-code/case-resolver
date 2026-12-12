from datetime import UTC, datetime
from pathlib import Path

from caseresolver.cases import process_message
from caseresolver.dataset import load_directory, load_policy
from caseresolver.domain import Case, Message
from caseresolver.store import SQLiteCaseStore
from fakes import StructuredFake, analysis, item

DIRECTORY = load_directory()
POLICY = load_policy(DIRECTORY)
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)

MESSAGE = Message.model_validate(
    {
        "id": "msg-1",
        "channel": "email",
        "sender": {"name": "Claire", "company": "Atelier Nord"},
        "subject": "Close account",
        "body": "Thanks Sam for the help. Please close our account and refund the unused months.",
        "received_at": "2026-12-08T09:20:00Z",
    }
)
ANSWER = analysis(
    item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"),
    item("cancellation", quotes=["close our account"], team="billing", priority="normal"),
    item("refund_request", quotes=["refund the unused months"], team="billing", priority="normal"),
)


def test_case_items_become_routed_cases(tmp_path: Path) -> None:
    store = SQLiteCaseStore(tmp_path / "cases.db")
    outcome = process_message(MESSAGE, model=StructuredFake([ANSWER]), directory=DIRECTORY, policy=POLICY, store=store)
    assert outcome.created
    assert outcome.analysis is not None
    assert len(outcome.analysis.items) == 3
    cancellation, refund = outcome.cases
    assert (cancellation.item_number, cancellation.team, cancellation.priority) == (2, "customer-success", "high")
    assert cancellation.routing == (
        "a cancellation always goes to customer-success (the model suggested billing)",
        "priority raised from normal to high: a cancellation is at least high",
    )
    assert (refund.item_number, refund.team) == (3, "billing")
    assert (refund.channel, refund.subject, refund.sender.company) == ("email", "Close account", "Atelier Nord")


def test_a_message_is_analysed_once(tmp_path: Path) -> None:
    store = SQLiteCaseStore(tmp_path / "cases.db")
    model = StructuredFake([ANSWER])  # one answer only: a second model call would fail the test
    first = process_message(MESSAGE, model=model, directory=DIRECTORY, policy=POLICY, store=store, now=lambda: NOW)
    again = process_message(MESSAGE, model=model, directory=DIRECTORY, policy=POLICY, store=store, now=lambda: NOW)
    assert not again.created
    assert again.analysis is None
    assert again.cases == first.cases
    assert len(model.received) == 1


def test_a_message_with_no_case_items(tmp_path: Path) -> None:
    store = SQLiteCaseStore(tmp_path / "cases.db")
    praise_only = analysis(item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"))
    outcome = process_message(
        MESSAGE, model=StructuredFake([praise_only]), directory=DIRECTORY, policy=POLICY, store=store
    )
    assert (outcome.cases, outcome.created) == ((), False)
    assert outcome.analysis is not None  # shown to the user even though nothing was stored


def test_another_writer_got_there_first(tmp_path: Path) -> None:
    """The message had no cases when checked, but another process stored them before this one could."""
    store = SQLiteCaseStore(tmp_path / "cases.db")
    other = SQLiteCaseStore(tmp_path / "cases.db")

    class Racing(SQLiteCaseStore):
        def cases_for_message(self, message_id: str) -> tuple[Case, ...]:
            process_message(MESSAGE, model=StructuredFake([ANSWER]), directory=DIRECTORY, policy=POLICY, store=other)
            return ()

    racing = Racing(tmp_path / "cases.db")
    outcome = process_message(MESSAGE, model=StructuredFake([ANSWER]), directory=DIRECTORY, policy=POLICY, store=racing)
    assert not outcome.created
    assert outcome.analysis is None  # this call's analysis isn't what the stored cases came from
    assert len(store.list_cases()) == 2
