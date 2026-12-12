"""Asking the sender when a problem is too vague: questions, waiting, the reply, continuing without one."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from caseresolver.clarify import DEFAULT_QUESTION, ask_questions, vague_items
from caseresolver.dataset import load_directory, load_policy
from caseresolver.domain import Analysis, Clarification, FollowUp, Message
from caseresolver.processing import NotWaitingError, Outcome, answer, continue_without_reply, process_message
from caseresolver.store import SQLiteStore
from caseresolver.understand import check_analysis, render_message
from fakes import StructuredFake, analysis, item

DIRECTORY = load_directory()
POLICY = load_policy(DIRECTORY)
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)

MESSAGE = Message.model_validate(
    {
        "id": "msg-1",
        "channel": "comment",
        "sender": {"name": "Ben"},
        "body": "Thanks Sam! But it's not working again.",
        "received_at": "2026-12-08T16:00:00Z",
    }
)
VAGUE = analysis(
    item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"),
    item(
        "issue", summary="Something isn't working.", quotes=["not working again"], priority="normal", needs_details=True
    ),
)
QUESTIONS = {"questions": ["What isn't working?", "What error do you see?"]}
REPLY = "The PDF export fails with error 500 since Monday."
CLEAR = analysis(
    item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"),
    item(
        "issue",
        summary="PDF export fails with error 500.",
        quotes=["PDF export fails with error 500"],
        team="product-engineering",
        priority="high",
    ),
)

CLEAR_WITHOUT_REPLY = analysis(  # quotes only from the message itself
    item("appreciation", quotes=["Thanks Sam"], recipient_name="Sam"),
    item("issue", quotes=["not working again"], team="product-engineering", priority="normal"),
)


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "cases.db")


def process(store: SQLiteStore, model: StructuredFake) -> Outcome:
    return process_message(MESSAGE, model=model, directory=DIRECTORY, policy=POLICY, store=store, now=lambda: NOW)


# ---------- the questions ----------


def test_vague_items_are_the_case_items_that_need_details() -> None:
    assert vague_items(Analysis.model_validate(VAGUE)) == ["Something isn't working."]
    assert vague_items(Analysis.model_validate(CLEAR)) == []


def test_ask_questions_sends_the_message_and_what_is_vague() -> None:
    model = StructuredFake([QUESTIONS])
    assert ask_questions(model, MESSAGE, Analysis.model_validate(VAGUE)) == (
        "What isn't working?",
        "What error do you see?",
    )
    prompt = model.received[0]
    assert "Never ask for passwords" in prompt[0].text
    assert "<message>" in prompt[1].text
    assert "What we understood, but can't act on yet:\n- Something isn't working." in prompt[1].text


@pytest.mark.parametrize(
    "reply",
    [
        {"questions": []},  # breaks the schema
        {"questions": ["a", "b", "c"]},  # too many
        {"questions": ["   "]},  # empty after trimming
        {"questions": ["x" * 301]},  # too long to be a question
    ],
)
def test_an_unusable_answer_gets_the_default_question(reply: dict[str, object]) -> None:
    assert ask_questions(StructuredFake([reply]), MESSAGE, Analysis.model_validate(VAGUE)) == (DEFAULT_QUESTION,)


# ---------- the reply is part of the message ----------


def test_the_reply_is_shown_to_the_model_after_the_message() -> None:
    follow_up = FollowUp(questions=("What isn't working?",), reply=REPLY)
    assert render_message(MESSAGE, follow_up).endswith(
        "</message>\n\n<follow_up>\nWe asked:\n- What isn't working?\n\nThe sender replied:\n"
        "The PDF export fails with error 500 since Monday.\n</follow_up>"
    )


def test_quotes_may_come_from_the_reply_but_not_from_our_questions() -> None:
    follow_up = FollowUp(questions=("What error do you see?",), reply=REPLY)
    from_reply = Analysis.model_validate(analysis(item(quotes=["error 500"])))
    from_question = Analysis.model_validate(analysis(item(quotes=["What error do you see"])))
    assert check_analysis(from_reply, MESSAGE, DIRECTORY, follow_up) == []
    assert check_analysis(from_reply, MESSAGE, DIRECTORY) != []  # without the reply, it isn't in the message
    assert check_analysis(from_question, MESSAGE, DIRECTORY, follow_up) != []


# ---------- the flow ----------


def test_a_vague_message_waits_and_nothing_is_created(store: SQLiteStore) -> None:
    outcome = process(store, StructuredFake([VAGUE, QUESTIONS]))
    assert (outcome.result, outcome.created) == (None, True)
    waiting = store.waiting_for("msg-1")
    assert waiting is not None
    assert waiting.questions == ("What isn't working?", "What error do you see?")
    assert waiting.asked_at == NOW
    assert store.list_cases() == ()
    assert store.list_wins() == ()  # the praise waits too: a message is acted on as a whole
    assert [w.message.id for w in store.list_waiting()] == ["msg-1"]


def test_sending_a_waiting_message_again_asks_nothing_new(store: SQLiteStore) -> None:
    model = StructuredFake([VAGUE, QUESTIONS])  # a third model call would fail the test
    process(store, model)
    again = process(store, model)
    assert (again.result, again.created) == (None, False)
    assert again.waiting is not None


def test_the_reply_completes_the_message(store: SQLiteStore) -> None:
    process(store, StructuredFake([VAGUE, QUESTIONS]))
    model = StructuredFake([CLEAR])
    outcome = answer("msg-1", REPLY, model=model, directory=DIRECTORY, policy=POLICY, store=store, now=lambda: NOW)
    assert outcome.created
    assert outcome.result is not None
    (case,) = outcome.result.cases
    assert (case.team, case.priority, case.status) == ("product-engineering", "high", "open")
    assert [w.recipient_person for w in outcome.result.wins] == ["sam-patel"]
    assert outcome.result.record.follow_up == FollowUp(
        questions=("What isn't working?", "What error do you see?"), reply=REPLY
    )
    assert "The sender replied:\nThe PDF export fails" in model.received[0][1].text
    assert store.waiting_for("msg-1") is None
    assert store.list_waiting() == ()


def test_a_reply_that_is_still_vague_goes_to_review(store: SQLiteStore) -> None:
    """We ask once. A second vague answer doesn't start a loop of questions."""
    process(store, StructuredFake([VAGUE, QUESTIONS]))
    outcome = answer(
        "msg-1", "it just doesn't", model=StructuredFake([VAGUE]), directory=DIRECTORY, policy=POLICY, store=store
    )
    assert outcome.result is not None
    assert outcome.result.cases[0].status == "needs_review"


def test_continue_without_a_reply_uses_the_first_analysis(store: SQLiteStore) -> None:
    process(store, StructuredFake([VAGUE, QUESTIONS]))
    outcome = continue_without_reply(
        "msg-1", model=StructuredFake([]), directory=DIRECTORY, policy=POLICY, store=store, now=lambda: NOW
    )
    assert outcome.result is not None
    assert outcome.result.cases[0].status == "needs_review"
    assert len(outcome.result.wins) == 1
    assert outcome.result.record.skipped_questions == ("What isn't working?", "What error do you see?")
    assert outcome.result.record.follow_up is None


def test_replies_to_messages_that_are_not_waiting(store: SQLiteStore) -> None:
    with pytest.raises(NotWaitingError, match="msg-1 isn't waiting for a reply"):
        answer("msg-1", REPLY, model=StructuredFake([]), directory=DIRECTORY, policy=POLICY, store=store)
    process(store, StructuredFake([VAGUE, QUESTIONS]))
    continue_without_reply("msg-1", model=StructuredFake([]), directory=DIRECTORY, policy=POLICY, store=store)
    with pytest.raises(NotWaitingError, match="msg-1 was already processed"):
        continue_without_reply("msg-1", model=StructuredFake([]), directory=DIRECTORY, policy=POLICY, store=store)


def test_a_clear_message_is_not_asked_about(store: SQLiteStore) -> None:
    model = StructuredFake([CLEAR_WITHOUT_REPLY])  # one call only: no questions
    outcome = process(store, model)
    assert outcome.created
    assert store.list_waiting() == ()


def test_another_writer_asked_first(store: SQLiteStore, tmp_path: Path) -> None:
    other = SQLiteStore(tmp_path / "cases.db")

    class Racing(SQLiteStore):
        def ask(self, clarification: Clarification) -> bool:
            other.ask(clarification)
            return super().ask(clarification)

    outcome = process(Racing(tmp_path / "cases.db"), StructuredFake([VAGUE, QUESTIONS]))
    assert (outcome.created, outcome.waiting is not None) == (False, True)


def test_store_ask_refuses_a_processed_message(store: SQLiteStore) -> None:
    process(store, StructuredFake([CLEAR_WITHOUT_REPLY]))
    clarification = Clarification(
        message=MESSAGE, questions=("Q?",), first_analysis=Analysis.model_validate(VAGUE).items, asked_at=NOW
    )
    assert store.ask(clarification) is False
    assert store.waiting_for("msg-1") is None
