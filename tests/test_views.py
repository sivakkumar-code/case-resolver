from datetime import UTC, datetime
from typing import Any

from caseresolver.dataset import load_directory
from caseresolver.domain import Case, Message, MessageRecord, WinPost
from caseresolver.processing import Outcome
from caseresolver.store import Result
from caseresolver.views import recipient_text, render_outcome, render_wins_page

DIRECTORY = load_directory()
NOW = datetime(2026, 12, 13, 10, 5, tzinfo=UTC)


def post(number: int = 1, **fields: Any) -> WinPost:  # noqa: ANN401
    return WinPost.model_validate(
        {
            "number": number,
            "created_at": NOW,
            "message_id": "msg-1",
            "item_number": 1,
            "giver_name": None,
            "giver_company": "Kestrel Foods",
            "recipient_note": "praise for the whole company",
            "feeling": "delighted",
            "summary": "A customer loves the product.",
            "quotes": ["Love it"],
            "status": "approved",
            "decision": {"verdict": "approved", "by": "maria", "at": NOW},
            **fields,
        }
    )


def test_recipient_text() -> None:
    assert recipient_text(post(), DIRECTORY) == "everyone at the company"
    assert recipient_text(post(recipient_team="platform"), DIRECTORY) == "the Platform team"
    assert recipient_text(post(recipient_person="mei-lin"), DIRECTORY) == "Mei Lin, Platform"
    pending = post(needs_recipient=True, status="pending", decision=None)
    assert recipient_text(pending, DIRECTORY) == "(recipient to be chosen)"


def test_wins_page_shows_approved_posts_newest_first() -> None:
    posts = (
        post(1),
        post(2, recipient_team="platform"),
        post(3, status="rejected", decision={"verdict": "rejected", "by": "maria", "at": NOW, "reason": "no"}),
    )
    page = render_wins_page(posts, DIRECTORY)
    assert page == (
        "🎉 Celebrate All Wins · 2 post(s)\n"
        "\n"
        "WIN-0002 · for the Platform team\n"
        '   "Love it"\n'
        "   A customer (Kestrel Foods) · feels delighted\n"
        "   A customer loves the product.\n"
        "\n"
        "WIN-0001 · for everyone at the company\n"
        '   "Love it"\n'
        "   A customer (Kestrel Foods) · feels delighted\n"
        "   A customer loves the product."
    )


def test_a_message_processed_before_records_existed_shows_its_cases() -> None:
    case = Case.model_validate(
        {
            "number": 1,
            "created_at": NOW,
            "message_id": "msg-1",
            "item_number": 1,
            "kind": "issue",
            "team": "billing",
            "priority": "normal",
            "status": "open",
            "summary": "Charged twice.",
            "quotes": ["charged twice"],
            "channel": "email",
            "sender": {},
            "routing": ["billing owns it (the model's choice)"],
        }
    )
    message = Message.model_validate(
        {"id": "msg-1", "channel": "email", "sender": {}, "body": "Charged twice", "received_at": NOW}
    )
    record = MessageRecord(message_id="msg-1", processed_at=NOW, items=None)
    outcome = Outcome(message=message, result=Result(record=record, cases=(case,)), created=False)
    assert render_outcome(outcome, DIRECTORY) == (
        "msg-1 was processed before (2026-12-13 10:05 UTC): nothing new created\n"
        "\n"
        "CASE-0001  issue → billing · normal · open\n"
        "   Charged twice.\n"
        "   why: billing owns it (the model's choice)"
    )
