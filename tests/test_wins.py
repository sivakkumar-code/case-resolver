from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from caseresolver.dataset import load_directory
from caseresolver.domain import Analysis, Message, WinDecision, WinPost
from caseresolver.wins import WinError, approve, draft_wins, mask_contact_details, reject, resolve_recipient
from fakes import analysis, item

DIRECTORY = load_directory()
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)


# ---------- who the praise is for ----------


@pytest.mark.parametrize(
    ("name", "team", "person", "recipient_team", "needs_choice", "note"),
    [
        ("Priya", None, "priya-raman", None, False, "'Priya' matched Priya Raman (Billing)"),
        ("priya raman", None, "priya-raman", None, False, "matched Priya Raman"),
        ("Sam", "customer-success", "sam-patel", None, False, "'Sam' matched Sam Patel (Customer Success)"),
        ("Priya", "platform", "priya-raman", None, False, "matched Priya Raman"),  # a wrong team doesn't hide her
        (
            "Alex",
            "identity-access",
            "alex-moreno",
            None,
            False,
            "matched Alex Moreno (Identity & Access), the one in the team the message names",
        ),
        ("Alex", None, None, None, True, "2 people are called 'Alex': Alex Moreno (Identity & Access), Alex Chen"),
        ("Raman", None, None, None, True, "nobody called 'Raman' is in the directory; choose a recipient"),
        (
            "Zoe",
            "platform",
            None,
            "platform",
            False,
            "nobody called 'Zoe' is in the directory; posted for the Platform",
        ),
        (None, "platform", None, "platform", False, "praise for the Platform team"),
        (None, None, None, None, False, "praise for the whole company"),
    ],
)
def test_resolve_recipient(
    name: str | None, team: str | None, person: str | None, recipient_team: str | None, needs_choice: bool, note: str
) -> None:
    recipient = resolve_recipient(name, team, DIRECTORY)
    assert (recipient.person, recipient.team, recipient.needs_choice) == (person, recipient_team, needs_choice)
    assert note in recipient.note


# ---------- drafts ----------

MESSAGE = Message.model_validate(
    {
        "id": "msg-1",
        "channel": "email",
        "sender": {"name": "Grace Kim", "company": "Bloom Florists", "email": "grace@bloom.example"},
        "subject": "Thanks",
        "body": "Hana fixed my login, call me on +44 20 7946 0958! But my invoice is wrong.",
        "received_at": "2026-12-07T10:00:00Z",
    }
)


def test_only_appreciation_becomes_a_post_with_its_own_words() -> None:
    answer = Analysis.model_validate(
        analysis(
            item("appreciation", quotes=["Hana fixed my login"], recipient_name="Hana", feeling="grateful"),
            item("issue", quotes=["my invoice is wrong"], team="billing", priority="normal"),
        )
    )
    (post,) = draft_wins(MESSAGE, answer, DIRECTORY)
    assert (post.item_number, post.recipient_person, post.needs_recipient) == (1, "hana-sato", False)
    assert (post.giver_name, post.giver_company) == ("Grace Kim", "Bloom Florists")
    assert post.quotes == ("Hana fixed my login",)
    assert "invoice" not in post.model_dump_json()
    assert "grace@bloom.example" not in post.model_dump_json()  # the sender's address is never copied


def test_contact_details_are_masked_on_posts() -> None:
    answer = Analysis.model_validate(
        analysis(
            item(
                "appreciation",
                summary="Grace (grace@bloom.example, +44 20 7946 0958) thanks Hana.",
                quotes=["call me on +44 20 7946 0958"],
                recipient_name="Hana",
                feeling="happy, write to grace@bloom.example",
            )
        )
    )
    (post,) = draft_wins(MESSAGE, answer, DIRECTORY)
    assert post.summary == "Grace ([email], [phone]) thanks Hana."
    assert post.quotes == ("call me on [phone]",)
    assert post.feeling == "happy, write to [email]"


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("mail a.b+c@mail.example.co.uk now", "mail [email] now"),
        ("ring 020 7946 0958", "ring [phone]"),
        ("ring (555) 123-4567", "ring [phone]"),
        ("invoice INV-20388 for 2026", "invoice INV-20388 for 2026"),  # short numbers are not phone numbers
        ("in 5 minutes, 40 of us", "in 5 minutes, 40 of us"),
    ],
)
def test_mask_contact_details(text: str, masked: str) -> None:
    assert mask_contact_details(text) == masked


# ---------- approving and rejecting ----------


def post(**fields: Any) -> WinPost:  # noqa: ANN401
    return WinPost.model_validate(
        {
            "number": 3,
            "created_at": NOW,
            "message_id": "msg-1",
            "item_number": 1,
            "giver_name": "Ben",
            "giver_company": None,
            "recipient_note": "2 people are called 'Alex'; choose one",
            "needs_recipient": True,
            "summary": "Ben thanks Alex.",
            "quotes": ["Thanks Alex"],
            **fields,
        }
    )


def test_approve_records_who_and_when() -> None:
    approved = approve(post(needs_recipient=False, recipient_team="platform"), DIRECTORY, by="maria", now=NOW)
    assert approved.status == "approved"
    assert approved.decision == WinDecision(verdict="approved", by="maria", at=NOW)


def test_a_post_without_a_recipient_needs_one_chosen() -> None:
    with pytest.raises(WinError, match="WIN-0003 needs a recipient first: 2 people are called 'Alex'"):
        approve(post(), DIRECTORY, by="maria", now=NOW)
    chosen = approve(post(), DIRECTORY, by="maria", now=NOW, person="alex-chen")
    assert (chosen.recipient_person, chosen.needs_recipient) == ("alex-chen", False)
    assert chosen.recipient_note == "chosen by maria (before: 2 people are called 'Alex'; choose one)"
    assert chosen.decision is not None
    assert chosen.decision.edited == ("recipient",)


def test_approver_can_post_it_for_a_team_and_edit_the_summary() -> None:
    edited = approve(post(), DIRECTORY, by="maria", now=NOW, team="platform", summary="  Ben thanks the team.  ")
    assert (edited.recipient_team, edited.recipient_person) == ("platform", None)
    assert edited.summary == "Ben thanks the team."
    assert edited.decision is not None
    assert edited.decision.edited == ("recipient", "summary")


def test_an_edited_summary_is_masked_too() -> None:
    edited = approve(post(needs_recipient=False), DIRECTORY, by="m", now=NOW, summary="Call 020 7946 0958")
    assert edited.summary == "Call [phone]"


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"person": "alex-chen", "team": "platform"}, "a person or a team, not both"),
        ({"person": "nobody"}, "unknown person 'nobody'"),
        ({"team": "sales"}, "unknown team 'sales'"),
        ({"person": "alex-chen", "summary": "   "}, "the summary can't be empty"),
    ],
)
def test_bad_edits(changes: dict[str, str], error: str) -> None:
    with pytest.raises(WinError, match=error):
        approve(post(), DIRECTORY, by="maria", now=NOW, **changes)


def test_reject_needs_a_reason() -> None:
    rejected = reject(post(), by="maria", reason=" Not a team win ", now=NOW)
    assert rejected.status == "rejected"
    assert rejected.decision == WinDecision(verdict="rejected", by="maria", at=NOW, reason="Not a team win")
    with pytest.raises(WinError, match="give a reason"):
        reject(post(), by="maria", reason="  ", now=NOW)


def test_a_decided_post_cant_be_decided_again() -> None:
    rejected = reject(post(), by="maria", reason="no", now=NOW)
    with pytest.raises(WinError, match="WIN-0003 was already rejected"):
        approve(rejected, DIRECTORY, by="tom", now=NOW, person="alex-chen")
    with pytest.raises(WinError, match="already rejected"):
        reject(rejected, by="tom", reason="again", now=NOW)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"status": "approved"}, "a pending post has no decision"),
        ({"decision": WinDecision(verdict="approved", by="m", at=NOW)}, "a pending post has no decision"),
        ({"status": "rejected", "decision": WinDecision(verdict="approved", by="m", at=NOW)}, "must match"),
        ({"status": "approved", "decision": WinDecision(verdict="approved", by="m", at=NOW)}, "before its recipient"),
    ],
)
def test_post_status_rules(fields: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        post(**fields)
