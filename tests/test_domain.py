from typing import Any

import pytest
from pydantic import ValidationError

from caseresolver.domain import Directory, ExpectedItem, LabelledMessage, Message, Person, Team

BILLING = Team(id="billing", name="Billing", description="Invoices.")


def message(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401 - test data of any shape
    return {
        "id": "msg-1",
        "channel": "query",
        "sender": {"name": "Ana"},
        "body": "Hello",
        "received_at": "2026-12-01T09:00:00Z",
        **overrides,
    }


# ---------- directory ----------


def test_directory_links_people_to_teams() -> None:
    directory = Directory(teams=(BILLING,), people=(Person(id="ana", name="Ana", team="billing", role="Lead"),))
    assert directory.team_ids == {"billing"}
    assert directory.person_ids == {"ana"}


def test_person_in_unknown_team_is_rejected() -> None:
    with pytest.raises(ValidationError, match="person 'ana' is in an unknown team 'sales'"):
        Directory(teams=(BILLING,), people=(Person(id="ana", name="Ana", team="sales", role="Lead"),))


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate team ids: billing"):
        Directory(teams=(BILLING, BILLING))


def test_a_directory_needs_a_team() -> None:
    with pytest.raises(ValidationError):
        Directory(teams=())


@pytest.mark.parametrize("bad_id", ["Billing", "billing team", "billing_", "-billing", ""])
def test_ids_are_lowercase_words_with_hyphens(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        Team(id=bad_id, name="Billing", description="Invoices.")


# ---------- messages ----------


def test_message_is_frozen() -> None:
    msg = Message.model_validate(message())
    with pytest.raises(ValidationError):
        msg.body = "changed"  # type: ignore[misc]


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Message.model_validate(message(priority="urgent"))


def test_time_needs_a_time_zone() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        Message.model_validate(message(received_at="2026-12-01T09:00:00"))


@pytest.mark.parametrize("body", ["", "   "])
def test_body_cannot_be_empty(body: str) -> None:
    with pytest.raises(ValidationError):
        Message.model_validate(message(body=body))


def test_only_an_email_has_a_subject() -> None:
    Message.model_validate(message(channel="email", subject="Hi"))
    with pytest.raises(ValidationError, match="only an email has a subject, not a comment"):
        Message.model_validate(message(channel="comment", subject="Hi"))


def test_sender_may_be_anonymous_but_email_must_look_like_one() -> None:
    Message.model_validate(message(sender={}))
    with pytest.raises(ValidationError):
        Message.model_validate(message(sender={"email": "not-an-email"}))


# ---------- labels ----------


def test_case_kinds_need_a_team_and_priority() -> None:
    ExpectedItem(kind="refund_request", team="billing", priority="normal")
    with pytest.raises(ValidationError, match="needs a priority"):
        ExpectedItem(kind="issue", team="billing")
    with pytest.raises(ValidationError, match="needs a team"):
        ExpectedItem(kind="issue", priority="normal")


def test_a_vague_case_may_have_no_team() -> None:
    assert ExpectedItem(kind="issue", priority="normal", needs_details=True).team is None


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"kind": "question", "team": "billing"}, "only kinds that become a case have a team"),
        ({"kind": "feature_request", "priority": "low"}, "only kinds that become a case have a team"),
        ({"kind": "other", "needs_details": True}, "needs_details applies only"),
        ({"kind": "issue", "team": "billing", "priority": "low", "recipient_team": "billing"}, "only appreciation"),
        ({"kind": "appreciation", "recipient_person": "ana", "recipient_team": "billing"}, "not both"),
    ],
)
def test_fields_must_fit_the_kind(fields: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        ExpectedItem.model_validate(fields)


def test_other_stands_alone() -> None:
    with pytest.raises(ValidationError, match="contains nothing else"):
        LabelledMessage.model_validate({"message": message(), "expected": [{"kind": "other"}, {"kind": "question"}]})


def test_a_labelled_message_expects_at_least_one_item() -> None:
    with pytest.raises(ValidationError):
        LabelledMessage.model_validate({"message": message(), "expected": []})
