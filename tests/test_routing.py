from typing import Any

import pytest
from pydantic import ValidationError

from caseresolver.domain import Item
from caseresolver.routing import Decision, RoutingPolicy, decide

POLICY = RoutingPolicy.model_validate(
    {
        "kind_teams": {"refund_request": "billing", "cancellation": "customer-success"},
        "minimum_priority": {"cancellation": "high"},
        "security": {"team": "security", "words": ["phish", "hack"]},
    }
)


def case_item(kind: str = "issue", **fields: Any) -> Item:  # noqa: ANN401 - any field value
    return Item.model_validate(
        {
            "kind": kind,
            "summary": "The export is broken.",
            "quotes": ["export is broken"],
            "team": "product-engineering",
            "priority": "normal",
            "confidence": "high",
            **fields,
        }
    )


def test_the_models_team_is_kept_when_no_rule_applies() -> None:
    assert decide(case_item(), POLICY) == Decision(
        team="product-engineering",
        priority="normal",
        status="open",
        reasons=("product-engineering owns it (the model's choice)",),
    )


def test_a_rule_overrides_the_models_team_and_says_so() -> None:
    decision = decide(case_item("cancellation", team="billing", priority="high"), POLICY)
    assert decision.team == "customer-success"
    assert decision.reasons == ("a cancellation always goes to customer-success (the model suggested billing)",)


def test_a_rule_that_agrees_with_the_model() -> None:
    decision = decide(case_item("refund_request", team="billing"), POLICY)
    assert decision.reasons == ("a refund_request always goes to billing",)


def test_a_rule_fills_in_a_missing_team() -> None:
    decision = decide(case_item("refund_request", team=None, needs_details=True), POLICY)
    assert decision.team == "billing"
    assert decision.reasons[0] == "a refund_request always goes to billing"


def test_minimum_priority_raises_but_never_lowers() -> None:
    raised = decide(case_item("cancellation", team="customer-success", priority="normal"), POLICY)
    assert raised.priority == "high"
    assert "priority raised from normal to high: a cancellation is at least high" in raised.reasons
    assert decide(case_item("cancellation", team="customer-success", priority="urgent"), POLICY).priority == "urgent"


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"team": None, "needs_details": True}, "needs review: too vague to act on"),
        ({"needs_details": True}, "needs review: too vague to act on"),
        ({"confidence": "low"}, "needs review: the model's confidence is low"),
        ({"summary": "A phishing email arrived."}, "needs review: it mentions 'phishing', a possible security matter"),
        ({"quotes": ["we were HACKED"]}, "needs review: it mentions 'HACKED'"),
    ],
)
def test_reasons_to_review(fields: dict[str, Any], reason: str) -> None:
    decision = decide(case_item(**fields), POLICY)
    assert decision.status == "needs_review"
    assert any(r.startswith(reason) for r in decision.reasons), decision.reasons


def test_no_team_at_all_needs_review() -> None:
    decision = decide(case_item(team=None, needs_details=True), POLICY)
    assert decision.team is None
    assert decision.reasons[0] == "no team could be chosen"


def test_security_words_are_fine_when_security_has_it() -> None:
    assert decide(case_item(team="security", summary="A phishing email arrived."), POLICY).status == "open"


def test_security_words_match_word_beginnings_only() -> None:
    assert decide(case_item(summary="The shack icon is wrong."), POLICY).status == "open"  # not "hack"


def test_medium_confidence_is_not_reviewed_by_default() -> None:
    assert decide(case_item(confidence="medium"), POLICY).status == "open"


def test_review_confidence_is_configurable() -> None:
    strict = POLICY.model_copy(update={"review_when_confidence": ("low", "medium")})
    assert decide(case_item(confidence="medium"), strict).status == "needs_review"


def test_policy_with_no_rules() -> None:
    assert decide(case_item(), RoutingPolicy()).status == "open"


def test_only_case_kinds_have_rules() -> None:
    with pytest.raises(ValidationError, match="'question' never becomes a case"):
        RoutingPolicy.model_validate({"kind_teams": {"question": "billing"}})


def test_policy_lists_the_teams_it_names() -> None:
    assert POLICY.team_ids == {"billing", "customer-success", "security"}


def test_items_that_are_not_cases_are_refused() -> None:
    praise = Item.model_validate(
        {"kind": "appreciation", "summary": "Thanks to Sam.", "quotes": ["x"], "confidence": "high"}
    )
    with pytest.raises(ValueError, match="'appreciation' item does not become a case"):
        decide(praise, POLICY)
