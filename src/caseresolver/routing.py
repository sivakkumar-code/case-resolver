"""Routing rules: code, not the model, decides a case's team, priority and whether a person must check it first.

The rules are data (`routing.json` next to the teams), so another company changes the file, not the code. Every
decision records its reasons, so a team can see why a case reached them.
"""

import re
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from caseresolver.domain import CASE_KINDS, CaseStatus, Confidence, Id, Item, ItemKind, Priority

PRIORITY_ORDER: tuple[Priority, ...] = ("low", "normal", "high", "urgent")


class SecurityCheck(BaseModel):
    """A safety net: a case that mentions one of these words but is not routed to the security team is reviewed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    team: Id
    words: tuple[str, ...] = Field(min_length=1, description="Word beginnings, e.g. 'phish' matches 'phishing'.")


class RoutingPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind_teams: dict[ItemKind, Id] = Field(default_factory=dict, description="Kinds that always go to one team.")
    minimum_priority: dict[ItemKind, Priority] = Field(default_factory=dict)
    security: SecurityCheck | None = None
    review_when_confidence: tuple[Confidence, ...] = ("low",)
    unanswered_question_team: Id | None = Field(
        default=None, description="A question no help article answers becomes a case for this team (none: no case)."
    )

    @model_validator(mode="after")
    def _only_case_kinds(self) -> Self:
        for kind in (*self.kind_teams, *self.minimum_priority):
            if kind not in CASE_KINDS:
                raise ValueError(f"{kind!r} never becomes a case, so it can't have a routing rule")
        return self

    @property
    def team_ids(self) -> frozenset[str]:
        """Every team the rules name (checked against the directory when the policy is loaded)."""
        teams = set(self.kind_teams.values())
        if self.unanswered_question_team is not None:
            teams.add(self.unanswered_question_team)
        if self.security is not None:
            teams.add(self.security.team)
        return frozenset(teams)


@dataclass(frozen=True)
class Decision:
    team: str | None
    priority: Priority
    status: CaseStatus
    reasons: tuple[str, ...]


def decide(item: Item, policy: RoutingPolicy) -> Decision:
    """Where a case item goes and why. Raises ValueError for an item that is not a case kind."""
    if item.kind not in CASE_KINDS or item.priority is None:
        raise ValueError(f"a {item.kind!r} item does not become a case")
    reasons: list[str] = []
    review = False

    team = item.team
    rule_team = policy.kind_teams.get(item.kind)
    if rule_team is not None:
        changed = f" (the model suggested {team})" if team not in (None, rule_team) else ""
        reasons.append(f"a {item.kind} always goes to {rule_team}{changed}")
        team = rule_team
    elif team is not None:
        reasons.append(f"{team} owns it (the model's choice)")
    else:
        reasons.append("no team could be chosen")
        review = True

    priority = item.priority
    floor = policy.minimum_priority.get(item.kind)
    if floor is not None and PRIORITY_ORDER.index(priority) < PRIORITY_ORDER.index(floor):
        reasons.append(f"priority raised from {priority} to {floor}: a {item.kind} is at least {floor}")
        priority = floor

    if item.needs_details:
        reasons.append("needs review: too vague to act on, the sender should be asked for details")
        review = True
    if item.confidence in policy.review_when_confidence:
        reasons.append(f"needs review: the model's confidence is {item.confidence}")
        review = True
    if policy.security is not None and team != policy.security.team:
        word = _first_match(policy.security.words, " ".join((item.summary, *item.quotes)))
        if word is not None:
            reasons.append(
                f"needs review: it mentions {word!r}, a possible security matter, but isn't routed to "
                f"{policy.security.team}"
            )
            review = True

    return Decision(team=team, priority=priority, status="needs_review" if review else "open", reasons=tuple(reasons))


def _first_match(word_starts: tuple[str, ...], text: str) -> str | None:
    for start in word_starts:
        match = re.search(rf"\b{re.escape(start)}\w*", text, flags=re.IGNORECASE)
        if match:
            return match.group(0)
    return None
