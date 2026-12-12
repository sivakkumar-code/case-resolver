"""Scoring: compare what the product decided for each message with the labels.

What is scored is the product's decision, not the model's raw answer: the team after the routing rules, the recipient
after matching the name to the directory. So a rule or matching change shows up in the scores too.

Items are paired by kind within a message. An expected item with no predicted item of its kind is "missed"; a
predicted item with no expected item of its kind is "extra". For the confusion matrix, a message's missed and extra
items are paired in order (so "expected issue, got question" shows as one confusion, not two separate mistakes).
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from caseresolver.domain import CASE_KINDS, Analysis, Directory, ExpectedItem, ItemKind, Priority
from caseresolver.routing import RoutingPolicy, decide
from caseresolver.wins import resolve_recipient


@dataclass(frozen=True)
class Predicted:
    """One item as the product handles it."""

    kind: ItemKind
    team: str | None = None
    priority: Priority | None = None
    needs_details: bool = False
    needs_review: bool = False
    recipient_person: str | None = None
    recipient_team: str | None = None


def predict(analysis: Analysis, directory: Directory, policy: RoutingPolicy) -> list[Predicted]:
    predicted = []
    for item in analysis.items:
        if item.kind in CASE_KINDS:
            decision = decide(item, policy)
            predicted.append(
                Predicted(
                    kind=item.kind,
                    team=decision.team,
                    priority=decision.priority,
                    needs_details=item.needs_details,
                    needs_review=decision.status == "needs_review",
                )
            )
        elif item.kind == "appreciation":
            recipient = resolve_recipient(item.recipient_name, item.recipient_team, directory)
            predicted.append(
                Predicted(kind=item.kind, recipient_person=recipient.person, recipient_team=recipient.team)
            )
        else:
            predicted.append(Predicted(kind=item.kind))
    return predicted


@dataclass(frozen=True)
class Pair:
    expected: ExpectedItem | None  # None: an extra item
    predicted: Predicted | None  # None: a missed item

    @property
    def same_kind(self) -> bool:
        return self.expected is not None and self.predicted is not None and self.expected.kind == self.predicted.kind


def align(expected: Sequence[ExpectedItem], predicted: Sequence[Predicted]) -> list[Pair]:
    """Pair items of the same kind first (in order), then the leftovers in order, then whatever is left alone."""
    left = list(predicted)
    pairs: list[Pair] = []
    unmatched: list[ExpectedItem] = []
    for item in expected:
        match = next((p for p in left if p.kind == item.kind), None)
        if match is None:
            unmatched.append(item)
        else:
            left.remove(match)
            pairs.append(Pair(item, match))
    for index in range(max(len(unmatched), len(left))):
        pairs.append(
            Pair(unmatched[index] if index < len(unmatched) else None, left[index] if index < len(left) else None)
        )
    return pairs


ErrorKind = Literal["provider", "invalid"]


@dataclass(frozen=True)
class Run:
    """One message, one time. Provider errors (rate limits, outages) say nothing about quality: they aren't scored."""

    message_id: str
    round: int
    pairs: tuple[Pair, ...] = ()
    error: ErrorKind | None = None
    error_text: str | None = None


@dataclass
class Tally:
    correct: int = 0
    total: int = 0

    def add(self, ok: bool) -> None:
        self.correct += ok
        self.total += 1

    @property
    def rate(self) -> float | None:
        return self.correct / self.total if self.total else None


@dataclass
class Scores:
    runs: int = 0
    provider_errors: int = 0
    messages_exact: Tally = field(default_factory=Tally)  # every item found, nothing extra
    items_found: Tally = field(default_factory=Tally)  # expected items with a predicted item of the same kind
    extra_items: int = 0
    team: Tally = field(default_factory=Tally)  # case items whose expected team is known
    priority: Tally = field(default_factory=Tally)
    needs_details: Tally = field(default_factory=Tally)  # case items: flagged vague exactly when the label says so
    recipient: Tally = field(default_factory=Tally)  # appreciation items
    valid_analyses: Tally = field(default_factory=Tally)  # runs that got a valid analysis within the allowed tries
    security_missed: int = 0  # security issues neither routed to security nor sent to review
    confusion: Counter[tuple[str, str]] = field(default_factory=Counter)  # (expected kind, predicted kind)
    mistakes: Counter[tuple[str, str]] = field(default_factory=Counter)  # (message id, what was wrong)

    @property
    def counted(self) -> int:
        return self.runs - self.provider_errors


def score(runs: Iterable[Run], labels: Mapping[str, Sequence[ExpectedItem]], security_team: str | None) -> Scores:
    scores = Scores()
    for run in runs:
        scores.runs += 1
        if run.error == "provider":
            scores.provider_errors += 1
            continue
        expected = labels[run.message_id]
        scores.valid_analyses.add(run.error is None)
        if run.error == "invalid":  # counted as finding nothing
            pairs = [Pair(item, None) for item in expected]
            scores.mistakes[(run.message_id, "no valid analysis")] += 1
        else:
            pairs = list(run.pairs)
        scores.messages_exact.add(all(p.same_kind for p in pairs))
        for pair in pairs:
            _score_pair(scores, run.message_id, pair, security_team)
    return scores


def _score_pair(scores: Scores, message_id: str, pair: Pair, security_team: str | None) -> None:
    expected, predicted = pair.expected, pair.predicted
    scores.confusion[(expected.kind if expected else "(none)", predicted.kind if predicted else "(none)")] += 1
    if expected is None:
        scores.extra_items += 1
        scores.mistakes[(message_id, f"extra {predicted.kind if predicted else '?'}")] += 1
        return
    scores.items_found.add(pair.same_kind)
    secured = pair.same_kind and predicted is not None and (predicted.team == security_team or predicted.needs_review)
    if security_team is not None and expected.team == security_team and not secured:
        scores.security_missed += 1
        scores.mistakes[(message_id, f"security issue not routed to {security_team} or review")] += 1
    if not pair.same_kind or predicted is None:
        got = predicted.kind if predicted else "nothing"
        scores.mistakes[(message_id, f"expected {expected.kind}, got {got}")] += 1
        return

    wrong: list[str] = []
    if expected.kind in CASE_KINDS:
        if expected.team is not None:
            scores.team.add(predicted.team == expected.team)
            if predicted.team != expected.team:
                wrong.append(f"team {predicted.team} (expected {expected.team})")
        scores.priority.add(predicted.priority == expected.priority)
        if predicted.priority != expected.priority:
            wrong.append(f"priority {predicted.priority} (expected {expected.priority})")
        scores.needs_details.add(predicted.needs_details == expected.needs_details)
        if predicted.needs_details != expected.needs_details:
            wrong.append(f"needs_details {predicted.needs_details} (expected {expected.needs_details})")
    if expected.kind == "appreciation":
        got_recipient = (predicted.recipient_person, predicted.recipient_team)
        if expected.recipient_person is not None:
            ok = got_recipient == (expected.recipient_person, None)
        elif expected.recipient_team is not None:
            ok = got_recipient == (None, expected.recipient_team)
        else:  # nobody specific: the whole company, or left for the approver to choose; never a guessed person
            ok = got_recipient == (None, None)
        scores.recipient.add(ok)
        if not ok:
            want = expected.recipient_person or expected.recipient_team or "nobody specific"
            wrong.append(
                f"recipient {predicted.recipient_person or predicted.recipient_team or 'nobody'} (expected {want})"
            )
    for text in wrong:
        scores.mistakes[(message_id, f"{expected.kind}: {text}")] += 1
