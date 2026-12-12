from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.exceptions import ModelRateLimitError

from caseresolver.dataset import load_directory, load_examples, load_policy
from caseresolver.domain import Analysis, ExpectedItem
from caseresolver.evals.gate import Thresholds, check_gate
from caseresolver.evals.runner import render_report, run_messages, write_report
from caseresolver.evals.scoring import Pair, Predicted, Run, Scores, Tally, align, predict, score
from fakes import StructuredFake, analysis, item

DIRECTORY = load_directory()
POLICY = load_policy(DIRECTORY)
EXAMPLES = {e.message.id: e for e in load_examples(DIRECTORY)}
NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def expected(kind: str, **fields: Any) -> ExpectedItem:  # noqa: ANN401
    return ExpectedItem.model_validate({"kind": kind, **fields})


# ---------- what the product decided ----------


def test_predict_applies_the_routing_rules_and_recipient_matching() -> None:
    answer = Analysis.model_validate(
        analysis(
            item("cancellation", quotes=["x"], team="billing", priority="normal"),
            item("appreciation", quotes=["x"], recipient_name="Alex", recipient_team="identity-access"),
            item("question", quotes=["x"]),
        )
    )
    cancellation, praise, question = predict(answer, DIRECTORY, POLICY)
    assert (cancellation.team, cancellation.priority) == ("customer-success", "high")  # rules, not the model
    assert praise.recipient_person == "alex-moreno"  # matched in code
    assert question == Predicted(kind="question")


# ---------- pairing items ----------


def test_align_pairs_by_kind_then_leftovers() -> None:
    issue, question = Predicted("issue", team="billing"), Predicted("question")
    pairs = align(
        [expected("question"), expected("refund_request", team="billing", priority="normal")], [issue, question]
    )
    assert pairs[0] == Pair(expected("question"), question)  # same kind, whatever the order
    assert pairs[1].predicted == issue  # the refund was read as an issue: one confusion
    assert not pairs[1].same_kind


def test_align_missed_and_extra() -> None:
    assert align([expected("question")], []) == [Pair(expected("question"), None)]
    assert align([], [Predicted("other")]) == [Pair(None, Predicted("other"))]


# ---------- scores ----------

LABELS = {
    "m1": [expected("issue", team="security", priority="high")],
    "m2": [expected("appreciation", recipient_person="priya-raman"), expected("question")],
    "m3": [expected("appreciation")],
}


def run(message_id: str, *predicted: Predicted, **fields: Any) -> Run:  # noqa: ANN401
    return Run(message_id, 1, pairs=tuple(align(LABELS[message_id], list(predicted))), **fields)


def test_a_perfect_run() -> None:
    scores = score(
        [
            run("m1", Predicted("issue", team="security", priority="high")),
            run("m2", Predicted("appreciation", recipient_person="priya-raman"), Predicted("question")),
            run("m3", Predicted("appreciation")),
        ],
        LABELS,
        "security",
    )
    assert scores.messages_exact.rate == 1.0
    assert (scores.team.rate, scores.priority.rate, scores.recipient.rate) == (1.0, 1.0, 1.0)
    assert (scores.security_missed, scores.extra_items) == (0, 0)
    assert not scores.mistakes


def test_mistakes_are_counted_and_described() -> None:
    scores = score(
        [
            run("m1", Predicted("issue", team="billing", priority="urgent")),
            run("m2", Predicted("appreciation", recipient_team="billing"), Predicted("feature_request")),
            run("m3", Predicted("appreciation", recipient_person="alex-chen")),
        ],
        LABELS,
        "security",
    )
    assert scores.messages_exact.rate == pytest.approx(2 / 3)  # m2 has a feature_request instead of a question
    assert (scores.team.rate, scores.priority.rate) == (0.0, 0.0)
    assert scores.recipient.rate == 0.0
    assert scores.security_missed == 1
    assert scores.confusion[("question", "feature_request")] == 1
    assert set(scores.mistakes) == {
        ("m1", "security issue not routed to security or review"),
        ("m1", "issue: team billing (expected security)"),
        ("m1", "issue: priority urgent (expected high)"),
        ("m2", "appreciation: recipient billing (expected priya-raman)"),
        ("m2", "expected question, got feature_request"),
        ("m3", "appreciation: recipient alex-chen (expected nobody specific)"),
    }


def test_a_security_issue_sent_to_review_is_not_missed() -> None:
    scores = score(
        [run("m1", Predicted("issue", team="platform", priority="high", needs_review=True))], LABELS, "security"
    )
    assert scores.security_missed == 0


def test_a_security_issue_read_as_something_else_is_missed() -> None:
    scores = score([run("m1", Predicted("question"))], LABELS, "security")
    assert scores.security_missed == 1
    assert scores.items_found.rate == 0.0


def test_extra_items_and_vague_flags() -> None:
    labels = {"m": [expected("issue", priority="normal", needs_details=True)]}
    predicted = [Predicted("issue", team="platform", priority="normal", needs_details=False), Predicted("complaint")]
    scores = score([Run("m", 1, pairs=tuple(align(labels["m"], predicted)))], labels, None)
    assert scores.extra_items == 1
    assert scores.needs_details.rate == 0.0
    assert scores.team.total == 0  # the label has no team (too vague), so team isn't scored
    assert ("m", "extra complaint") in scores.mistakes


def test_errors() -> None:
    scores = score([run("m1", error="provider"), run("m3", error="invalid", error_text="bad quotes")], LABELS, None)
    assert (scores.runs, scores.provider_errors, scores.counted) == (2, 1, 1)
    assert scores.valid_analyses.rate == 0.0
    assert scores.items_found.rate == 0.0  # an invalid analysis finds nothing
    assert ("m3", "no valid analysis") in scores.mistakes


def test_praise_for_a_team() -> None:
    labels = {"m": [expected("appreciation", recipient_team="platform")]}
    right = Run("m", 1, pairs=tuple(align(labels["m"], [Predicted("appreciation", recipient_team="platform")])))
    wrong = Run("m", 2, pairs=tuple(align(labels["m"], [Predicted("appreciation", recipient_person="mei-lin")])))
    assert score([right, wrong], labels, None).recipient.rate == 0.5


def test_tally() -> None:
    tally = Tally()
    assert tally.rate is None
    tally.add(True)
    tally.add(False)
    assert tally.rate == 0.5


# ---------- the gate ----------


def scores_with(**rates: float) -> Scores:
    scores = Scores(runs=10)
    for name in ("messages_exact", "items_found", "team", "priority", "recipient", "valid_analyses"):
        correct = round(rates.get(name, 1.0) * 10)
        setattr(scores, name, Tally(correct, 10))
    return scores


def test_gate_passes_at_the_bars() -> None:
    result = check_gate(scores_with(priority=0.7), Thresholds(priority=0.7))
    assert result.passed
    assert "✓ priority: 70% (at least 70%)" in result.lines


def test_gate_fails_below_a_bar() -> None:
    result = check_gate(scores_with(team=0.6))
    assert not result.passed
    assert "✗ team: 60% (at least 90%)" in result.lines


def test_one_missed_security_issue_fails_the_gate() -> None:
    scores = scores_with()
    scores.security_missed = 1
    assert not check_gate(scores).passed


def test_too_many_provider_errors_is_inconclusive() -> None:
    scores = scores_with()
    scores.provider_errors = 4
    result = check_gate(scores)
    assert not result.passed
    assert result.lines[0].endswith(": inconclusive")


def test_nothing_to_score() -> None:
    assert not check_gate(Scores()).passed
    scores = scores_with()
    scores.recipient = Tally()
    assert "- recipient: nothing to score" in check_gate(scores).lines


# ---------- running ----------


def test_run_messages_with_rounds_pauses_and_errors() -> None:
    examples = [EXAMPLES["msg-015"], EXAMPLES["msg-017"]]
    question = analysis(item("question", quotes=["How do I add a new person"]))
    invented = analysis(item("feature_request", quotes=["never said"]))
    dark_mode = analysis(item("feature_request", quotes=["Please add a dark mode"]))
    model = StructuredFake([question, invented, invented, ModelRateLimitError("slow down"), dark_mode])
    pauses: list[float] = []
    seen: list[Run] = []
    runs = run_messages(
        examples,
        model=model,
        directory=DIRECTORY,
        policy=POLICY,
        rounds=2,
        pause_seconds=4.5,
        on_run=seen.append,
        sleep=pauses.append,
    )
    assert [(r.message_id, r.round, r.error) for r in runs] == [
        ("msg-015", 1, None),
        ("msg-017", 1, "invalid"),
        ("msg-015", 2, "provider"),
        ("msg-017", 2, None),
    ]
    assert runs[2].error_text == "ModelRateLimitError"
    assert pauses == [4.5, 4.5, 4.5]  # between calls, not before the first
    assert seen == runs


def test_report(tmp_path: Path) -> None:
    runs = [run("m1", Predicted("issue", team="billing", priority="high")), run("m3", Predicted("appreciation"))]
    scores = score(runs, LABELS, "security")
    report = render_report(scores, check_gate(scores), model_name="google_genai:x", rounds=1, when=NOW)
    assert report.startswith("# Case Resolver eval report\n\n- model: `google_genai:x`\n- when: 2026-12-13 12:00 UTC\n")
    assert "## Gate: FAILED" in report
    assert (
        "| expected \\ got | appreciation | issue |\n|---|---|---|\n| appreciation | 1 | · |\n| issue | · | 1 |"
        in report
    )
    assert "| m1 | issue: team billing (expected security) | 1 |" in report
    path = write_report(tmp_path / "evals", report, runs, NOW)
    assert path.name == "eval-20261213-120000.md"
    assert path.read_text() == report
    assert '"message_id": "m1"' in (tmp_path / "evals" / "eval-20261213-120000.json").read_text()


def test_report_without_mistakes_or_gate() -> None:
    report = render_report(Scores(), None, model_name="m", rounds=1, when=NOW)
    assert "Nothing was scored." in report
    assert "## Mistakes\n\nNone." in report
    assert "## Gate" not in report
