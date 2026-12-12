"""Run the labelled messages through the real model, several rounds, and write a report."""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel

from caseresolver.domain import Directory, LabelledMessage
from caseresolver.evals.gate import GateResult
from caseresolver.evals.scoring import Run, Scores, Tally, align, predict
from caseresolver.routing import RoutingPolicy
from caseresolver.understand import InvalidAnalysisError, analyse


def run_messages(
    examples: Sequence[LabelledMessage],
    *,
    model: BaseChatModel,
    directory: Directory,
    policy: RoutingPolicy,
    rounds: int = 1,
    pause_seconds: float = 0.0,
    on_run: Callable[[Run], None] = lambda run: None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Run]:
    """Each message once per round. `pause_seconds` between calls keeps under a free tier's requests per minute."""
    runs = []
    first = True
    for round_number in range(1, rounds + 1):
        for example in examples:
            if not first:
                sleep(pause_seconds)
            first = False
            message_id = example.message.id
            try:
                analysis = analyse(model, example.message, directory)
            except InvalidAnalysisError as error:
                run = Run(message_id, round_number, error="invalid", error_text=str(error))
            except ModelError as error:  # rate limit, timeout, outage: not a quality problem
                run = Run(message_id, round_number, error="provider", error_text=type(error).__name__)
            else:
                pairs = tuple(align(example.expected, predict(analysis, directory, policy)))
                run = Run(message_id, round_number, pairs=pairs)
            on_run(run)
            runs.append(run)
    return runs


def _rate(tally: Tally) -> str:
    return "n/a" if tally.rate is None else f"{tally.rate:.0%} ({tally.correct}/{tally.total})"


def summary_lines(scores: Scores) -> list[str]:
    return [
        f"runs: {scores.runs} ({scores.provider_errors} with provider errors, not scored)",
        f"messages with exactly the expected items: {_rate(scores.messages_exact)}",
        f"expected items found: {_rate(scores.items_found)}; extra items: {scores.extra_items}",
        f"team (after routing rules): {_rate(scores.team)}",
        f"priority: {_rate(scores.priority)}",
        f"needs details flagged correctly: {_rate(scores.needs_details)}",
        f"recipient (after matching): {_rate(scores.recipient)}",
        f"valid analyses: {_rate(scores.valid_analyses)}",
        f"security issues missed: {scores.security_missed}",
    ]


def render_report(scores: Scores, gate: GateResult | None, *, model_name: str, rounds: int, when: datetime) -> str:
    lines = [
        "# Case Resolver eval report",
        "",
        f"- model: `{model_name}`",
        f"- when: {when:%Y-%m-%d %H:%M} UTC",
        f"- rounds per message: {rounds}",
        "",
        "## Scores",
        "",
        *(f"- {line}" for line in summary_lines(scores)),
    ]
    if gate is not None:
        lines += ["", f"## Gate: {'passed' if gate.passed else 'FAILED'}", "", *(f"- {line}" for line in gate.lines)]
    lines += ["", "## Kind confusion (rows: expected, columns: got)", "", *_confusion_table(scores)]
    lines += ["", "## Mistakes", ""]
    if scores.mistakes:
        lines += ["| message | what was wrong | runs |", "|---|---|---|"]
        for (message_id, text), count in sorted(scores.mistakes.items()):
            lines.append(f"| {message_id} | {text} | {count} |")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def _confusion_table(scores: Scores) -> list[str]:
    if not scores.confusion:
        return ["Nothing was scored."]
    kinds = sorted({k for pair in scores.confusion for k in pair}, key=lambda k: (k == "(none)", k))
    rows = ["| expected \\ got | " + " | ".join(kinds) + " |", "|---" * (len(kinds) + 1) + "|"]
    for expected in kinds:
        cells = [str(scores.confusion[(expected, got)] or "·") for got in kinds]
        rows.append(f"| {expected} | " + " | ".join(cells) + " |")
    return rows


def write_report(folder: Path, report: str, runs: Sequence[Run], when: datetime) -> Path:
    """The markdown report, plus every run as JSON (to compare two eval runs in detail)."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"eval-{when:%Y%m%d-%H%M%S}"
    (folder / f"{stem}.json").write_text(json.dumps([asdict(run) for run in runs], indent=1, default=str))
    path = folder / f"{stem}.md"
    path.write_text(report)
    return path
