"""The quality bar (`caseresolver eval --gate`, and the eval workflow in CI).

Pass rates, not "every message right": the same message can get different answers from run to run, so each message
runs more than once and the gate asks for a share of right answers. Missing a security issue is never acceptable.

The bars come from two baseline evals in step 06 (gemini-3.5-flash-lite, 2 rounds of the 36 messages each; the README
has the numbers). Each bar is below the lower of the two results by about twice the change seen between them, so
normal variation passes and a real drop fails; a bar over a small group (16 recipient items) also allows one miss.
Runs hit by provider errors (rate limits, outages) say nothing about quality: they are left out, and if too few runs
are left the gate fails as inconclusive instead of passing on thin evidence.
"""

from dataclasses import dataclass

from caseresolver.evals.scoring import Scores, Tally


@dataclass(frozen=True)
class Thresholds:
    # baselines (run 1 / run 2) in the comments
    messages_exact: float = 0.75  # 90% / 86%
    items_found: float = 0.90  # 98% / 96%
    team: float = 0.90  # 95% / 95%
    priority: float = 0.80  # 89% / 93%
    recipient: float = 0.90  # 100% / 100% of 16 items: one miss (94%) still passes
    valid_analyses: float = 0.95  # 100% / 100%
    security_missed: int = 0  # 0 / 0; never acceptable
    min_counted_share: float = 0.75


DEFAULT_THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class GateResult:
    passed: bool
    lines: list[str]  # one per bar: ✓ or ✗, the measured value and the bar


def check_gate(scores: Scores, thresholds: Thresholds = DEFAULT_THRESHOLDS) -> GateResult:
    if scores.runs == 0:
        return GateResult(False, ["✗ nothing was evaluated"])
    lines: list[str] = []
    passed = True

    enough = scores.counted >= thresholds.min_counted_share * scores.runs
    passed &= enough
    lines.append(
        _line(
            enough,
            f"runs scored: {scores.counted}/{scores.runs} (provider errors left out; at least "
            f"{thresholds.min_counted_share:.0%} needed)" + ("" if enough else ": inconclusive"),
        )
    )
    bars: list[tuple[str, Tally, float]] = [
        ("messages with exactly the expected items", scores.messages_exact, thresholds.messages_exact),
        ("expected items found", scores.items_found, thresholds.items_found),
        ("team", scores.team, thresholds.team),
        ("priority", scores.priority, thresholds.priority),
        ("recipient", scores.recipient, thresholds.recipient),
        ("valid analyses", scores.valid_analyses, thresholds.valid_analyses),
    ]
    for name, tally, bar in bars:
        if tally.rate is None:
            lines.append(f"- {name}: nothing to score")
            continue
        ok = tally.rate >= bar
        passed &= ok
        lines.append(_line(ok, f"{name}: {tally.rate:.0%} (at least {bar:.0%})"))
    security_ok = scores.security_missed <= thresholds.security_missed
    passed &= security_ok
    lines.append(
        _line(security_ok, f"security issues missed: {scores.security_missed} (at most {thresholds.security_missed})")
    )
    return GateResult(passed, lines)


def _line(ok: bool, text: str) -> str:
    return f"{'✓' if ok else '✗'} {text}"
