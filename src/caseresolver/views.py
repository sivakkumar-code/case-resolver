"""Plain-text views of analyses, cases, win posts and feedback, for the command line."""

from caseresolver.domain import (
    Analysis,
    Case,
    Directory,
    ExpectedItem,
    Feedback,
    Item,
    LabelledMessage,
    WinPost,
)
from caseresolver.processing import Outcome

# ---------- an analysis (step 03's `analyse`) ----------


def render_analysis(analysis: Analysis, example: LabelledMessage | None = None) -> str:
    lines = [f"{len(analysis.items)} item(s)"]
    for number, item in enumerate(analysis.items, start=1):
        lines += ["", f"{number}. {_headline(item)}  (confidence: {item.confidence})", f"   {item.summary}"]
        lines += [f'   "{quote}"' for quote in item.quotes]
    if example is not None:
        lines += ["", "Expected: " + " + ".join(_expected(item) for item in example.expected)]
    return "\n".join(lines)


def _headline(item: Item) -> str:
    parts: list[str] = [item.kind]
    if item.team or item.priority:
        parts.append(f"→ {item.team or '(team unclear)'} · {item.priority}")
    if item.needs_details:
        parts.append("· needs details")
    if item.kind == "appreciation":
        to = " / ".join(x for x in (item.recipient_name, item.recipient_team) if x) or "the whole company"
        parts.append(f"→ {to}")
    if item.feeling:
        parts.append(f"· feels: {item.feeling}")
    return " ".join(parts)


def _expected(item: ExpectedItem) -> str:
    text: str = item.kind
    if item.team or item.priority:
        text += f" → {item.team or '(team unclear)'} · {item.priority}"
    if item.kind == "appreciation":
        text += f" → {item.recipient_person or item.recipient_team or 'nobody specific'}"
    return text + (" · needs details" if item.needs_details else "")


# ---------- what happened to a message ----------

_NO_ACTION = {
    "question": "no action: questions aren't answered automatically yet",
    "other": "no action: spam, a test, or not about the company",
}


def render_outcome(outcome: Outcome, directory: Directory) -> str:
    result = outcome.result
    message_id = outcome.message.id
    head = (
        f"{message_id}: processed"
        if outcome.created
        else f"{message_id} was processed before ({result.record.processed_at:%Y-%m-%d %H:%M} UTC): nothing new created"
    )
    blocks: list[str] = []
    cases = {c.item_number: c for c in result.cases}
    wins = {w.item_number: w for w in result.wins}
    feedback = {f.item_number: f for f in result.feedback}
    if result.record.items is None:  # processed before records existed: only its cases are known
        blocks = [render_case(case) for case in result.cases]
    else:
        for number, item in enumerate(result.record.items, start=1):
            if number in cases:
                blocks.append(f"{number}. " + render_case(cases[number]))
            elif number in wins:
                blocks.append(f"{number}. " + render_win(wins[number], directory))
            elif number in feedback:
                entry = feedback[number]
                blocks.append(f"{number}. {entry.ref}  feature_request → product feedback list\n   {entry.summary}")
            else:
                blocks.append(f"{number}. {item.kind}: {_NO_ACTION.get(item.kind, 'no action')}\n   {item.summary}")
    return "\n\n".join([head, *blocks])


def render_case(case: Case) -> str:
    head = f"{case.ref}  {case.kind} → {case.team or '(no team yet)'} · {case.priority} · {case.status}"
    return "\n".join([head, f"   {case.summary}", *(f"   why: {reason}" for reason in case.routing)])


def case_row(case: Case) -> str:
    return (
        f"{case.ref}  {case.status:<12}  {case.priority:<6}  {case.team or '-':<19}  {case.kind:<14}  "
        f"{case.message_id}  {shorten(case.summary, 60)}"
    )


# ---------- Celebrate All Wins ----------


def recipient_text(post: WinPost, directory: Directory) -> str:
    teams = {t.id: t.name for t in directory.teams}
    if post.recipient_person is not None:
        person = next(p for p in directory.people if p.id == post.recipient_person)
        return f"{person.name}, {teams[person.team]}"
    if post.recipient_team is not None:
        return f"the {teams[post.recipient_team]} team"
    if post.needs_recipient:
        return "(recipient to be chosen)"
    return "everyone at the company"


def giver_text(post: WinPost) -> str:
    name = post.giver_name or "A customer"
    return f"{name} ({post.giver_company})" if post.giver_company else name


def render_win(post: WinPost, directory: Directory) -> str:
    """A post as the approver sees it: status, recipient and how it was found."""
    lines = [
        f"{post.ref}  appreciation → {recipient_text(post, directory)} · {post.status}",
        f"   from {giver_text(post)}" + (f" · feels: {post.feeling}" if post.feeling else ""),
        f"   {post.summary}",
        *(f'   "{quote}"' for quote in post.quotes),
        f"   recipient: {post.recipient_note}",
    ]
    if post.decision is not None:
        decided = f"   {post.decision.verdict} by {post.decision.by}, {post.decision.at:%Y-%m-%d %H:%M} UTC"
        if post.decision.reason:
            decided += f": {post.decision.reason}"
        if post.decision.edited:
            decided += f" (edited: {', '.join(post.decision.edited)})"
        lines.append(decided)
    return "\n".join(lines)


def render_wins_page(posts: tuple[WinPost, ...], directory: Directory) -> str:
    """The Celebrate All Wins page: approved posts only, newest first."""
    approved = sorted((p for p in posts if p.status == "approved"), key=lambda p: p.number, reverse=True)
    blocks = [f"🎉 Celebrate All Wins · {len(approved)} post(s)"]
    for post in approved:
        quote = f'"{post.quotes[0]}"'
        feels = f" · feels {post.feeling}" if post.feeling else ""
        blocks.append(
            f"{post.ref} · for {recipient_text(post, directory)}\n"
            f"   {quote}\n"
            f"   {giver_text(post)}{feels}\n"
            f"   {post.summary}"
        )
    return "\n\n".join(blocks)


def feedback_row(entry: Feedback) -> str:
    company = f" ({entry.sender_company})" if entry.sender_company else ""
    return f"{entry.ref}  {entry.message_id}{company}  {shorten(entry.summary, 80)}"


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
