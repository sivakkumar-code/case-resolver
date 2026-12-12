"""Plain-text views of analyses, cases, win posts and feedback, for the command line."""

from caseresolver.domain import (
    Analysis,
    Answer,
    Case,
    Clarification,
    Directory,
    ExpectedItem,
    Feedback,
    HeldMessage,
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
    "question": "not answered, and no case was opened",  # true for any record, including ones made before answers
    "other": "no action: spam, a test, or not about the company",
}


def render_outcome(outcome: Outcome, directory: Directory) -> str:
    message_id = outcome.message.id
    if outcome.held is not None:
        return render_held(outcome.held)
    if outcome.result is None:
        waiting = outcome.waiting
        if waiting is None:  # pragma: no cover - an outcome has a result, questions, or is held
            return f"{message_id}: nothing to show"
        head = (
            f"{message_id}: too vague to act on yet; waiting for the sender's reply"
            if outcome.created
            else f"{message_id} is waiting for the sender's reply (asked {waiting.asked_at:%Y-%m-%d %H:%M} UTC)"
        )
        return "\n\n".join([head, render_questions(waiting)])

    result = outcome.result
    head = (
        f"{message_id}: processed"
        if outcome.created
        else f"{message_id} was processed before ({result.record.processed_at:%Y-%m-%d %H:%M} UTC): nothing new created"
    )
    blocks: list[str] = []
    record = result.record
    if record.follow_up is not None:
        asked = "\n".join(f"   asked: {q}" for q in record.follow_up.questions)
        blocks.append(f"{asked}\n   reply: {record.follow_up.reply}")
    elif record.skipped_questions:
        blocks.append("   continued without a reply to: " + " / ".join(record.skipped_questions))
    cases = {c.item_number: c for c in result.cases}
    wins = {w.item_number: w for w in result.wins}
    feedback = {f.item_number: f for f in result.feedback}
    answers = {a.item_number: a for a in result.answers}
    if record.items is None:  # processed before records existed: only its cases are known
        blocks += [render_case(case) for case in result.cases]
    else:
        for number, item in enumerate(record.items, start=1):
            if number in cases:
                blocks.append(f"{number}. " + render_case(cases[number]))
            elif number in wins:
                blocks.append(f"{number}. " + render_win(wins[number], directory))
            elif number in answers:
                blocks.append(f"{number}. " + render_answer(answers[number]))
            elif number in feedback:
                entry = feedback[number]
                blocks.append(f"{number}. {entry.ref}  feature_request → product feedback list\n   {entry.summary}")
            else:
                blocks.append(f"{number}. {item.kind}: {_NO_ACTION.get(item.kind, 'no action')}\n   {item.summary}")
    return "\n\n".join([head, *blocks])


def render_questions(waiting: Clarification) -> str:
    message_id = waiting.message.id
    questions = "\n".join(f"   {n}. {q}" for n, q in enumerate(waiting.questions, start=1))
    return (
        f"Questions for the sender:\n{questions}\n\n"
        f'When they reply:      caseresolver reply {message_id} "their answer"\n'
        f"If they never reply:  caseresolver continue {message_id}"
    )


def render_held(held: HeldMessage) -> str:
    step = "the sender's reply" if held.reply is not None else "the message"
    tries = "1 time" if held.attempts == 1 else f"{held.attempts} times"
    return (
        f"{held.message.id}: held, not processed: the model failed on {step} ({held.reason}), {tries} so far.\n"
        f"It is kept, nothing is lost. Try again later:  caseresolver retry {held.message.id}"
    )


def held_row(held: HeldMessage) -> str:
    what = "reply" if held.reply is not None else "message"
    return (
        f"{held.message.id}  {what:<7}  held {held.held_at:%Y-%m-%d %H:%M} UTC  tries: {held.attempts}  "
        f"{shorten(held.reason, 60)}"
    )


def waiting_row(waiting: Clarification) -> str:
    first = waiting.questions[0]
    return f"{waiting.message.id}  asked {waiting.asked_at:%Y-%m-%d %H:%M} UTC  {shorten(first, 80)}"


def render_case(case: Case) -> str:
    head = f"{case.ref}  {case.kind} → {case.team or '(no team yet)'} · {case.priority} · {case.status}"
    lines = [head, f"   {case.summary}", *(f"   why: {reason}" for reason in case.routing)]
    if case.suggested_fix is not None:
        lines += [
            f"   suggested fix: {case.suggested_fix.answer}",
            f"   sources: {'; '.join(case.suggested_fix.sources)}",
        ]
    return "\n".join(lines)


def render_answer(entry: Answer) -> str:
    return "\n".join(
        [
            f"{entry.ref}  question → answered from the help articles",
            f"   {entry.question}",
            f"   answer: {entry.reply.answer}",
            f"   sources: {'; '.join(entry.reply.sources)}",
        ]
    )


def answer_row(entry: Answer) -> str:
    return f"{entry.ref}  {entry.message_id}  {shorten(entry.question, 60)}  [{'; '.join(entry.reply.sources)}]"


def case_row(case: Case) -> str:
    same = f"  (same problem as CASE-{case.same_problem_as:04d})" if case.same_problem_as else ""
    return (
        f"{case.ref}  {case.status:<12}  {case.priority:<6}  {case.team or '-':<19}  {case.kind:<14}  "
        f"{case.message_id}  {shorten(case.summary, 60)}{same}"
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
