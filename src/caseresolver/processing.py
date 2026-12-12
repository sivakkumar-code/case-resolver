"""From a message to stored results: analyse it once, then act on every item, and save it all together.

- problems (issue, refund request, cancellation, complaint) become cases, routed by rules in code; an issue gets a
  suggested fix if a help article covers it, and is linked to an open case about the same problem (see similar.py);
- questions are answered from the help articles; one no article answers becomes a case (see answers.py);
- praise becomes a draft win post; feature requests go to the feedback list.

When a problem in the message is too vague to act on, the sender is asked one or two questions first and nothing is
created yet. Their reply is read together with the message and processing continues. We ask once: if the reply is
still vague, the case goes to a person (needs review). If the sender never replies, someone can continue without it.

A message is never lost: if the model fails even after the retries (down, rate-limited, or giving unusable answers),
the message (and the sender's reply, if that was the step that failed) is held, and `retry_held` tries it again.
Lookups that only add information (help answers, the same-problem check) don't hold a message: they are noted.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.exceptions import ModelError
from langchain_core.language_models import BaseChatModel

from caseresolver.answers import try_answer
from caseresolver.clarify import ask_questions, vague_items
from caseresolver.dataset import Company
from caseresolver.domain import (
    CASE_KINDS,
    Analysis,
    AnswerDraft,
    CaseDraft,
    Clarification,
    FeedbackDraft,
    FollowUp,
    HeldMessage,
    Item,
    Message,
)
from caseresolver.errors import CaseResolverError
from caseresolver.help import HelpIndex
from caseresolver.logs import get_logger
from caseresolver.routing import RoutingPolicy, decide
from caseresolver.similar import link_same_problems
from caseresolver.store import Result, Store
from caseresolver.tracing import traced
from caseresolver.understand import InvalidAnalysisError, analyse
from caseresolver.wins import draft_wins

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class NotWaitingError(CaseResolverError):
    """A reply came for a message that isn't waiting for one."""


class NotHeldError(CaseResolverError):
    """A retry was asked for a message that isn't held."""


@dataclass(frozen=True)
class Outcome:
    message: Message
    result: Result | None  # None while the message waits for the sender's reply
    waiting: Clarification | None = None  # the questions the sender was asked
    created: bool = False  # False: nothing new was stored by this call (processed before, or already waiting)
    held: HeldMessage | None = None  # the model failed: the message is kept, to be retried


def draft_cases(
    message: Message,
    analysis: Analysis,
    policy: RoutingPolicy,
    unanswered: dict[int, str | None] | None = None,
) -> list[CaseDraft]:
    """One draft per case item, plus one per unanswered question (number → why it has no answer) if the policy names
    a team for them."""
    unanswered = unanswered or {}
    drafts = []
    for number, item in enumerate(analysis.items, start=1):
        if item.kind in CASE_KINDS:
            decision = decide(item, policy)
            team, priority, status, reasons = decision.team, decision.priority, decision.status, decision.reasons
        elif number in unanswered and policy.unanswered_question_team is not None:
            team, priority, status = policy.unanswered_question_team, "normal", "open"
            note = unanswered[number] or "no help article answers it"
            reasons = (note, f"an unanswered question goes to {team}")
        else:
            continue
        drafts.append(
            CaseDraft(
                message_id=message.id,
                item_number=number,
                kind=item.kind,
                team=team,
                priority=priority,
                status=status,
                summary=item.summary,
                quotes=item.quotes,
                feeling=item.feeling,
                channel=message.channel,
                sender=message.sender,
                subject=message.subject,
                routing=reasons,
            )
        )
    return drafts


def draft_feedback(message: Message, analysis: Analysis) -> list[FeedbackDraft]:
    """One entry per feature request, for the product feedback list."""
    return [
        FeedbackDraft(
            message_id=message.id,
            item_number=number,
            summary=item.summary,
            quotes=item.quotes,
            sender_company=message.sender.company,
        )
        for number, item in enumerate(analysis.items, start=1)
        if item.kind == "feature_request"
    ]


def answer_questions(
    model: BaseChatModel, message: Message, analysis: Analysis, help_index: HelpIndex
) -> tuple[list[AnswerDraft], dict[int, str | None]]:
    """Answers for the question items, and the numbers of those without one (with a note if the lookup failed)."""
    answered: list[AnswerDraft] = []
    unanswered: dict[int, str | None] = {}
    for number, item in enumerate(analysis.items, start=1):
        if item.kind != "question":
            continue
        query = _query(item)
        reply, note = try_answer(model, query, help_index.search(query))
        if reply is None:
            unanswered[number] = note
        else:
            answered.append(AnswerDraft(message_id=message.id, item_number=number, question=item.summary, reply=reply))
    return answered, unanswered


def suggest_fixes(model: BaseChatModel, drafts: Sequence[CaseDraft], help_index: HelpIndex) -> list[CaseDraft]:
    """Each issue case with a suggested fix, if a help article covers it. A failed lookup is noted, never fatal."""
    suggested = []
    for draft in drafts:
        if draft.kind != "issue":
            suggested.append(draft)
            continue
        query = " ".join((draft.summary, *draft.quotes))
        reply, note = try_answer(model, query, help_index.search(query))
        if reply is not None:
            draft = draft.model_copy(update={"suggested_fix": reply})
        elif note is not None:
            draft = draft.model_copy(update={"routing": (*draft.routing, note)})
        suggested.append(draft)
    return suggested


@traced("process message")
def process_message(
    message: Message, *, model: BaseChatModel, company: Company, store: Store, now: Clock = _utc_now
) -> Outcome:
    """Analyse the message and act on it, or ask the sender first if a problem in it is too vague.

    A message that was processed before, or is waiting for a reply, isn't sent to the model again.
    """
    known = _known(message, store)
    if known is not None:
        return known
    try:
        analysis = analyse(model, message, company.directory)
        questions = ask_questions(model, message, analysis) if vague_items(analysis) else None
    except (ModelError, InvalidAnalysisError) as error:
        return _hold(message, None, error, store, now)
    if questions is not None:
        clarification = Clarification(
            message=message, questions=questions, first_analysis=analysis.items, asked_at=now()
        )
        if store.ask(clarification):
            get_logger().info("message.waiting", extra={"message_id": message.id, "questions": len(questions)})
            return Outcome(message=message, result=None, waiting=clarification, created=True)
        return _known(message, store) or Outcome(message=message, result=None)  # another writer got there first
    return _save(message, analysis, model=model, company=company, store=store, now=now)


@traced("answer from the sender")
def answer(
    message_id: str, reply: str, *, model: BaseChatModel, company: Company, store: Store, now: Clock = _utc_now
) -> Outcome:
    """The sender answered our questions: read the message and the reply together, and act on them."""
    waiting = _waiting(message_id, store)
    follow_up = FollowUp(questions=waiting.questions, reply=reply)
    try:
        analysis = analyse(model, waiting.message, company.directory, follow_up)
    except (ModelError, InvalidAnalysisError) as error:
        return _hold(waiting.message, reply, error, store, now)  # the reply is kept with it
    return _save(waiting.message, analysis, model=model, company=company, store=store, now=now, follow_up=follow_up)


@traced("continue without a reply")
def continue_without_reply(
    message_id: str, *, model: BaseChatModel, company: Company, store: Store, now: Clock = _utc_now
) -> Outcome:
    """The sender didn't answer: act on the first analysis (vague problems go to a person).

    The message isn't analysed again; the model is only used for help answers and to look for the same problem.
    """
    waiting = _waiting(message_id, store)
    analysis = Analysis(items=waiting.first_analysis)
    return _save(
        waiting.message,
        analysis,
        model=model,
        company=company,
        store=store,
        now=now,
        skipped_questions=waiting.questions,
    )


def retry_held(
    message_id: str, *, model: BaseChatModel, company: Company, store: Store, now: Clock = _utc_now
) -> Outcome:
    """Try a held message again: its analysis, or the sender's reply if that was the step that failed."""
    held = store.held_for(message_id)
    if held is None:
        raise NotHeldError(f"{message_id} isn't held")
    if held.reply is not None:
        return answer(message_id, held.reply, model=model, company=company, store=store, now=now)
    return process_message(held.message, model=model, company=company, store=store, now=now)


def _hold(message: Message, reply: str | None, error: Exception, store: Store, now: Clock) -> Outcome:
    reason = type(error).__name__ if isinstance(error, ModelError) else str(error)
    held = store.hold(HeldMessage(message=message, reply=reply, reason=reason, held_at=now()))
    if held is None:  # another process finished it meanwhile
        return _known(message, store) or Outcome(message=message, result=None)
    get_logger().warning(
        "message.held",
        extra={"message_id": message.id, "error": type(error).__name__, "attempts": held.attempts},
    )
    return Outcome(message=message, result=None, held=held)


def _query(item: Item) -> str:
    return " ".join((item.summary, *item.quotes))


def _known(message: Message, store: Store) -> Outcome | None:
    existing = store.result_for_message(message.id)
    if existing is not None:
        return Outcome(message=message, result=existing)
    waiting = store.waiting_for(message.id)
    if waiting is not None:
        return Outcome(message=message, result=None, waiting=waiting)
    return None


def _waiting(message_id: str, store: Store) -> Clarification:
    waiting = store.waiting_for(message_id)
    if waiting is None:
        processed = store.result_for_message(message_id) is not None
        raise NotWaitingError(
            f"{message_id} was already processed" if processed else f"{message_id} isn't waiting for a reply"
        )
    return waiting


def _save(
    message: Message,
    analysis: Analysis,
    *,
    model: BaseChatModel,
    company: Company,
    store: Store,
    now: Clock,
    follow_up: FollowUp | None = None,
    skipped_questions: Collection[str] = (),
) -> Outcome:
    when = now()
    answers, unanswered = answer_questions(model, message, analysis, company.help)
    cases = draft_cases(message, analysis, company.policy, unanswered)
    cases = suggest_fixes(model, cases, company.help)
    cases = link_same_problems(model, cases, store, when)
    result, created = store.save_result(
        message.id,
        analysis.items,
        cases,
        draft_wins(message, analysis, company.directory),
        draft_feedback(message, analysis),
        when,
        follow_up=follow_up,
        skipped_questions=tuple(skipped_questions),
        answers=answers,
    )
    get_logger().info(
        "message.processed",
        extra={
            "message_id": message.id,
            "new": created,  # not "created": that name is taken by Python's LogRecord
            "items": len(analysis.items),
            "cases": len(result.cases),
            "wins": len(result.wins),
            "answers": len(result.answers),
            "feedback": len(result.feedback),
        },
    )
    return Outcome(message=message, result=result, created=created)
