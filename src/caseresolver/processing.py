"""From a message to stored results: analyse it once, then cases, win posts and feedback, all saved together.

A new issue is linked to an open case about the same problem, if there is one (see similar.py).

When a problem in the message is too vague to act on, the sender is asked one or two questions first and nothing is
created yet. Their reply is read together with the message and processing continues. We ask once: if the reply is
still vague, the case goes to a person (needs review). If the sender never replies, someone can continue without it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.language_models import BaseChatModel

from caseresolver.clarify import ask_questions, vague_items
from caseresolver.domain import (
    CASE_KINDS,
    Analysis,
    CaseDraft,
    Clarification,
    Directory,
    FeedbackDraft,
    FollowUp,
    Message,
)
from caseresolver.errors import CaseResolverError
from caseresolver.routing import RoutingPolicy, decide
from caseresolver.similar import link_same_problems
from caseresolver.store import Result, Store
from caseresolver.understand import analyse
from caseresolver.wins import draft_wins

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class NotWaitingError(CaseResolverError):
    """A reply came for a message that isn't waiting for one."""


@dataclass(frozen=True)
class Outcome:
    message: Message
    result: Result | None  # None while the message waits for the sender's reply
    waiting: Clarification | None = None  # the questions the sender was asked
    created: bool = False  # False: nothing new was stored by this call (processed before, or already waiting)


def draft_cases(message: Message, analysis: Analysis, policy: RoutingPolicy) -> list[CaseDraft]:
    """One draft per case item (issue, refund request, cancellation, complaint)."""
    drafts = []
    for number, item in enumerate(analysis.items, start=1):
        if item.kind not in CASE_KINDS:
            continue
        decision = decide(item, policy)
        drafts.append(
            CaseDraft(
                message_id=message.id,
                item_number=number,
                kind=item.kind,
                team=decision.team,
                priority=decision.priority,
                status=decision.status,
                summary=item.summary,
                quotes=item.quotes,
                feeling=item.feeling,
                channel=message.channel,
                sender=message.sender,
                subject=message.subject,
                routing=decision.reasons,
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


def process_message(
    message: Message,
    *,
    model: BaseChatModel,
    directory: Directory,
    policy: RoutingPolicy,
    store: Store,
    now: Clock = _utc_now,
) -> Outcome:
    """Analyse the message and act on it, or ask the sender first if a problem in it is too vague.

    A message that was processed before, or is waiting for a reply, isn't sent to the model again.
    """
    known = _known(message, store)
    if known is not None:
        return known
    analysis = analyse(model, message, directory)
    if vague_items(analysis):
        questions = ask_questions(model, message, analysis)
        clarification = Clarification(
            message=message, questions=questions, first_analysis=analysis.items, asked_at=now()
        )
        if store.ask(clarification):
            return Outcome(message=message, result=None, waiting=clarification, created=True)
        return _known(message, store) or Outcome(message=message, result=None)  # another writer got there first
    return _save(message, analysis, model=model, directory=directory, policy=policy, store=store, now=now)


def answer(
    message_id: str,
    reply: str,
    *,
    model: BaseChatModel,
    directory: Directory,
    policy: RoutingPolicy,
    store: Store,
    now: Clock = _utc_now,
) -> Outcome:
    """The sender answered our questions: read the message and the reply together, and act on them."""
    waiting = _waiting(message_id, store)
    follow_up = FollowUp(questions=waiting.questions, reply=reply)
    analysis = analyse(model, waiting.message, directory, follow_up)
    return _save(
        waiting.message,
        analysis,
        model=model,
        directory=directory,
        policy=policy,
        store=store,
        now=now,
        follow_up=follow_up,
    )


def continue_without_reply(
    message_id: str,
    *,
    model: BaseChatModel,
    directory: Directory,
    policy: RoutingPolicy,
    store: Store,
    now: Clock = _utc_now,
) -> Outcome:
    """The sender didn't answer: act on the first analysis (vague problems go to a person).

    The message isn't analysed again; the model is only used to look for open cases about the same problem.
    """
    waiting = _waiting(message_id, store)
    analysis = Analysis(items=waiting.first_analysis)
    return _save(
        waiting.message,
        analysis,
        model=model,
        directory=directory,
        policy=policy,
        store=store,
        now=now,
        skipped_questions=waiting.questions,
    )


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
    directory: Directory,
    policy: RoutingPolicy,
    store: Store,
    now: Clock,
    follow_up: FollowUp | None = None,
    skipped_questions: Sequence[str] = (),
) -> Outcome:
    when = now()
    cases = link_same_problems(model, draft_cases(message, analysis, policy), store, when)
    result, created = store.save_result(
        message.id,
        analysis.items,
        cases,
        draft_wins(message, analysis, directory),
        draft_feedback(message, analysis),
        when,
        follow_up=follow_up,
        skipped_questions=skipped_questions,
    )
    return Outcome(message=message, result=result, created=created)
