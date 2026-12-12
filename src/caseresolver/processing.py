"""From a message to stored results: analyse it once, then cases, win posts and feedback, all saved together."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.language_models import BaseChatModel

from caseresolver.domain import CASE_KINDS, Analysis, CaseDraft, Directory, FeedbackDraft, Message
from caseresolver.routing import RoutingPolicy, decide
from caseresolver.store import Result, Store
from caseresolver.understand import analyse
from caseresolver.wins import draft_wins


@dataclass(frozen=True)
class Outcome:
    message: Message
    result: Result
    created: bool  # False: the message was processed before, so nothing new was made and the model wasn't called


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
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Outcome:
    """Analyse the message and store what it leads to. A message processed before isn't sent to the model again."""
    existing = store.result_for_message(message.id)
    if existing is not None:
        return Outcome(message=message, result=existing, created=False)
    analysis = analyse(model, message, directory)
    result, created = store.save_result(
        message.id,
        analysis.items,
        draft_cases(message, analysis, policy),
        draft_wins(message, analysis, directory),
        draft_feedback(message, analysis),
        now(),
    )
    return Outcome(message=message, result=result, created=created)
