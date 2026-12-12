"""From a message to stored cases: analyse it, decide where each case item goes, store the cases once."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from langchain_core.language_models import BaseChatModel

from caseresolver.domain import CASE_KINDS, Analysis, Case, CaseDraft, Directory, Message
from caseresolver.routing import RoutingPolicy, decide
from caseresolver.store import CaseStore
from caseresolver.understand import analyse


@dataclass(frozen=True)
class Outcome:
    message: Message
    analysis: Analysis | None  # None when the message's cases already existed, so it wasn't analysed again
    cases: tuple[Case, ...]
    created: bool  # True if this call created the cases


def draft_cases(message: Message, analysis: Analysis, policy: RoutingPolicy) -> list[CaseDraft]:
    """One draft per case item (issue, refund request, cancellation, complaint). Other kinds are handled later."""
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


def process_message(
    message: Message,
    *,
    model: BaseChatModel,
    directory: Directory,
    policy: RoutingPolicy,
    store: CaseStore,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Outcome:
    """Analyse the message and open its cases. A message that already has cases is not analysed again.

    A message with no case items (only praise or a question, say) is analysed again if it is sent again; that is
    safe, because it creates nothing. Step 05 records every processed message.
    """
    existing = store.cases_for_message(message.id)
    if existing:
        return Outcome(message=message, analysis=None, cases=existing, created=False)
    analysis = analyse(model, message, directory)
    cases, created = store.open_cases(message.id, draft_cases(message, analysis, policy), now())
    return Outcome(message=message, analysis=analysis if created or not cases else None, cases=cases, created=created)
