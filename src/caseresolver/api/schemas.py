"""Request and response bodies. Stored objects (cases, posts, answers, feedback) are returned as they are stored."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from caseresolver.domain import (
    Answer,
    Case,
    Channel,
    Clarification,
    Feedback,
    FollowUp,
    HeldMessage,
    Id,
    Item,
    Sender,
    WinPost,
)
from caseresolver.processing import Outcome
from caseresolver.store import Result

MAX_BODY = 10_000  # characters; a longer message is refused (422)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MessageIn(_In):
    id: Id | None = Field(
        default=None, description="Your id for the message; without one, it is made from the content."
    )
    channel: Channel
    sender: Sender = Sender()
    subject: str | None = Field(default=None, max_length=300)
    body: str = Field(min_length=1, max_length=MAX_BODY)
    received_at: AwareDatetime | None = Field(default=None, description="When it arrived; default: now.")


class ReplyIn(_In):
    text: str = Field(min_length=1, max_length=MAX_BODY, description="The sender's answer to our questions.")


class ApproveIn(_In):
    summary: str | None = Field(default=None, max_length=500, description="Replace the summary.")
    person: Id | None = Field(default=None, description="A person id from the directory, as the recipient.")
    team: Id | None = Field(default=None, description="A team id, as the recipient.")


class RejectIn(_In):
    reason: str = Field(min_length=1, max_length=500)


class HeldOut(BaseModel):
    reason: str
    attempts: int
    has_reply: bool


class MessageOut(BaseModel):
    """What happened to a message: processed (with everything it led to), waiting for the sender, or held."""

    message_id: str
    status: Literal["processed", "waiting", "held"]
    new: bool = Field(description="True if this request did the work; False if it was done before.")
    items: list[Item] | None = None
    cases: list[Case] = []
    wins: list[WinPost] = []
    answers: list[Answer] = []
    feedback: list[Feedback] = []
    follow_up: FollowUp | None = None
    questions: list[str] = Field(default=[], description="While waiting: the questions for the sender.")
    held: HeldOut | None = None

    @classmethod
    def of(cls, outcome: Outcome) -> "MessageOut":
        return cls.from_state(
            outcome.message.id,
            result=outcome.result,
            waiting=outcome.waiting,
            held=outcome.held,
            new=outcome.created,
        )

    @classmethod
    def from_state(
        cls,
        message_id: str,
        *,
        result: Result | None = None,
        waiting: Clarification | None = None,
        held: HeldMessage | None = None,
        new: bool = False,
    ) -> "MessageOut":
        if held is not None:
            return cls(
                message_id=message_id,
                status="held",
                new=False,
                held=HeldOut(reason=held.reason, attempts=held.attempts, has_reply=held.reply is not None),
            )
        if result is None:
            return cls(
                message_id=message_id,
                status="waiting",
                new=new,
                questions=list(waiting.questions) if waiting else [],
            )
        return cls(
            message_id=message_id,
            status="processed",
            new=new,
            items=list(result.record.items) if result.record.items is not None else None,
            cases=list(result.cases),
            wins=list(result.wins),
            answers=list(result.answers),
            feedback=list(result.feedback),
            follow_up=result.record.follow_up,
        )


class UsageOut(BaseModel):
    day: str
    messages_today: int
    daily_message_limit: int
    daily_limit_per_visitor: int
