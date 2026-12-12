"""Domain models: what comes in (messages), who works here (teams and people), and test labels (the right answers).

Every model is frozen (it can't be changed after it is created) and rejects unknown fields, so a misspelt field in a
data file is an error instead of a value that is silently ignored.
"""

from typing import Annotated, Literal, Self, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, model_validator

Channel = Literal["email", "comment", "query"]

ItemKind = Literal[
    "issue",  # something is broken or wrong
    "refund_request",  # the sender wants money back
    "cancellation",  # the sender wants to end their subscription
    "complaint",  # general dissatisfaction, with no specific fault
    "appreciation",  # praise for a person, a team or the company
    "question",  # how do I ...? does it ...?
    "feature_request",  # please add ...
    "other",  # spam, tests, unrelated text
]
ITEM_KINDS: tuple[ItemKind, ...] = get_args(ItemKind)
CASE_KINDS: frozenset[ItemKind] = frozenset({"issue", "refund_request", "cancellation", "complaint"})
"""Kinds that become a case for a team."""

Priority = Literal["low", "normal", "high", "urgent"]
Confidence = Literal["low", "medium", "high"]

Id = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)]
"""Lowercase words joined by hyphens, e.g. "identity-access", "msg-007"."""
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""Text that is not empty or only spaces."""
Email = Annotated[str, StringConstraints(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------- who works here ----------


class Team(_Model):
    id: Id
    name: Text
    description: Text = Field(description="What the team owns. Used to decide where a case goes.")


class Person(_Model):
    id: Id
    name: Text
    team: Id
    role: Text


class Directory(_Model):
    """The company's teams and people. Cases are assigned to teams; praise is matched to people and teams."""

    teams: tuple[Team, ...] = Field(min_length=1)
    people: tuple[Person, ...] = ()

    @model_validator(mode="after")
    def _ids_are_unique_and_known(self) -> Self:
        _require_unique("team", [team.id for team in self.teams])
        _require_unique("person", [person.id for person in self.people])
        for person in self.people:
            if person.team not in self.team_ids:
                raise ValueError(f"person {person.id!r} is in an unknown team {person.team!r}")
        return self

    @property
    def team_ids(self) -> frozenset[str]:
        return frozenset(team.id for team in self.teams)

    @property
    def person_ids(self) -> frozenset[str]:
        return frozenset(person.id for person in self.people)


# ---------- what comes in ----------


class Sender(_Model):
    """Who sent the message. Every field is optional: an anonymous comment has none of them."""

    name: Text | None = None
    company: Text | None = None
    email: Email | None = None


class Message(_Model):
    """One email, comment or query, exactly as it arrived."""

    id: Id
    channel: Channel
    sender: Sender
    subject: Text | None = None
    body: Text
    received_at: AwareDatetime  # with a time zone, so times from different sources compare correctly

    @model_validator(mode="after")
    def _only_emails_have_a_subject(self) -> Self:
        if self.subject is not None and self.channel != "email":
            raise ValueError(f"only an email has a subject, not a {self.channel}")
        return self


# ---------- what the model found in a message ----------


class Item(_Model):
    """One thing a message contains, as the model read it. The field descriptions are sent to the model."""

    kind: ItemKind
    summary: str = Field(
        min_length=10, max_length=300, description="One sentence in English saying what this item is about."
    )
    quotes: tuple[str, ...] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 short phrases copied exactly, character for character, from the message.",
    )
    team: str | None = Field(
        default=None,
        description="Only for issue, refund_request, cancellation, complaint: the id of the team that owns it.",
    )
    priority: Priority | None = Field(
        default=None, description="Only for issue, refund_request, cancellation, complaint."
    )
    needs_details: bool = Field(
        default=False,
        description="Only for issue, refund_request, cancellation, complaint: true if too vague to act on.",
    )
    recipient_name: str | None = Field(
        default=None, description="Only for appreciation: the name of the person praised, exactly as written."
    )
    recipient_team: str | None = Field(
        default=None,
        description="Only for appreciation: the id of the team praised, or of the praised person's team if the "
        "message names or describes it.",
    )
    feeling: str | None = Field(
        default=None, max_length=60, description="Only for appreciation and complaint: how the sender feels."
    )
    confidence: Confidence

    @model_validator(mode="after")
    def _fields_fit_the_kind(self) -> Self:
        if self.kind in CASE_KINDS:
            if self.priority is None:
                raise ValueError(f"an item of kind {self.kind!r} needs a priority")
            if self.team is None and not self.needs_details:
                raise ValueError(
                    f"an item of kind {self.kind!r} needs a team (or needs_details: true if it is too vague)"
                )
        elif self.team is not None or self.priority is not None or self.needs_details:
            raise ValueError(f"team, priority and needs_details are only for case kinds, not {self.kind}")
        if self.kind != "appreciation" and (self.recipient_name is not None or self.recipient_team is not None):
            raise ValueError(f"recipient_name and recipient_team are only for appreciation, not {self.kind}")
        if self.feeling is not None and self.kind not in {"appreciation", "complaint"}:
            raise ValueError(f"feeling is only for appreciation and complaint, not {self.kind}")
        return self


class Analysis(_Model):
    """Everything the model found in one message."""

    items: tuple[Item, ...] = Field(
        min_length=1, description="One item per distinct thing the sender says or wants, in message order."
    )

    @model_validator(mode="after")
    def _other_stands_alone(self) -> Self:
        if len(self.items) > 1 and any(item.kind == "other" for item in self.items):
            raise ValueError("an 'other' item is never combined with other items")
        return self


# ---------- answers from the help articles ----------


class HelpReply(_Model):
    """An answer written only from help article sections, with the sections it came from."""

    answer: Text = Field(max_length=1500)
    sources: tuple[str, ...] = Field(min_length=1)  # section refs, e.g. "two-factor > Lost your phone"


# ---------- cases ----------

CaseStatus = Literal["open", "needs_review"]


class CaseDraft(_Model):
    """A case before it is stored. The store gives it a number and a creation time."""

    message_id: Id
    item_number: int = Field(ge=1, description="Which item of the message this case is for, from 1.")
    kind: ItemKind
    team: Id | None  # None only while a person decides (needs_review)
    priority: Priority
    status: CaseStatus
    summary: Text
    quotes: tuple[str, ...] = Field(min_length=1)
    feeling: str | None = None
    channel: Channel
    sender: Sender
    subject: str | None = None
    routing: tuple[str, ...] = Field(min_length=1, description="Why the case went where it went, in order.")
    same_problem_as: int | None = Field(
        default=None, ge=1, description="The number of the first open case about the same problem, if any."
    )
    suggested_fix: HelpReply | None = None  # from the help articles, for the team (and the sender) to try

    @model_validator(mode="after")
    def _is_a_case(self) -> Self:
        if self.kind not in CASE_KINDS and self.kind != "question":  # a question no help article answers
            raise ValueError(f"a {self.kind!r} item does not become a case")
        if self.status == "open" and self.team is None:
            raise ValueError("an open case needs a team; without one it needs review")
        return self


class Case(CaseDraft):
    """A stored case."""

    number: int = Field(ge=1)
    created_at: AwareDatetime

    @property
    def ref(self) -> str:
        """How people refer to the case, e.g. CASE-0007."""
        return f"CASE-{self.number:04d}"


# ---------- Celebrate All Wins ----------

WinStatus = Literal["pending", "approved", "rejected"]


class WinDraft(_Model):
    """A post for the internal Celebrate All Wins page, made from one appreciation item."""

    message_id: Id
    item_number: int = Field(ge=1)
    giver_name: str | None  # the customer, as they signed; their email is never copied onto a post
    giver_company: str | None
    recipient_person: Id | None = None
    recipient_team: Id | None = None
    needs_recipient: bool = False  # the name matched nobody, or several people: a person must choose
    recipient_note: Text  # how the recipient was found, shown to the person approving
    feeling: str | None = None
    summary: Text
    quotes: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_recipient(self) -> Self:
        if self.recipient_person is not None and self.recipient_team is not None:
            raise ValueError("a post is for a person or a team, not both (a person's team is known)")
        if self.needs_recipient and (self.recipient_person is not None):
            raise ValueError("a post with a chosen person doesn't need a recipient")
        return self


class WinDecision(_Model):
    verdict: Literal["approved", "rejected"]
    by: Text
    at: AwareDatetime
    reason: str | None = None  # why it was rejected
    edited: tuple[str, ...] = ()  # fields the approver changed, e.g. ("summary",)


class WinPost(WinDraft):
    number: int = Field(ge=1)
    created_at: AwareDatetime
    status: WinStatus = "pending"
    decision: WinDecision | None = None

    @model_validator(mode="after")
    def _status_matches_decision(self) -> Self:
        if (self.status == "pending") != (self.decision is None):
            raise ValueError("a pending post has no decision, and a decided post has one")
        if self.decision is not None and self.decision.verdict != self.status:
            raise ValueError("the status must match the decision")
        if self.status == "approved" and self.needs_recipient:
            raise ValueError("a post can't be approved before its recipient is chosen")
        return self

    @property
    def ref(self) -> str:
        return f"WIN-{self.number:04d}"


# ---------- product feedback ----------


class FeedbackDraft(_Model):
    """A feature request, for Product Engineering's feedback list."""

    message_id: Id
    item_number: int = Field(ge=1)
    summary: Text
    quotes: tuple[str, ...] = Field(min_length=1)
    sender_company: str | None = None


class Feedback(FeedbackDraft):
    number: int = Field(ge=1)
    created_at: AwareDatetime

    @property
    def ref(self) -> str:
        return f"FB-{self.number:04d}"


# ---------- answered questions ----------


class AnswerDraft(_Model):
    """A question answered from the help articles."""

    message_id: Id
    item_number: int = Field(ge=1)
    question: Text
    reply: HelpReply


class Answer(AnswerDraft):
    number: int = Field(ge=1)
    created_at: AwareDatetime

    @property
    def ref(self) -> str:
        return f"ANS-{self.number:04d}"


# ---------- asking the sender ----------


class FollowUp(_Model):
    """The questions we asked the sender, and their reply."""

    questions: tuple[Text, ...] = Field(min_length=1, max_length=2)
    reply: Text


class Clarification(_Model):
    """A message waiting for the sender to answer our questions. Nothing is created for it until they do."""

    message: Message
    questions: tuple[Text, ...] = Field(min_length=1, max_length=2)
    first_analysis: tuple[Item, ...] = Field(min_length=1)  # used as it is if the sender never replies
    asked_at: AwareDatetime


# ---------- messages that couldn't be processed yet ----------


class HeldMessage(_Model):
    """A message kept because the model failed (down, rate-limited, or unusable answers): never lost, retried later."""

    message: Message
    reply: Text | None = None  # the sender's reply to our questions, if that was the step that failed
    reason: Text  # the error type, e.g. "GoogleRateLimitError"; never the message text
    held_at: AwareDatetime
    attempts: int = Field(default=1, ge=1)  # how many times processing was tried and failed


# ---------- what happened to a message ----------


class MessageRecord(_Model):
    """Every processed message gets one, in the same transaction as its cases, posts and feedback."""

    message_id: Id
    processed_at: AwareDatetime
    items: tuple[Item, ...] | None  # the model's analysis; None for messages processed before records existed
    follow_up: FollowUp | None = None  # the questions we asked and the sender's reply, if we asked
    skipped_questions: tuple[str, ...] = ()  # questions that were asked but never answered (continued without)


# ---------- test labels: the right answer for a test message ----------


class ExpectedItem(_Model):
    """One thing a message contains, and what should happen to it."""

    kind: ItemKind
    team: Id | None = None
    priority: Priority | None = None
    recipient_person: Id | None = None
    recipient_team: Id | None = None
    needs_details: bool = False  # too vague to act on: the sender should be asked (step 07)

    @model_validator(mode="after")
    def _fields_fit_the_kind(self) -> Self:
        if self.kind in CASE_KINDS:
            if self.priority is None:
                raise ValueError(f"kind {self.kind!r} becomes a case, so it needs a priority")
            if self.team is None and not self.needs_details:
                raise ValueError(f"kind {self.kind!r} becomes a case, so it needs a team (or needs_details: true)")
        else:
            if self.team is not None or self.priority is not None:
                raise ValueError(f"only kinds that become a case have a team and priority, not {self.kind}")
            if self.needs_details:
                raise ValueError("needs_details applies only to kinds that become a case")
        has_recipient = self.recipient_person is not None or self.recipient_team is not None
        if has_recipient and self.kind != "appreciation":
            raise ValueError(f"only appreciation has a recipient, not {self.kind}")
        if self.recipient_person is not None and self.recipient_team is not None:
            raise ValueError("give recipient_person or recipient_team, not both (a person's team is known)")
        return self


class LabelledMessage(_Model):
    """A test message with the items it should be split into. Used by tests now and by evals from step 06."""

    message: Message
    expected: tuple[ExpectedItem, ...] = Field(min_length=1)
    notes: Text | None = None  # why this example is here, e.g. what makes it tricky

    @model_validator(mode="after")
    def _other_stands_alone(self) -> Self:
        if len(self.expected) > 1 and any(item.kind == "other" for item in self.expected):
            raise ValueError("a message labelled 'other' contains nothing else")
        return self


def _require_unique(what: str, ids: list[str]) -> None:
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate {what} ids: {', '.join(duplicates)}")
