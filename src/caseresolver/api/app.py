"""The HTTP API. `caseresolver serve` runs it; interactive docs at /docs.

Every /v1 route needs a named API key (X-API-Key). The web app calls the API from its own server, so the key never
reaches a browser, and it can pass a visitor id (X-Visitor-Id) for the per-visitor daily cap.

Model keys: the server's own key is used by default, within daily caps (overall and per visitor). A caller can send
its own key instead (X-Model-Key, optionally X-Model: "provider:model"): it is used for that request only, never
stored or logged, and isn't capped. Only the per-minute rate limit applies to every request.
"""

import hashlib
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request, Response
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from caseresolver import __version__
from caseresolver.api.auth import API_KEY_HEADER, caller_name, parse_api_keys
from caseresolver.api.errors import ApiError, install_error_handlers, unexpected_error
from caseresolver.api.limits import RateLimiter
from caseresolver.api.schemas import ApproveIn, MessageIn, MessageOut, RejectIn, ReplyIn, UsageOut
from caseresolver.config import Settings
from caseresolver.dataset import Company, load_company
from caseresolver.domain import (
    Answer,
    Case,
    CaseStatus,
    Clarification,
    Feedback,
    HeldMessage,
    Message,
    WinPost,
    WinStatus,
)
from caseresolver.llm import build_chat_model
from caseresolver.logs import get_logger
from caseresolver.processing import answer, continue_without_reply, process_message, retry_held
from caseresolver.store import SQLiteStore, Store
from caseresolver.wins import approve, reject

ModelFactory = Callable[[Settings], BaseChatModel]
KEY_FIELDS = {"google_genai": "google_api_key", "openai": "openai_api_key", "anthropic": "anthropic_api_key"}
VISITOR_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def create_app(
    settings: Settings,
    *,
    company: Company | None = None,
    store: Store | None = None,
    build_model: ModelFactory = build_chat_model,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> FastAPI:
    """The app. Fails at start (ConfigurationError) without valid API keys, so a misconfigured server never runs."""
    keys = parse_api_keys(settings.api_keys)
    company = company or load_company()
    store = store or SQLiteStore(settings.store_db)
    limiter = RateLimiter(settings.api_requests_per_minute)
    app = FastAPI(title="Case Resolver", version=__version__, description=__doc__)
    install_error_handlers(app)

    @app.middleware("http")
    async def request_id_and_log(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as error:
            response = unexpected_error(request, error)
        response.headers["X-Request-ID"] = request.state.request_id
        get_logger().info(
            "http.request",
            extra={
                "request_id": request.state.request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - started) * 1000),
                "caller": getattr(request.state, "caller", None),
            },
        )
        return response

    def caller(request: Request, x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None) -> str:
        name = caller_name(x_api_key, keys)
        if name is None:
            raise ApiError(401, "unauthorized", f"Send a valid API key in the {API_KEY_HEADER} header.")
        request.state.caller = name
        wait = limiter.allow(name)
        if wait is not None:
            raise ApiError(429, "rate_limited", "Too many requests; slow down.", {"Retry-After": str(wait)})
        return name

    Caller = Annotated[str, Depends(caller)]  # noqa: N806 - a type alias for a FastAPI dependency

    def model_for(
        caller_id: Caller,
        x_model_key: Annotated[str | None, Header()] = None,
        x_model: Annotated[str | None, Header()] = None,
        x_visitor_id: Annotated[str | None, Header()] = None,
    ) -> "ModelChoice":
        """The model for this request: the caller's own key if sent, else the server's (counted against the caps)."""
        if x_model_key:
            model_name = x_model or settings.model
            field = KEY_FIELDS.get(model_name.partition(":")[0])
            if field is None:
                raise ApiError(
                    400,
                    "bad_model_settings",
                    f"X-Model must be provider:model, with provider one of: {', '.join(KEY_FIELDS)}.",
                )
            # the server's OPENAI_BASE_URL is for the server's key: a caller's key must not be sent there
            own = settings.model_copy(
                update={"model": model_name, field: SecretStr(x_model_key), "openai_base_url": None}
            )
            return ModelChoice(lambda: build_model(own), own_key=True, visitor=None)
        if x_model:
            raise ApiError(
                400, "bad_model_settings", "X-Model needs X-Model-Key: the server's key is only for its model."
            )
        visitor = x_visitor_id or f"caller:{caller_id}"
        if not VISITOR_ID.fullmatch(visitor):
            raise ApiError(422, "invalid_request", "X-Visitor-Id: 1 to 64 letters, digits or _ . : -")
        return ModelChoice(lambda: build_model(settings), own_key=False, visitor=visitor)

    Model = Annotated["ModelChoice", Depends(model_for)]  # noqa: N806 - a type alias for a FastAPI dependency

    def counted(choice: "ModelChoice") -> BaseChatModel:
        """The model, after counting this use against the daily caps when it uses the server's key."""
        if not choice.own_key:
            limits = {
                "all": settings.daily_message_limit,
                f"visitor:{choice.visitor}": settings.daily_limit_per_visitor,
            }
            if not store.use(now().strftime("%Y-%m-%d"), limits):
                raise ApiError(
                    429,
                    "daily_limit",
                    "The daily limit for the demo's model key is reached. Try again tomorrow (UTC), or send your own "
                    "model key in X-Model-Key.",
                )
        return choice.build()

    # ---------- health ----------

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        """The process is up. No key needed."""
        return {"status": "ok"}

    @app.get("/ready", tags=["health"])
    def ready() -> dict[str, str]:
        """The store can be read. No key needed."""
        store.list_held()
        return {"status": "ready"}

    # ---------- messages ----------

    @app.post("/v1/messages", response_model=MessageOut, tags=["messages"])
    def submit(body: MessageIn, choice: Model) -> MessageOut:
        """Process a message: cases, win posts, answers, feedback; or questions for the sender; or held if the model
        failed. Sending the same message again returns what happened the first time, without using the model."""
        message = _message(body, now())
        stored = _stored(message.id)
        if stored is not None and stored.status != "held":  # handled before: no model, nothing counted
            return stored
        return MessageOut.of(process_message(message, model=counted(choice), company=company, store=store))

    @app.get("/v1/messages/{message_id}", response_model=MessageOut, tags=["messages"])
    def get_message(message_id: str, _: Caller) -> MessageOut:
        stored = _stored(message_id)
        if stored is None:
            raise ApiError(404, "not_found", f"No message {message_id!r}.")
        return stored

    @app.post("/v1/messages/{message_id}/reply", response_model=MessageOut, tags=["messages"])
    def reply(message_id: str, body: ReplyIn, choice: Model) -> MessageOut:
        """The sender's answer to our questions."""
        _require_waiting(message_id)
        return MessageOut.of(answer(message_id, body.text, model=counted(choice), company=company, store=store))

    @app.post("/v1/messages/{message_id}/continue", response_model=MessageOut, tags=["messages"])
    def continue_(message_id: str, choice: Model) -> MessageOut:
        """Act on a waiting message without the sender's reply."""
        _require_waiting(message_id)
        return MessageOut.of(continue_without_reply(message_id, model=counted(choice), company=company, store=store))

    @app.post("/v1/messages/{message_id}/retry", response_model=MessageOut, tags=["messages"])
    def retry(message_id: str, choice: Model) -> MessageOut:
        """Try a held message again."""
        if store.held_for(message_id) is None:
            raise ApiError(409, "conflict", f"{message_id} isn't held.")
        return MessageOut.of(retry_held(message_id, model=counted(choice), company=company, store=store))

    @app.get("/v1/waiting", tags=["messages"])
    def waiting(_: Caller) -> list[Clarification]:
        return list(store.list_waiting())

    @app.get("/v1/held", tags=["messages"])
    def held(_: Caller) -> list[HeldMessage]:
        return list(store.list_held())

    # ---------- results ----------

    @app.get("/v1/cases", tags=["cases"])
    def cases(_: Caller, team: str | None = None, status: CaseStatus | None = None) -> list[Case]:
        """Cases, oldest first; `status=needs_review` is the human review queue."""
        return list(store.list_cases(team=team, status=status))

    @app.get("/v1/cases/{number}", tags=["cases"])
    def case(number: int, _: Caller) -> Case:
        found = store.get_case(number)
        if found is None:
            raise ApiError(404, "not_found", f"No case number {number}.")
        return found

    @app.get("/v1/wins", tags=["wins"])
    def wins(_: Caller, status: WinStatus = "approved") -> list[WinPost]:
        """Win posts; the default, `approved`, is the Celebrate All Wins page (newest first)."""
        posts = list(store.list_wins(status=status))
        return sorted(posts, key=lambda post: post.number, reverse=True) if status == "approved" else posts

    @app.post("/v1/wins/{number}/approve", tags=["wins"])
    def approve_win(number: int, body: ApproveIn, who: Caller) -> WinPost:
        """Approve a draft post (the API key's name is recorded as who approved it), optionally editing it."""
        post = _win(number)
        decided = approve(
            post, company.directory, by=who, now=now(), summary=body.summary, person=body.person, team=body.team
        )
        return store.update_win(decided)

    @app.post("/v1/wins/{number}/reject", tags=["wins"])
    def reject_win(number: int, body: RejectIn, who: Caller) -> WinPost:
        return store.update_win(reject(_win(number), by=who, reason=body.reason, now=now()))

    @app.get("/v1/answers", tags=["results"])
    def answers(_: Caller) -> list[Answer]:
        return list(store.list_answers())

    @app.get("/v1/feedback", tags=["results"])
    def feedback(_: Caller) -> list[Feedback]:
        return list(store.list_feedback())

    @app.get("/v1/usage", response_model=UsageOut, tags=["health"])
    def usage(_: Caller) -> UsageOut:
        """Today's use of the server's model key, and the caps."""
        day = now().strftime("%Y-%m-%d")
        return UsageOut(
            day=day,
            messages_today=store.usage(day).get("all", 0),
            daily_message_limit=settings.daily_message_limit,
            daily_limit_per_visitor=settings.daily_limit_per_visitor,
        )

    def _stored(message_id: str) -> MessageOut | None:
        """What is stored about the message, if anything: its result, the questions it waits on, or that it's held."""
        result = store.result_for_message(message_id)
        if result is not None:
            return MessageOut.from_state(message_id, result=result)
        waiting = store.waiting_for(message_id)
        if waiting is not None:
            return MessageOut.from_state(message_id, waiting=waiting)
        held = store.held_for(message_id)
        return MessageOut.from_state(message_id, held=held) if held is not None else None

    def _require_waiting(message_id: str) -> None:
        if store.waiting_for(message_id) is None:
            processed = store.result_for_message(message_id) is not None
            raise ApiError(
                409,
                "conflict",
                f"{message_id} " + ("was already processed." if processed else "isn't waiting for a reply."),
            )

    def _win(number: int) -> WinPost:
        post = store.get_win(number)
        if post is None:
            raise ApiError(404, "not_found", f"No win post number {number}.")
        return post

    return app


class ModelChoice:
    def __init__(self, build: Callable[[], BaseChatModel], *, own_key: bool, visitor: str | None) -> None:
        self.build, self.own_key, self.visitor = build, own_key, visitor


def _message(body: MessageIn, received: datetime) -> Message:
    """The message; without an id, one is made from the content, so the same message sent twice is recognised."""
    message_id = body.id
    if message_id is None:
        content = "\n".join([body.channel, body.sender.model_dump_json(), body.subject or "", body.body])
        message_id = "api-" + hashlib.sha256(content.encode()).hexdigest()[:16]
    return Message(
        id=message_id,
        channel=body.channel,
        sender=body.sender,
        subject=body.subject if body.channel == "email" else None,
        body=body.body,
        received_at=body.received_at or received,
    )
