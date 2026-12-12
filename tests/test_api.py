from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelAuthenticationError, ModelRateLimitError
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from caseresolver import cli
from caseresolver.api.app import create_app
from caseresolver.api.auth import caller_name, parse_api_keys
from caseresolver.api.errors import status_for
from caseresolver.api.limits import RateLimiter
from caseresolver.config import Settings
from caseresolver.dataset import Company, DataError, load_directory, load_policy
from caseresolver.errors import CaseResolverError, ConfigurationError
from caseresolver.help import HelpIndex
from caseresolver.processing import NotWaitingError
from caseresolver.store import SQLiteStore
from caseresolver.wins import WinError
from fakes import StructuredFake, analysis, item

DIRECTORY = load_directory()
COMPANY = Company(DIRECTORY, load_policy(DIRECTORY), HelpIndex(()))  # no help articles: no answer lookups
WEB_KEY = "web-key-0123456789abcdef"
OPS_KEY = "ops-key-0123456789abcdef"
NOW = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)
WEB = {"X-API-Key": WEB_KEY}
OPS = {"X-API-Key": OPS_KEY}

MESSAGE = {
    "channel": "email",
    "sender": {"name": "Lena", "company": "Kestrel Foods"},
    "subject": "Help",
    "body": "Thanks Priya for the help! But my invoice shows 25 seats, we have 18.",
}
ANSWER = analysis(
    item("appreciation", quotes=["Thanks Priya"], recipient_name="Priya"),
    item("issue", quotes=["invoice shows 25 seats"], team="billing", priority="normal"),
)
VAGUE = analysis(
    item("issue", quotes=["invoice shows 25 seats"], team="billing", priority="normal", needs_details=True)
)


class Models:
    """The model factory given to the app: hands out one scripted fake and records the settings of each request."""

    def __init__(self, *replies: Any) -> None:  # noqa: ANN401
        self.fake = StructuredFake(list(replies))
        self.settings: list[Settings] = []

    def __call__(self, settings: Settings) -> BaseChatModel:
        self.settings.append(settings)
        return self.fake


def settings_with(**values: Any) -> Settings:  # noqa: ANN401
    """Settings from field names (as if they came from the environment, under their variable names)."""
    by_alias = {str(Settings.model_fields[name].validation_alias): value for name, value in values.items()}
    return Settings(**by_alias)


def app_with(tmp_path: Path, models: Models, **settings: Any) -> TestClient:  # noqa: ANN401
    values: dict[str, Any] = {"api_keys": f"web:{WEB_KEY},ops:{OPS_KEY}", "data_dir": tmp_path, **settings}
    app = create_app(
        settings_with(**values),
        company=COMPANY,
        store=SQLiteStore(tmp_path / "cases.db"),
        build_model=models,
        now=lambda: NOW,
    )
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def models() -> Models:
    return Models(ANSWER)


@pytest.fixture
def client(tmp_path: Path, models: Models) -> Iterator[TestClient]:
    with app_with(tmp_path, models) as test_client:
        yield test_client


# ---------- keys and errors ----------


def test_health_and_ready_need_no_key(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key-0123456789"}])
def test_v1_needs_a_valid_key(client: TestClient, headers: dict[str, str]) -> None:
    response = client.get("/v1/cases", headers={**headers, "X-Request-ID": "req-1"})
    assert response.status_code == 401
    assert response.json() == {
        "error": {
            "code": "unauthorized",
            "message": "Send a valid API key in the X-API-Key header.",
            "request_id": "req-1",
        }
    }
    assert response.headers["X-Request-ID"] == "req-1"


def test_a_request_id_is_made_when_none_is_sent(client: TestClient) -> None:
    assert len(client.get("/health").headers["X-Request-ID"]) == 32


def test_invalid_body(client: TestClient) -> None:
    response = client.post("/v1/messages", headers=WEB, json={"channel": "fax", "body": "", "extra": 1})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert "channel: Input should be 'email', 'comment' or 'query'" in error["message"]


def test_a_too_long_message_is_refused(client: TestClient) -> None:
    response = client.post("/v1/messages", headers=WEB, json={**MESSAGE, "body": "x" * 10_001})
    assert response.status_code == 422


def test_unknown_route(client: TestClient) -> None:
    assert client.get("/v1/nothing", headers=WEB).json()["error"]["code"] == "not_found"


def test_an_unexpected_error_hides_its_details(tmp_path: Path) -> None:
    class Broken(Models):
        def __call__(self, settings: Settings) -> BaseChatModel:
            raise ZeroDivisionError("secret detail")

    with app_with(tmp_path, Broken()) as broken:
        response = broken.post("/v1/messages", headers=WEB, json=MESSAGE)
    assert response.status_code == 500
    body = response.json()["error"]
    assert body["code"] == "internal_error"
    assert "secret detail" not in response.text
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_a_model_error_outside_processing(tmp_path: Path) -> None:
    class Refused(Models):
        def __call__(self, settings: Settings) -> BaseChatModel:
            raise ModelAuthenticationError("bad key details")

    with app_with(tmp_path, Refused()) as refused:
        response = refused.post("/v1/messages", headers=WEB, json=MESSAGE)
    assert response.status_code == 502
    assert response.json()["error"]["message"] == "The model call failed (ModelAuthenticationError)."


# ---------- messages ----------


def test_submit_and_send_again(client: TestClient, models: Models) -> None:
    first = client.post("/v1/messages", headers=WEB, json=MESSAGE)
    assert first.status_code == 200
    body = first.json()
    assert (body["status"], body["new"]) == ("processed", True)
    assert body["message_id"].startswith("api-")
    assert [c["team"] for c in body["cases"]] == ["billing"]
    assert [w["recipient_person"] for w in body["wins"]] == ["priya-raman"]
    again = client.post("/v1/messages", headers=WEB, json=MESSAGE).json()
    assert (again["status"], again["new"], again["cases"]) == ("processed", False, body["cases"])
    assert len(models.fake.received) == 1  # sent again: no model call
    assert client.get("/v1/usage", headers=WEB).json()["messages_today"] == 1  # and not counted twice
    assert client.get(f"/v1/messages/{body['message_id']}", headers=OPS).json()["cases"] == body["cases"]


def test_your_own_message_id(client: TestClient) -> None:
    assert client.post("/v1/messages", headers=WEB, json={**MESSAGE, "id": "crm-123"}).json()["message_id"] == "crm-123"


def test_unknown_message(client: TestClient) -> None:
    assert client.get("/v1/messages/nope", headers=WEB).status_code == 404


def test_questions_reply_and_continue(tmp_path: Path) -> None:
    models = Models(
        VAGUE,
        {"questions": ["Which invoice?"]},
        ANSWER,
        VAGUE,
        {"questions": ["Which invoice?"]},
        {"case_number": None, "reason": "A different message."},  # continuing m-2 compares it with m-1's open case
    )
    with app_with(tmp_path, models) as client:
        waiting = client.post("/v1/messages", headers=WEB, json={**MESSAGE, "id": "m-1"}).json()
        assert (waiting["status"], waiting["questions"]) == ("waiting", ["Which invoice?"])
        assert [w["message"]["id"] for w in client.get("/v1/waiting", headers=OPS).json()] == ["m-1"]
        assert client.get("/v1/messages/m-1", headers=OPS).json()["status"] == "waiting"
        done = client.post("/v1/messages/m-1/reply", headers=WEB, json={"text": "INV-1: 25 seats, we have 18"}).json()
        assert (done["status"], done["follow_up"]["reply"]) == ("processed", "INV-1: 25 seats, we have 18")
        again = client.post("/v1/messages/m-1/reply", headers=WEB, json={"text": "again"})
        assert (again.status_code, again.json()["error"]["message"]) == (409, "m-1 was already processed.")

        client.post("/v1/messages", headers=WEB, json={**MESSAGE, "id": "m-2"})
        continued = client.post("/v1/messages/m-2/continue", headers=WEB).json()
        assert continued["cases"][0]["status"] == "needs_review"
        assert client.post("/v1/messages/m-3/continue", headers=WEB).json()["error"]["message"] == (
            "m-3 isn't waiting for a reply."
        )


def test_held_and_retry(tmp_path: Path) -> None:
    with app_with(tmp_path, Models(ModelRateLimitError("down"), ANSWER)) as client:
        held = client.post("/v1/messages", headers=WEB, json={**MESSAGE, "id": "m-1"}).json()
        assert held == {
            **held,
            "status": "held",
            "held": {"reason": "ModelRateLimitError", "attempts": 1, "has_reply": False},
        }
        assert [h["message"]["id"] for h in client.get("/v1/held", headers=OPS).json()] == ["m-1"]
        assert client.get("/v1/messages/m-1", headers=OPS).json()["status"] == "held"
        assert client.post("/v1/messages/m-1/retry", headers=WEB).json()["status"] == "processed"
        assert client.post("/v1/messages/m-1/retry", headers=WEB).status_code == 409


def test_a_held_message_sent_again_is_tried_again(tmp_path: Path) -> None:
    with app_with(tmp_path, Models(ModelRateLimitError("down"), ANSWER)) as client:
        client.post("/v1/messages", headers=WEB, json=MESSAGE)
        assert client.post("/v1/messages", headers=WEB, json=MESSAGE).json()["status"] == "processed"


# ---------- results and decisions ----------


def test_cases_wins_and_decisions(client: TestClient) -> None:
    client.post("/v1/messages", headers=WEB, json=MESSAGE)
    assert [c["team"] for c in client.get("/v1/cases?team=billing", headers=OPS).json()] == ["billing"]
    assert client.get("/v1/cases?status=needs_review", headers=OPS).json() == []
    assert client.get("/v1/cases/1", headers=OPS).json()["number"] == 1
    assert client.get("/v1/cases/9", headers=OPS).status_code == 404

    assert client.get("/v1/wins", headers=OPS).json() == []  # only approved posts by default
    assert len(client.get("/v1/wins?status=pending", headers=OPS).json()) == 1
    approved = client.post("/v1/wins/1/approve", headers=OPS, json={"summary": "Lena thanks Priya."}).json()
    assert (approved["status"], approved["decision"]["by"], approved["summary"]) == (
        "approved",
        "ops",
        "Lena thanks Priya.",
    )
    assert [w["number"] for w in client.get("/v1/wins", headers=WEB).json()] == [1]
    again = client.post("/v1/wins/1/reject", headers=OPS, json={"reason": "no"})
    assert (again.status_code, again.json()["error"]["message"]) == (409, "WIN-0001 was already approved")
    assert client.post("/v1/wins/9/approve", headers=OPS, json={}).status_code == 404


def test_reject_and_bad_decisions(client: TestClient) -> None:
    client.post("/v1/messages", headers=WEB, json=MESSAGE)
    bad = client.post("/v1/wins/1/approve", headers=OPS, json={"person": "nobody"})
    assert (bad.status_code, bad.json()["error"]["code"]) == (422, "invalid_decision")
    rejected = client.post("/v1/wins/1/reject", headers=WEB, json={"reason": "Not a team win"}).json()
    assert (rejected["status"], rejected["decision"]["by"]) == ("rejected", "web")


def test_answers_and_feedback_lists(client: TestClient) -> None:
    assert client.get("/v1/answers", headers=WEB).json() == []
    assert client.get("/v1/feedback", headers=WEB).json() == []


# ---------- model keys and limits ----------


def test_a_callers_own_key_is_used_for_that_request_only(client: TestClient, models: Models) -> None:
    response = client.post(
        "/v1/messages",
        headers={**WEB, "X-Model-Key": "sk-visitor-key", "X-Model": "openai:gpt-test"},
        json=MESSAGE,
    )
    assert response.status_code == 200
    (used,) = models.settings
    assert used.model == "openai:gpt-test"
    assert used.openai_api_key is not None
    assert used.openai_api_key.get_secret_value() == "sk-visitor-key"
    assert used.openai_base_url is None  # the server's OpenAI address is never used with a caller's key
    assert "sk-visitor-key" not in response.text
    assert client.get("/v1/usage", headers=WEB).json()["messages_today"] == 0  # not counted


def test_own_key_with_the_default_model(client: TestClient, models: Models) -> None:
    client.post("/v1/messages", headers={**WEB, "X-Model-Key": "g-visitor"}, json=MESSAGE)
    (used,) = models.settings
    assert used.google_api_key is not None
    assert used.google_api_key.get_secret_value() == "g-visitor"


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        ({"X-Model": "openai:gpt-test"}, "X-Model needs X-Model-Key"),
        ({"X-Model-Key": "k", "X-Model": "mistral:large"}, "X-Model must be provider:model"),
    ],
)
def test_bad_model_headers(client: TestClient, headers: dict[str, str], message: str) -> None:
    response = client.post("/v1/messages", headers={**WEB, **headers}, json=MESSAGE)
    assert response.status_code == 400
    assert response.json()["error"]["message"].startswith(message)


def test_a_bad_model_name_with_an_own_key(tmp_path: Path) -> None:
    from caseresolver.llm import build_chat_model

    app = create_app(
        settings_with(api_keys=f"web:{WEB_KEY}", data_dir=tmp_path),
        company=COMPANY,
        store=SQLiteStore(tmp_path / "cases.db"),
        build_model=build_chat_model,
    )
    response = TestClient(app).post(
        "/v1/messages", headers={**WEB, "X-Model-Key": "k", "X-Model": "openai:"}, json=MESSAGE
    )
    assert (response.status_code, response.json()["error"]["code"]) == (400, "bad_model_settings")


def test_daily_caps_on_the_server_key(tmp_path: Path) -> None:
    replies = [analysis(item(quotes=["Thanks Priya"]))] * 3
    with app_with(tmp_path, Models(*replies), daily_message_limit=2, daily_limit_per_visitor=1) as client:

        def send(n: int, visitor: str) -> Any:  # noqa: ANN401
            return client.post(
                "/v1/messages", headers={**WEB, "X-Visitor-Id": visitor}, json={**MESSAGE, "id": f"m-{n}"}
            )

        assert send(1, "v-1").status_code == 200
        capped = send(2, "v-1")  # this visitor's 1 a day is used
        assert (capped.status_code, capped.json()["error"]["code"]) == (429, "daily_limit")
        assert send(3, "v-2").status_code == 200
        assert send(4, "v-3").json()["error"]["code"] == "daily_limit"  # the overall 2 a day are used
        own = client.post("/v1/messages", headers={**WEB, "X-Model-Key": "k"}, json={**MESSAGE, "id": "m-5"})
        assert own.status_code == 200  # a caller's own key isn't capped
        assert client.get("/v1/usage", headers=WEB).json() == {
            "day": "2026-12-13",
            "messages_today": 2,
            "daily_message_limit": 2,
            "daily_limit_per_visitor": 1,
        }


def test_a_bad_visitor_id(client: TestClient) -> None:
    response = client.post("/v1/messages", headers={**WEB, "X-Visitor-Id": "has spaces"}, json=MESSAGE)
    assert response.status_code == 422


def test_rate_limit_per_caller(tmp_path: Path) -> None:
    with app_with(tmp_path, Models(), api_requests_per_minute=2) as client:
        assert client.get("/v1/cases", headers=WEB).status_code == 200
        assert client.get("/v1/cases", headers=WEB).status_code == 200
        limited = client.get("/v1/cases", headers=WEB)
        assert (limited.status_code, limited.json()["error"]["code"]) == (429, "rate_limited")
        assert int(limited.headers["Retry-After"]) >= 1
        assert client.get("/v1/cases", headers=OPS).status_code == 200  # another caller has its own limit


def test_rate_limiter_window() -> None:
    clock = {"t": 0.0}
    limiter = RateLimiter(2, clock=lambda: clock["t"])
    assert (limiter.allow("a"), limiter.allow("a")) == (None, None)
    assert limiter.allow("a") == 61
    clock["t"] = 60.5
    assert limiter.allow("a") is None


# ---------- configuration ----------


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        (None, "CASERESOLVER_API_KEYS is not set"),
        ("web", "entry 1 must be name:key"),
        ("web:short", "shorter than 16"),
        (f"web:{WEB_KEY},web:{OPS_KEY}", "used more than once"),
    ],
)
def test_api_key_settings(raw: str | None, error: str) -> None:
    with pytest.raises(ConfigurationError, match=error):
        parse_api_keys(SecretStr(raw) if raw is not None else None)


def test_keys_never_appear_in_errors() -> None:
    with pytest.raises(ConfigurationError) as raised:
        parse_api_keys(SecretStr("web:tiny-secret"))
    assert "tiny-secret" not in str(raised.value)


def test_caller_name() -> None:
    keys = parse_api_keys(SecretStr(f"web:{WEB_KEY},ops:{OPS_KEY}"))
    assert (caller_name(OPS_KEY, keys), caller_name("nope", keys), caller_name(None, keys)) == ("ops", None, None)


def test_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: dict[str, Any] = {}
    monkeypatch.setenv("CASERESOLVER_API_KEYS", f"web:{WEB_KEY}")
    monkeypatch.setattr("caseresolver.cli.uvicorn.run", lambda app, **options: ran.update(options, app=app))
    assert cli.main(["serve", "--port", "8123"]) == 0
    assert (ran["host"], ran["port"]) == ("127.0.0.1", 8123)


def test_serve_without_keys(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["serve"]) == 1
    assert capsys.readouterr().err.startswith("error: CASERESOLVER_API_KEYS is not set")


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (NotWaitingError("x"), (409, "conflict")),
        (WinError("x"), (422, "invalid_decision")),
        (ConfigurationError("x"), (400, "bad_model_settings")),
        (DataError("x"), (500, "server_error")),
    ],
)
def test_status_for_our_errors(error: CaseResolverError, status: tuple[int, str]) -> None:
    assert status_for(error) == status
