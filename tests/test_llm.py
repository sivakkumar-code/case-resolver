"""Creating a model makes no network call, so these tests build the real provider classes with a dummy key."""

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from caseresolver.config import Settings
from caseresolver.errors import ConfigurationError
from caseresolver.llm import build_chat_model


@pytest.mark.parametrize(
    ("provider", "key_name", "model_class"),
    [
        ("google_genai", "GOOGLE_API_KEY", ChatGoogleGenerativeAI),
        ("openai", "OPENAI_API_KEY", ChatOpenAI),
        ("anthropic", "ANTHROPIC_API_KEY", ChatAnthropic),
    ],
)
def test_each_provider_works_with_only_its_own_key(
    monkeypatch: pytest.MonkeyPatch, provider: str, key_name: str, model_class: type[BaseChatModel]
) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL", f"{provider}:some-model")
    monkeypatch.setenv(key_name, "dummy")
    assert isinstance(build_chat_model(Settings()), model_class)


@pytest.mark.parametrize(
    ("provider", "key_name"),
    [("google_genai", "GOOGLE_API_KEY"), ("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")],
)
@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key_error_names_the_variable_to_set(
    monkeypatch: pytest.MonkeyPatch, provider: str, key_name: str, value: str | None
) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL", f"{provider}:some-model")
    if value is not None:
        monkeypatch.setenv(key_name, value)
    with pytest.raises(ConfigurationError, match=f"{key_name} is not set"):
        build_chat_model(Settings())


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "unknown:model", "openai:", ""])
def test_bad_model_setting_lists_the_providers(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("CASERESOLVER_MODEL", model)
    with pytest.raises(ConfigurationError, match="google_genai, openai, anthropic"):
        build_chat_model(Settings())


def test_openai_compatible_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Their model names can contain slashes and colons, like "vendor/model:free"."""
    monkeypatch.setenv("CASERESOLVER_MODEL", "openai:vendor/model:free")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.example.com/v1")
    model = build_chat_model(Settings())
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "vendor/model:free"
    assert model.openai_api_base == "https://llm.example.com/v1"


def test_timeout_reaches_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setenv("CASERESOLVER_MODEL_TIMEOUT_SECONDS", "12")
    model = build_chat_model(Settings())
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.timeout == 12
