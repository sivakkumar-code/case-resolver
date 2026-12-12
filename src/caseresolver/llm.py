"""Builds the chat model from settings. This is the only place a model is created."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from caseresolver.config import Settings
from caseresolver.errors import ConfigurationError

PROVIDERS = ("google_genai", "openai", "anthropic")
SDK_SINGLE_ATTEMPT = {"google_genai": 1, "openai": 0, "anthropic": 0}  # the max_retries value meaning "one request"


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Create the chat model named in settings, e.g. "google_genai:gemini-3.5-flash-lite".

    Raises ConfigurationError, before any network call, if the provider is unknown or its key is missing.
    """
    provider, _, model_name = settings.model.partition(":")
    if provider not in PROVIDERS or not model_name:
        raise ConfigurationError(
            f"CASERESOLVER_MODEL is {settings.model!r}. It must be provider:model, "
            f"where provider is one of: {', '.join(PROVIDERS)}"
        )

    # Arguments are passed by name, not as **options: mypy can't tell which keys a dict holds, so it couldn't rule out
    # init_chat_model's other overloads and would type the result Any instead of BaseChatModel.
    key = _require_key(settings, provider)
    timeout = settings.model_timeout_seconds
    # Retries happen in caseresolver.resilience, so the SDKs make exactly one request per call. Measured: OpenAI and
    # Claude clients otherwise make 3; Gemini's max_retries becomes the Google client's `attempts` (1 = one request).
    retries = SDK_SINGLE_ATTEMPT[provider]
    if provider == "openai" and settings.openai_base_url:
        return init_chat_model(
            model_name,
            model_provider=provider,
            api_key=key,
            timeout=timeout,
            max_retries=retries,
            base_url=settings.openai_base_url,
        )
    return init_chat_model(model_name, model_provider=provider, api_key=key, timeout=timeout, max_retries=retries)


def _require_key(settings: Settings, provider: str) -> SecretStr:
    """The provider's key, or an error that names the variable to set (and never shows a value)."""
    name, key = {
        "google_genai": ("GOOGLE_API_KEY", settings.google_api_key),
        "openai": ("OPENAI_API_KEY", settings.openai_api_key),
        "anthropic": ("ANTHROPIC_API_KEY", settings.anthropic_api_key),
    }[provider]
    if key is None or not key.get_secret_value().strip():
        raise ConfigurationError(
            f"{name} is not set, and the model {settings.model!r} needs it. "
            "Copy .env.example to .env and add your key there"
        )
    return key
