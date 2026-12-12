"""API keys: named keys from CASERESOLVER_API_KEYS ("name:key,name:key"), sent in the X-API-Key header.

The name says who called; it is recorded as who approved or rejected a win post. Keys are compared in constant time,
and every configured key is compared, so the time taken doesn't reveal which key was close. Messages never include a
key.
"""

import hmac
from dataclasses import dataclass

from pydantic import SecretStr

from caseresolver.errors import ConfigurationError

MIN_KEY_LENGTH = 16
API_KEY_HEADER = "X-API-Key"


@dataclass(frozen=True)
class ApiKey:
    name: str
    secret: SecretStr


def parse_api_keys(raw: SecretStr | None) -> list[ApiKey]:
    """The named keys. Raises ConfigurationError for none, a malformed entry, a short key, or a repeated name."""
    text = raw.get_secret_value().strip() if raw is not None else ""
    if not text:
        raise ConfigurationError(
            "CASERESOLVER_API_KEYS is not set: the API needs at least one key, as name:key "
            f"(e.g. web:<a random key of {MIN_KEY_LENGTH}+ characters>)"
        )
    keys: list[ApiKey] = []
    for number, entry in enumerate(text.split(","), start=1):
        name, separator, secret = entry.strip().partition(":")
        if not separator or not name or not secret:
            raise ConfigurationError(f"CASERESOLVER_API_KEYS entry {number} must be name:key")
        if len(secret) < MIN_KEY_LENGTH:
            raise ConfigurationError(f"the API key named {name!r} is shorter than {MIN_KEY_LENGTH} characters")
        if any(k.name == name for k in keys):
            raise ConfigurationError(f"the API key name {name!r} is used more than once")
        keys.append(ApiKey(name, SecretStr(secret)))
    return keys


def caller_name(presented: str | None, keys: list[ApiKey]) -> str | None:
    """The name of the key that matches, or None. Compares against every key, in constant time each."""
    if not presented:
        return None
    match = None
    for key in keys:
        if hmac.compare_digest(presented.encode(), key.secret.get_secret_value().encode()):
            match = key.name
    return match
