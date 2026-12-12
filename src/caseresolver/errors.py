"""Case Resolver's own error types. Catching `CaseResolverError` catches every error it raises on purpose."""


class CaseResolverError(Exception):
    """Base class for errors Case Resolver raises on purpose. The message is safe to show to a user."""


class ConfigurationError(CaseResolverError):
    """A setting is missing or wrong. The message says how to fix it."""
