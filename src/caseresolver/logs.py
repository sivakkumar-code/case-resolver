"""Structured JSON logs on stderr, off unless asked for (CASERESOLVER_LOG_LEVEL).

One JSON object per line: time, level, event, and the event's fields. Logs carry ids, kinds, counts and error types,
never message text, names or email addresses: messages are personal data, and logs are kept and copied widely.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Literal

LOGGER_NAME = "caseresolver"
LogLevel = Literal["OFF", "DEBUG", "INFO", "WARNING", "ERROR"]

# attributes every LogRecord has; anything else on a record came from `extra=` and is an event field
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        entry |= {key: value for key, value in vars(record).items() if key not in _STANDARD}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def configure_logging(level: LogLevel) -> None:
    """JSON lines on stderr at this level; OFF logs nothing (the CLI's output stays clean)."""
    logger = get_logger()
    logger.handlers.clear()
    logger.propagate = False
    if level == "OFF":
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.CRITICAL + 1)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
