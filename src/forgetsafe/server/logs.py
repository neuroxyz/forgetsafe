"""Structured logging that cannot carry forgotten text.

Records may only expose an allow-listed set of fields. Free-text messages,
formatting arguments and exception text are dropped, because any of them can hold
the very content a user asked to forget. Exceptions are reduced to their class name.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

ALLOWED_FIELDS = frozenset(
    {
        "event",
        "tenant_id",
        "request_id",
        "certificate_id",
        "status",
        "status_code",
        "scope_type",
        "method",
        "path",
        "duration_ms",
        "item_count",
        "error_type",
    }
)
# Identifier-shaped strings only: ids, event names and paths pass, sentences do not.
_SAFE_STR = re.compile(r"^[\w./:\-]{0,200}$")
_STANDARD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


def sanitize_fields(fields: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only allow-listed, scalar, identifier-shaped values."""
    clean: dict[str, Any] = {}
    for key, value in (fields or {}).items():
        if key not in ALLOWED_FIELDS:
            continue
        if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
            clean[key] = value
        elif isinstance(value, str):
            clean[key] = value if _SAFE_STR.match(value) else "<redacted>"
    return clean


class AllowListFilter(logging.Filter):
    """Rewrite every record so only allow-listed fields remain."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize ``record`` in place; never drops records, only their free text."""
        fields = sanitize_fields(getattr(record, "fields", None))
        if record.exc_info and record.exc_info[0] is not None:
            fields.setdefault("error_type", record.exc_info[0].__name__)
        for key in [k for k in record.__dict__ if k not in _STANDARD]:
            delattr(record, key)
        record.msg = str(fields.get("event", "log"))
        record.args = ()
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        record.fields = fields
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line containing the level, time and allow-listed fields."""

    def format(self, record: logging.LogRecord) -> str:
        """Render the record."""
        fields = sanitize_fields(getattr(record, "fields", None))
        body = {"ts": round(time.time(), 3), "level": record.levelname, **fields}
        return json.dumps(body, sort_keys=True)


def install_json_logging(
    logger_name: str = "forgetsafe", level: int = logging.INFO
) -> logging.Handler:
    """Attach a sanitizing JSON handler to ``logger_name`` and everything under it."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(AllowListFilter())
    logger = logging.getLogger(logger_name)
    logger.addHandler(handler)
    logger.setLevel(level)
    return handler


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Emit a structured event; anything outside the allow-list is discarded."""
    logger.info(event, extra={"fields": {"event": event, **fields}})
