from __future__ import annotations

import io
import json
import logging

import pytest

pytest.importorskip("fastapi")
from forgetsafe.server.logs import (
    ALLOWED_FIELDS,
    AllowListFilter,
    JsonFormatter,
    install_json_logging,
    log_event,
    sanitize_fields,
)

SECRET = "Zebramark"


def make_logger(name: str) -> tuple[logging.Logger, io.StringIO]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(AllowListFilter())
    logger = logging.getLogger(name)
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    return logger, stream


def test_forgotten_text_never_reaches_logs_even_inside_exceptions() -> None:
    logger, stream = make_logger("fs.test.a")
    try:
        raise ValueError(f"could not process: I adore {SECRET} the pet")
    except ValueError:
        logger.exception("failed handling %s", SECRET)  # free text, args and traceback all carry it
    logger.info(
        "plain message %s",
        SECRET,
        extra={"fields": {"event": "x", "item_count": 2, "note": SECRET}},
    )
    logger.warning(f"direct {SECRET}", extra={"user_text": SECRET})
    out = stream.getvalue()
    assert SECRET not in out and "adore" not in out and "Traceback" not in out
    lines = [json.loads(x) for x in out.splitlines()]
    assert lines[0]["error_type"] == "ValueError"  # the class is kept for debugging
    assert lines[1] == {"event": "x", "item_count": 2, "level": "INFO", "ts": lines[1]["ts"]}
    assert set(lines[2]) == {"ts", "level"}


def test_only_allow_listed_scalar_identifier_values_survive() -> None:
    got = sanitize_fields(
        {
            "event": "forget",
            "tenant_id": "tenant-a",
            "request_id": "01ABC",
            "status_code": 200,
            "duration_ms": 1.5,
            "path": "/v1/forget/01ABC",
            "ok": True,
            "scope_type": "I adore Zebramark",
            "error_type": "A" * 300,
            "text": SECRET,
            "item_count": [1],
        }
    )
    assert (
        got["event"] == "forget" and got["status_code"] == 200 and got["path"] == "/v1/forget/01ABC"
    )
    assert (
        got["scope_type"] == "<redacted>" and got["error_type"] == "<redacted>"
    )  # sentences/overlong
    assert "text" not in got and "item_count" not in got and "ok" not in got
    assert sanitize_fields(None) == {} and "text" not in ALLOWED_FIELDS


def test_log_event_and_install_json_logging(capsys: pytest.CaptureFixture[str]) -> None:
    handler = install_json_logging("forgetsafe.logtest")
    logger = logging.getLogger("forgetsafe.logtest.child")
    log_event(logger, "turn_added", tenant_id="t1", item_count=1, secret=SECRET)
    logger.error("boom %s", SECRET, exc_info=RuntimeError(SECRET))
    err = capsys.readouterr().err
    assert "turn_added" in err and SECRET not in err
    logging.getLogger("forgetsafe.logtest").removeHandler(handler)
