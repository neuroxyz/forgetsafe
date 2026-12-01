"""Public API of ForgetSafe."""

from __future__ import annotations

from typing import Any

from forgetsafe.forget.execute import ForgetResult, confirm, forget, resume
from forgetsafe.forget.resolve import ForgetReason, ForgetRequest
from forgetsafe.pipeline.memory import MemoryGraph


def verify(graph: MemoryGraph, request_id: str) -> Any:
    """Verify a completed deletion by request id."""
    raise NotImplementedError("verification is not implemented yet")


__all__ = [
    "ForgetReason",
    "ForgetRequest",
    "ForgetResult",
    "MemoryGraph",
    "confirm",
    "forget",
    "resume",
    "verify",
]
