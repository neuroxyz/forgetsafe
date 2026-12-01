"""Public API placeholders; the engine lands in later phases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from forgetsafe.pipeline.memory import MemoryGraph


@dataclass(frozen=True)
class ForgetRequest:
    """A request to remove a user's data, with dry-run on by default."""

    tenant_id: str
    user_id: str
    dry_run: bool = True


def forget(graph: MemoryGraph, request: ForgetRequest) -> Any:
    """Execute a forget request against a memory graph."""
    raise NotImplementedError("forget engine is not implemented yet")


def verify(graph: MemoryGraph, request_id: str) -> Any:
    """Verify a completed deletion by request id."""
    raise NotImplementedError("verification is not implemented yet")


__all__ = ["ForgetRequest", "MemoryGraph", "forget", "verify"]
