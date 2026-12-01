"""Public API of ForgetSafe."""

from __future__ import annotations

from typing import Any

from forgetsafe.forget.execute import ForgetResult, confirm, forget, resume
from forgetsafe.forget.resolve import ForgetReason, ForgetRequest
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.verify.certificate import DeletionCertificate, verify_certificate
from forgetsafe.verify.run import escalate, get_certificate, latest_certificate, verify_request


def verify(graph: MemoryGraph, request_id: str, **kwargs: Any) -> DeletionCertificate:
    """Verify a completed deletion by request id and return its signed certificate.

    Content and behavioural probes only exist in the process that ran the deletion
    (they are never persisted), so a later call re-runs the structural checks and an
    exact-copy search and says so in the certificate.
    """
    return verify_request(graph, request_id, **kwargs)


__all__ = [
    "DeletionCertificate",
    "ForgetReason",
    "ForgetRequest",
    "ForgetResult",
    "MemoryGraph",
    "confirm",
    "escalate",
    "forget",
    "get_certificate",
    "latest_certificate",
    "resume",
    "verify",
    "verify_certificate",
]
