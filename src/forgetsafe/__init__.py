"""ForgetSafe: lineage-complete deletion for AI agent memory."""

from __future__ import annotations

from forgetsafe._version import __version__
from forgetsafe.api import (
    Backup,
    DeletionCertificate,
    ForgetRequest,
    MemoryGraph,
    confirm,
    escalate,
    forget,
    list_backups,
    recheck,
    recheck_pending,
    register_backup,
    resume,
    retire_backup,
    verify,
    verify_certificate,
)

__all__ = [
    "Backup",
    "DeletionCertificate",
    "ForgetRequest",
    "MemoryGraph",
    "__version__",
    "confirm",
    "escalate",
    "forget",
    "list_backups",
    "recheck",
    "recheck_pending",
    "register_backup",
    "resume",
    "retire_backup",
    "verify",
    "verify_certificate",
]
