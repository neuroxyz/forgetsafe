"""Salted hashing helpers.

Hashes are salted per tenant so that the same text hashed under two tenants
yields unrelated digests; a leaked graph therefore cannot be used to confirm a
guess across tenants.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from collections.abc import Mapping
from typing import Any

_TENANT_ENV_SAFE = re.compile(r"^[A-Za-z0-9_]+$")
SALT_ENV_PREFIX = "FORGETSAFE_SALT_"
MASTER_SALT_ENV = "FORGETSAFE_MASTER_SALT"


def generate_salt() -> bytes:
    """Return 32 fresh random bytes for use as a tenant salt."""
    return os.urandom(32)


def salted_hash(salt: bytes, value: str | bytes) -> str:
    """Return the hex SHA-256 of ``salt || 0x00 || value``."""
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(salt + b"\x00" + data).hexdigest()


def hash_params(params: Mapping[str, Any]) -> str:
    """Hash operator parameters canonically.

    Parameters are configuration (temperature, prompt version), never user
    content, so this digest is deliberately unsalted and comparable.
    """
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def env_salt(tenant_id: str, environ: Mapping[str, str] | None = None) -> bytes | None:
    """Resolve a tenant salt supplied through the environment, if any.

    ``FORGETSAFE_SALT_<tenant>`` wins; otherwise ``FORGETSAFE_MASTER_SALT`` is
    expanded per tenant with HMAC. The per-tenant variable is only honoured for
    ids made of ``[A-Za-z0-9_]`` so that two distinct tenants can never map to the
    same variable name.
    """
    env = os.environ if environ is None else environ
    if _TENANT_ENV_SAFE.match(tenant_id):
        specific = env.get(SALT_ENV_PREFIX + tenant_id)
        if specific:
            return specific.encode("utf-8")
    master = env.get(MASTER_SALT_ENV)
    if master:
        return hmac.new(master.encode("utf-8"), tenant_id.encode("utf-8"), "sha256").digest()
    return None
