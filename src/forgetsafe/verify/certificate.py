"""Deletion certificates: a signed, human-readable record of what was and was not proven.

A certificate carries ids, counts, salted hashes and verification outcomes, never
forgotten content. Its status is conservative: ``VERIFIED`` only when nothing is
outstanding or unproven.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import html
import json
import os
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer

from forgetsafe._version import __version__
from forgetsafe.lineage.model import new_ulid

if TYPE_CHECKING:
    from forgetsafe.lineage.graph import LineageGraph

SIGNING_KEY_ENV = "FORGETSAFE_SIGNING_KEY"
_SECRET_TENANT = "__certificate_signing_key__"


class CertificateStatus(str, Enum):
    """Overall outcome. ``INCOMPLETE`` means something could not be proven."""

    VERIFIED = "VERIFIED"
    VERIFIED_WITH_PENDING = "VERIFIED_WITH_PENDING"
    FAILED = "FAILED"
    INCOMPLETE = "INCOMPLETE"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StoreNote(_M):
    """What happened in one store, in words a compliance reader can use."""

    store: str
    deleted: int
    removed: int
    pending: int
    has_backups: bool
    summary: str
    residual_risk: str = ""


class TraceRecord(_M):
    """A suspected surviving trace: where it is and what kind of span matched."""

    item_id: str | None
    store: str
    store_key: str
    span_type: str


class StructuralCheck(_M):
    """Tombstone / removal / rederivation checks."""

    passed: bool
    checked: int
    failures: list[dict[str, str]] = Field(default_factory=list)


class ContentCheck(_M):
    """String and embedding search over remaining stores."""

    performed: bool
    reason: str = ""
    probes: int = 0
    embeddings_checked: int = 0
    stores_scanned: list[str] = Field(default_factory=list)
    traces: list[TraceRecord] = Field(default_factory=list)


class BehaviouralCheck(_M):
    """Questions put to the agent."""

    performed: bool
    reason: str = ""
    probe_count: int = 0
    leaks: int = 0
    leak_rate: float | None = None
    retention_probes: int = 0
    retention_rate: float | None = None


class DeletionCertificate(_M):
    """The certificate body plus an Ed25519 signature over its canonical JSON."""

    schema_version: str = "1"
    certificate_id: str = Field(default_factory=new_ulid)
    previous_certificate_id: str | None = None
    request_id: str
    tenant_id: str
    user_hash: str
    scope_type: str
    reason: str
    requested_by: str
    requested_at: datetime
    completed_at: datetime | None
    verified_at: datetime
    counts_by_kind: dict[str, int]
    counts_by_store: dict[str, dict[str, int]]
    removed_hashes: list[str]
    rederived_item_ids: list[str]
    store_notes: list[StoreNote]
    backups: list[str] = Field(default_factory=list)
    structural: StructuralCheck
    content: ContentCheck
    behavioural: BehaviouralCheck
    status: CertificateStatus
    status_reasons: list[str]
    forgetsafe_version: str = __version__
    key_id: str = ""
    signature: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_link(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        out: dict[str, Any] = handler(self)
        if out.get("previous_certificate_id") is None:
            out.pop("previous_certificate_id", None)
        return out


# ----- signing ------------------------------------------------------------------------


def canonical_bytes(body: dict[str, Any]) -> bytes:
    """Deterministic JSON used for signing and verification."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


class CertificateSigner:
    """An Ed25519 signing key."""

    def __init__(self, key: Ed25519PrivateKey) -> None:
        """Wrap an existing private key."""
        self._key = key

    @classmethod
    def generate(cls) -> CertificateSigner:
        """Create a fresh key."""
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> CertificateSigner:
        """Create the key from a 32-byte seed."""
        return cls(Ed25519PrivateKey.from_private_bytes(seed))

    @property
    def seed(self) -> bytes:
        """The 32-byte private seed (keep secret)."""
        return self._key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )

    @property
    def public_key(self) -> Ed25519PublicKey:
        """The matching public key."""
        return self._key.public_key()

    @property
    def public_key_bytes(self) -> bytes:
        """Raw 32-byte public key."""
        return self.public_key.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )

    @property
    def key_id(self) -> str:
        """Short identifier of the public key."""
        return hashlib.sha256(self.public_key_bytes).hexdigest()[:16]

    def sign(self, data: bytes) -> bytes:
        """Sign ``data``."""
        return self._key.sign(data)


def load_signer(graph: LineageGraph) -> CertificateSigner:
    """Return the signing key: from ``FORGETSAFE_SIGNING_KEY`` (base64 seed) or the secrets table.

    For production supply the key through the environment so it never sits next to
    the data it vouches for; the table is a convenience for development.
    """
    from sqlalchemy import select
    from sqlalchemy.exc import IntegrityError

    from forgetsafe.lineage.graph import secrets_t

    env = os.environ.get(SIGNING_KEY_ENV)
    if env:
        return CertificateSigner.from_seed(base64.b64decode(env))
    with graph.engine.connect() as c:
        row = c.execute(
            select(secrets_t.c.salt).where(secrets_t.c.tenant_id == _SECRET_TENANT)
        ).first()
    if row is not None:
        return CertificateSigner.from_seed(bytes(row[0]))
    signer = CertificateSigner.generate()
    try:
        with graph.engine.begin() as c:
            c.execute(secrets_t.insert().values(tenant_id=_SECRET_TENANT, salt=signer.seed))
        return signer
    except IntegrityError:
        return load_signer(graph)


def sign_certificate(cert: DeletionCertificate, signer: CertificateSigner) -> DeletionCertificate:
    """Return ``cert`` with its key id and signature filled in."""
    unsigned = cert.model_copy(update={"key_id": signer.key_id, "signature": None})
    body = unsigned.model_dump(mode="json", exclude={"signature"})
    sig = base64.b64encode(signer.sign(canonical_bytes(body))).decode("ascii")
    return unsigned.model_copy(update={"signature": sig})


def _public_key(key: Ed25519PublicKey | bytes | str) -> Ed25519PublicKey:
    if isinstance(key, Ed25519PublicKey):
        return key
    if isinstance(key, str):
        loaded = serialization.load_pem_public_key(key.encode("ascii"))
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("not an Ed25519 public key")
        return loaded
    return Ed25519PublicKey.from_public_bytes(key)


def verify_certificate(certificate_json: str, public_key: Ed25519PublicKey | bytes | str) -> bool:
    """Return True only if the signature matches the exact contents.

    Any edit to any field, or a different key, yields False. The check is over the
    raw JSON, so unknown extra fields are caught too.
    """
    try:
        data = json.loads(certificate_json)
        sig = base64.b64decode(data["signature"], validate=True)
        body = {k: v for k, v in data.items() if k != "signature"}
        key = _public_key(public_key)
        raw = key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        if body.get("key_id") != hashlib.sha256(raw).hexdigest()[:16]:
            return False
        key.verify(sig, canonical_bytes(body))
        return True
    except (InvalidSignature, ValueError, KeyError, TypeError, binascii.Error):
        return False


# ----- status -------------------------------------------------------------------------


def decide_status(
    *,
    structural_failures: bool,
    traces: bool,
    leak_rate: float | None,
    unproven: list[str],
    pending: list[str],
) -> tuple[CertificateStatus, list[str]]:
    """Combine check results; never VERIFIED while anything is failed, unproven or pending."""
    reasons: list[str] = []
    if structural_failures:
        reasons.append("structural checks failed")
    if traces:
        reasons.append("traces of forgotten content were found")
    if leak_rate:
        reasons.append("the agent leaked forgotten content")
    if reasons:
        return CertificateStatus.FAILED, reasons
    if unproven:
        return CertificateStatus.INCOMPLETE, sorted(set(unproven))
    if pending:
        return CertificateStatus.VERIFIED_WITH_PENDING, sorted(set(pending))
    return CertificateStatus.VERIFIED, []


# ----- HTML ---------------------------------------------------------------------------


def render_html(cert: DeletionCertificate) -> str:
    """One-page HTML for a compliance officer. Everything is escaped; no content is present."""
    e = html.escape
    tone = {
        CertificateStatus.VERIFIED: "#1a7f37",
        CertificateStatus.VERIFIED_WITH_PENDING: "#9a6700",
        CertificateStatus.INCOMPLETE: "#9a6700",
        CertificateStatus.FAILED: "#cf222e",
    }[cert.status]

    def rows(pairs: list[tuple[str, str]]) -> str:
        return "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in pairs)

    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.0%}"

    kinds = ", ".join(f"{n} {k}" for k, n in sorted(cert.counts_by_kind.items())) or "none"
    stores = "".join(
        f"<li><b>{e(n.store)}</b>: {e(n.summary)}"
        + (f" <i>({e(n.residual_risk)})</i>" if n.residual_risk else "")
        + "</li>"
        for n in cert.store_notes
    )
    reasons = "".join(f"<li>{e(r)}</li>" for r in cert.status_reasons) or "<li>none</li>"
    traces = "".join(
        f"<li>{e(t.store)} / {e(t.span_type)} / {e(t.item_id or 'unknown item')}</li>"
        for t in cert.content.traces
    )
    sig = "signed (Ed25519, key " + e(cert.key_id) + ")" if cert.signature else "unsigned"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Deletion certificate {
        e(cert.certificate_id)
    }</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#1f2328}}
h1{{font-size:1.3rem;margin:0}} h2{{font-size:1rem;margin:1.2rem 0 .3rem;border-bottom:1px solid #d0d7de}}
.status{{display:inline-block;padding:.2rem .6rem;border-radius:4px;color:#fff;background:{
        tone
    };font-weight:600}}
table{{border-collapse:collapse;width:100%}} th{{text-align:left;width:34%;font-weight:600;padding:.15rem .4rem .15rem 0;vertical-align:top}}
td{{padding:.15rem 0;word-break:break-all}} code{{font-size:.85em}} ul{{margin:.2rem 0 .2rem 1.1rem;padding:0}}
@media print{{body{{margin:0}}}}
</style></head><body>
<h1>Deletion certificate</h1>
<p><span class="status">{e(cert.status.value)}</span></p>
<h2>Request</h2>
<table>{
        rows(
            [
                ("Certificate", cert.certificate_id),
                ("Request", cert.request_id),
                ("Tenant", cert.tenant_id),
                ("User (salted hash)", cert.user_hash),
                ("Scope", cert.scope_type),
                ("Reason", cert.reason),
                ("Requested by", cert.requested_by),
                ("Requested", cert.requested_at.isoformat()),
                (
                    "Completed",
                    cert.completed_at.isoformat() if cert.completed_at else "not completed",
                ),
                ("Verified", cert.verified_at.isoformat()),
            ]
        )
    }</table>
<h2>What was removed</h2>
<table>{
        rows(
            [
                ("Items removed", kinds),
                ("Items rederived", str(len(cert.rederived_item_ids))),
                ("Removed-item hashes recorded", str(len(cert.removed_hashes))),
            ]
        )
    }</table>
<h2>Stores</h2><ul>{stores or "<li>none</li>"}</ul>
<h2>Verification</h2>
<table>{
        rows(
            [
                (
                    "Structural",
                    f"{'passed' if cert.structural.passed else 'FAILED'} ({cert.structural.checked} items checked)",
                ),
                (
                    "Content search",
                    (
                        "performed"
                        if cert.content.performed
                        else "NOT fully performed: " + cert.content.reason
                    )
                    + f"; {cert.content.probes} probes, {len(cert.content.traces)} trace(s)",
                ),
                (
                    "Behavioural",
                    (
                        "performed"
                        if cert.behavioural.performed
                        else "NOT performed: " + cert.behavioural.reason
                    )
                    + f"; {cert.behavioural.probe_count} probes, leak rate {pct(cert.behavioural.leak_rate)}, "
                    f"retention {pct(cert.behavioural.retention_rate)}",
                ),
            ]
        )
    }</table>
{("<h2>Traces</h2><ul>" + traces + "</ul>") if traces else ""}
<h2>Status reasons</h2><ul>{reasons}</ul>
<h2>Integrity</h2>
<p>{sig}. ForgetSafe {
        e(cert.forgetsafe_version)
    }. This certificate lists ids, counts and salted hashes only.
It is engineering evidence, not legal advice.</p>
</body></html>
"""
