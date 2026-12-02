"""REST API (FastAPI): turns, forget requests, certificates, verification and lineage.

Each API key belongs to one tenant and can only see that tenant's data. Responses
and logs carry ids, kinds, counts and statuses; never content.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from forgetsafe._version import __version__
from forgetsafe.backups import list_backups, register_backup, retire_backup
from forgetsafe.forget.execute import (
    ForgetResult,
    _row,
    build_report,
    confirm,
    forget,
    load_plan,
)
from forgetsafe.forget.resolve import (
    ConfirmationRequired,
    ForgetReason,
    ForgetRequest,
    Scope,
)
from forgetsafe.lineage.graph import ForgetInProgress, LineageError
from forgetsafe.lineage.model import Origin
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.server.config import Settings, build_memory_graph, validate_tenant
from forgetsafe.server.logs import log_event
from forgetsafe.verify.certificate import DeletionCertificate, render_html
from forgetsafe.verify.run import (
    get_certificate,
    latest_certificate,
    recheck,
    recheck_pending,
    verify_request,
)

log = logging.getLogger("forgetsafe.server")
MemoryProvider = Callable[[str], MemoryGraph]


class TurnBody(BaseModel):
    """A conversation turn to store."""

    model_config = ConfigDict(extra="forbid")
    user_id: str
    session_id: str
    role: str
    text: str
    origin: Origin | None = None
    origin_ref: str | None = None


class SessionBody(BaseModel):
    """Which session to consolidate."""

    model_config = ConfigDict(extra="forbid")
    user_id: str
    session_id: str


class ForgetBody(BaseModel):
    """A forget request. ``dry_run`` defaults to true: plan only."""

    model_config = ConfigDict(extra="forbid")
    user_id: str
    scope: Scope
    reason: ForgetReason = ForgetReason.USER_REQUEST
    requested_by: str | None = None
    dry_run: bool = True


class ConfirmBody(BaseModel):
    """Optional candidate ids chosen for a natural-language request."""

    model_config = ConfigDict(extra="forbid")
    confirmed_item_ids: list[str] | None = None


class BackupBody(BaseModel):
    """A backup that may hold forgotten data until it expires or is destroyed."""

    model_config = ConfigDict(extra="forbid")
    store: str
    label: str = Field(max_length=256)
    taken_at: datetime | None = None
    expires_at: datetime | None = None


class ForgetView(BaseModel):
    """What the API returns about a forget request: ids, counts and statuses."""

    request_id: str
    status: str
    scope_type: str
    needs_confirmation: bool = False
    counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    stores: list[dict[str, Any]] = Field(default_factory=list)
    cost: dict[str, int] = Field(default_factory=dict)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    plan_text: str = ""
    certificate_id: str | None = None
    certificate_status: str | None = None
    deleted_by_kind: dict[str, int] = Field(default_factory=dict)
    pending_reasons: list[str] = Field(default_factory=list)


class _TokenBucket:
    def __init__(self, per_minute: int) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(max(per_minute, 1))
        self.state: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def take(self, key: str) -> float:
        """Return 0 if allowed, else seconds to wait."""
        now = time.monotonic()
        with self.lock:
            tokens, last = self.state.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self.state[key] = (tokens - 1.0, now)
                return 0.0
            self.state[key] = (tokens, now)
            return (1.0 - tokens) / self.rate if self.rate else 60.0


def _view(mg: MemoryGraph, request_id: str, result: ForgetResult | None = None) -> ForgetView:
    row = _row(mg, request_id)
    plan = result.plan if result else load_plan(mg, request_id)
    cert = (result.certificate if result else None) or latest_certificate(mg, request_id)
    report = result.report if result and result.report else None
    if report is None and row["status"] not in ("planned", "cancelled"):
        report = build_report(mg, request_id)
    return ForgetView(
        request_id=request_id,
        status=row["status"],
        scope_type=plan.scope_kind,
        needs_confirmation=plan.needs_confirmation,
        counts=plan.counts(),
        stores=[s.model_dump() for s in plan.stores],
        cost=plan.cost.model_dump(),
        candidates=plan.candidates,
        plan_text=plan.summary(),
        certificate_id=cert.certificate_id if cert else None,
        certificate_status=cert.status.value if cert else None,
        deleted_by_kind=report.deleted_by_kind if report else {},
        pending_reasons=report.pending_reasons if report else [],
    )


def create_app(
    memories: Mapping[str, MemoryGraph] | MemoryProvider,
    api_keys: Mapping[str, str],
    *,
    rate_limit_per_minute: int = 120,
) -> FastAPI:
    """Build the application.

    ``api_keys`` maps each secret key to its tenant id; ``memories`` is a mapping or a
    callable returning that tenant's :class:`MemoryGraph`.
    """
    for tenant in api_keys.values():
        validate_tenant(tenant)
    by_hash = {hashlib.sha256(k.encode()).hexdigest(): t for k, t in api_keys.items()}
    cache: dict[str, MemoryGraph] = {}
    cache_lock = threading.Lock()
    bucket = _TokenBucket(rate_limit_per_minute)

    def memory_for(tenant: str) -> MemoryGraph:
        with cache_lock:
            if tenant not in cache:
                cache[tenant] = memories(tenant) if callable(memories) else memories[tenant]
            return cache[tenant]

    app = FastAPI(
        title="ForgetSafe",
        version=__version__,
        description="Lineage-complete deletion for AI agent memory, with signed deletion certificates.",
    )

    def auth(
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> tuple[str, MemoryGraph]:
        key = x_api_key or (
            authorization[7:]
            if authorization and authorization.lower().startswith("bearer ")
            else None
        )
        digest = hashlib.sha256((key or "").encode()).hexdigest()
        tenant = next((t for h, t in by_hash.items() if hmac.compare_digest(h, digest)), None)
        if tenant is None:
            raise HTTPException(
                401, "missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"}
            )
        wait = bucket.take(digest)
        if wait > 0:
            raise HTTPException(
                429, "rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)}
            )
        return tenant, memory_for(tenant)

    Auth = Depends(auth)

    @app.middleware("http")
    async def access_log(request: Request, call_next: Callable[[Request], Any]) -> Response:
        start = time.perf_counter()
        response: Response = await call_next(request)
        log_event(
            log,
            "request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        return response

    @app.exception_handler(ConfirmationRequired)
    async def _confirmation(_: Request, exc: ConfirmationRequired) -> JSONResponse:
        return JSONResponse({"detail": str(exc), "needs_confirmation": True}, status_code=409)

    @app.exception_handler(ForgetInProgress)
    async def _busy(_: Request, exc: ForgetInProgress) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(PipelineError)
    async def _bad(_: Request, exc: PipelineError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(LineageError)
    async def _lineage(_: Request, exc: LineageError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        # The exception text may hold forgotten content; log the class only.
        log_event(log, "unhandled_error", error_type=type(exc).__name__)
        return JSONResponse({"detail": "internal error"}, status_code=500)

    def owned(mg: MemoryGraph, tenant: str, request_id: str) -> None:
        try:
            row = _row(mg, request_id)
        except PipelineError:
            raise HTTPException(404, "unknown request") from None
        if row["tenant_id"] != tenant:
            raise HTTPException(404, "unknown request")

    @app.get("/healthz", tags=["meta"])
    def healthz() -> dict[str, str]:
        """Liveness probe (no authentication)."""
        return {"status": "ok", "version": __version__}

    @app.get("/v1/signing-key", tags=["certificates"])
    def signing_key(who: tuple[str, MemoryGraph] = Auth) -> dict[str, str]:
        """The public key that certificates are signed with, for offline verification."""
        from cryptography.hazmat.primitives import serialization

        from forgetsafe.verify.certificate import load_signer

        _, mg = who
        signer = load_signer(mg.graph)
        pem = signer.public_key.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode("ascii")
        return {"key_id": signer.key_id, "public_key_pem": pem}

    @app.post("/v1/turns", tags=["memory"])
    def add_turn(body: TurnBody, who: tuple[str, MemoryGraph] = Auth) -> dict[str, str]:
        """Store a conversation turn and return its item id."""
        _, mg = who
        try:
            item = mg.add_turn(
                body.user_id, body.session_id, body.role, body.text, body.origin, body.origin_ref
            )
        except ValueError:
            raise HTTPException(422, "role must be 'user' or 'assistant'") from None
        return {"item_id": item.id, "kind": item.kind.value}

    @app.post("/v1/consolidate", tags=["memory"])
    def consolidate(body: SessionBody, who: tuple[str, MemoryGraph] = Auth) -> dict[str, int]:
        """Extract facts, update the profile and summarize a finished session."""
        _, mg = who
        res = mg.end_session(body.user_id, body.session_id)
        return {
            "facts": len(res.facts),
            "profile_items": len(res.profile_items),
            "summaries": int(res.summary is not None) + int(res.rolling is not None),
        }

    @app.post("/v1/forget", tags=["forget"])
    def post_forget(body: ForgetBody, who: tuple[str, MemoryGraph] = Auth) -> ForgetView:
        """Plan a forget request (dry run by default) or, with ``dry_run=false``, run it."""
        tenant, mg = who
        request = ForgetRequest(
            tenant_id=tenant,
            user_id=body.user_id,
            scope=body.scope,
            reason=body.reason,
            requested_by=body.requested_by or f"api:{tenant}",
            dry_run=body.dry_run,
        )
        result = forget(mg, request)
        log_event(
            log,
            "forget",
            tenant_id=tenant,
            request_id=result.request_id,
            scope_type=result.plan.scope_kind,
            status=result.status,
        )
        return _view(mg, result.request_id, result)

    @app.post("/v1/forget/{request_id}/confirm", tags=["forget"])
    def post_confirm(
        request_id: str, body: ConfirmBody | None = None, who: tuple[str, MemoryGraph] = Auth
    ) -> ForgetView:
        """Execute a planned request. Natural-language requests may pass chosen candidate ids."""
        tenant, mg = who
        owned(mg, tenant, request_id)
        result = confirm(
            mg, request_id, confirmed_item_ids=body.confirmed_item_ids if body else None
        )
        log_event(log, "confirm", tenant_id=tenant, request_id=request_id, status=result.status)
        return _view(mg, request_id, result)

    @app.get("/v1/forget/{request_id}", tags=["forget"])
    def get_forget(request_id: str, who: tuple[str, MemoryGraph] = Auth) -> ForgetView:
        """Status, plan and outcome of a request (ids, kinds and counts only)."""
        tenant, mg = who
        owned(mg, tenant, request_id)
        return _view(mg, request_id)

    def cert_response(cert: DeletionCertificate, request: Request, fmt: str | None) -> Response:
        wants_html = fmt == "html" or (
            fmt is None and "text/html" in request.headers.get("accept", "")
        )
        if wants_html:
            return HTMLResponse(render_html(cert))
        # The exact signed JSON, so clients can verify the signature over what they receive.
        return Response(cert.model_dump_json(), media_type="application/json")

    @app.get("/v1/certificates/{certificate_id}", tags=["certificates"])
    def get_cert(
        certificate_id: str,
        request: Request,
        format: str | None = Query(default=None, pattern="^(json|html)$"),
        who: tuple[str, MemoryGraph] = Auth,
    ) -> Response:
        """A deletion certificate as signed JSON, or as a one-page HTML report."""
        tenant, mg = who
        cert = get_certificate(mg, certificate_id)
        if cert is None or cert.tenant_id != tenant:
            raise HTTPException(404, "unknown certificate")
        return cert_response(cert, request, format)

    @app.post("/v1/verify/{request_id}", tags=["certificates"])
    def post_verify(
        request_id: str, request: Request, who: tuple[str, MemoryGraph] = Auth
    ) -> Response:
        """Re-verify a finished request and return a fresh certificate."""
        tenant, mg = who
        owned(mg, tenant, request_id)
        return cert_response(verify_request(mg, request_id), request, None)

    @app.post("/v1/forget/{request_id}/recheck", tags=["certificates"])
    def post_recheck(
        request_id: str, request: Request, who: tuple[str, MemoryGraph] = Auth
    ) -> Response:
        """Re-evaluate pending backups and issue a new certificate if the status changed."""
        tenant, mg = who
        owned(mg, tenant, request_id)
        return cert_response(recheck(mg, request_id), request, None)

    @app.post("/v1/recheck", tags=["certificates"])
    def post_recheck_all(who: tuple[str, MemoryGraph] = Auth) -> dict[str, Any]:
        """Recheck every pending request of the tenant."""
        _, mg = who
        changed = recheck_pending(mg)
        return {
            "changed": [
                {"request_id": c.request_id, "certificate_id": c.certificate_id, "status": c.status}
                for c in changed
            ]
        }

    @app.post("/v1/backups", tags=["backups"])
    def post_backup(body: BackupBody, who: tuple[str, MemoryGraph] = Auth) -> dict[str, Any]:
        """Register a backup of a store."""
        tenant, mg = who
        try:
            b = register_backup(
                mg.graph,
                tenant,
                body.store,
                body.label,
                taken_at=body.taken_at,
                expires_at=body.expires_at,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"backup_id": b.backup_id}

    @app.get("/v1/backups", tags=["backups"])
    def get_backups(who: tuple[str, MemoryGraph] = Auth) -> list[dict[str, Any]]:
        """List the tenant's backups."""
        tenant, mg = who
        return [
            {
                "backup_id": b.backup_id,
                "store": b.store,
                "label": b.label,
                "taken_at": b.taken_at,
                "expires_at": b.expires_at,
                "retired_at": b.retired_at,
            }
            for b in list_backups(mg.graph, tenant)
        ]

    @app.delete("/v1/backups/{backup_id}", tags=["backups"])
    def delete_backup(backup_id: str, who: tuple[str, MemoryGraph] = Auth) -> dict[str, bool]:
        """Mark a backup as destroyed."""
        tenant, mg = who
        if not retire_backup(mg.graph, tenant, backup_id):
            raise HTTPException(404, "unknown or already retired backup")
        return {"retired": True}

    @app.get("/v1/lineage/{item_id}", tags=["lineage"])
    def lineage(item_id: str, who: tuple[str, MemoryGraph] = Auth) -> dict[str, Any]:
        """Ancestors and descendants of an item: ids and kinds only."""
        tenant, mg = who
        item = mg.graph.get_item(item_id)
        if item is None or item.tenant_id != tenant:
            raise HTTPException(404, "unknown item")
        anc, desc = mg.graph.ancestors([item_id]), mg.graph.descendants([item_id])
        found = mg.graph.get_items(anc | desc)

        def rows(ids: set[str]) -> list[dict[str, str]]:
            return [{"id": i, "kind": found[i].kind.value} for i in sorted(ids) if i in found]

        return {
            "item_id": item_id,
            "kind": item.kind.value,
            "status": item.status.value,
            "ancestors": rows(anc),
            "descendants": rows(desc),
        }

    return app


def create_app_from_env() -> FastAPI:
    """Application factory for ``uvicorn --factory``; configured through ``FORGETSAFE_*``."""
    from forgetsafe.server.logs import install_json_logging

    settings = Settings.from_env()
    if not settings.api_keys:
        raise RuntimeError("set FORGETSAFE_API_KEYS to 'tenant:key,tenant2:key2'")
    install_json_logging("forgetsafe")
    return create_app(
        lambda tenant: build_memory_graph(settings, tenant),
        settings.api_keys,
        rate_limit_per_minute=settings.rate_limit_per_minute,
    )
