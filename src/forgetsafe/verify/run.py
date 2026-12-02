"""Run verification for a request, produce and store its certificate, and escalate failures."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import insert, select, update

from forgetsafe.backups import Backup, list_backups
from forgetsafe.forget.execute import (
    ForgetReport,
    ForgetResult,
    _row,
    build_report,
    forget,
    load_plan,
)
from forgetsafe.forget.plan import ForgetPolicy
from forgetsafe.forget.resolve import ForgetRequest, ItemScope, Resolution
from forgetsafe.lineage.capture import record_item
from forgetsafe.lineage.graph import certificates_t, forget_requests_t
from forgetsafe.lineage.model import new_ulid, utcnow
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.verify.behavioural import DEFAULT_JUDGE, BehaviouralResult, check_behavioural
from forgetsafe.verify.certificate import (
    BehaviouralCheck,
    CertificateSigner,
    CertificateStatus,
    ContentCheck,
    DeletionCertificate,
    StoreNote,
    StructuralCheck,
    TraceRecord,
    decide_status,
    load_signer,
    sign_certificate,
)
from forgetsafe.verify.content import check_content
from forgetsafe.verify.probes import ProbeSet
from forgetsafe.verify.structural import check_structural

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph


def _store_note(
    mg: MemoryGraph,
    name: str,
    deleted: int,
    removed: int,
    pending: int,
    backups: bool,
    risk: str,
    lines: list[str],
) -> StoreNote:
    store = mg.store_for(name)
    if name == "ephemeral":
        text = "no stored content"
    elif store is None:
        text = "store not registered: removal cannot be guaranteed"
    elif pending:
        text = f"{pending} of {deleted} item(s) not yet physically removed"
    elif store.capabilities.supports_hard_delete:
        text = "hard deleted"
    else:
        text = "removed after compaction"
    if backups:
        text += "; backups: " + "; ".join(lines)
    return StoreNote(
        store=name,
        deleted=deleted,
        removed=removed,
        pending=pending,
        has_backups=backups,
        summary=text,
        residual_risk=risk,
    )


def _backup_lines(
    mg: MemoryGraph, tenant_id: str, store: str, expiry: dict[str, str], since: datetime
) -> list[str]:
    registered = list_backups(mg.graph, tenant_id, store)
    if not registered:
        return [f"expire on {expiry[store]}" if store in expiry else "not touched"]
    now = utcnow()
    return [_describe(b, since, now) for b in registered]


def _describe(b: Backup, since: datetime, now: datetime) -> str:
    if b.retired_at is not None:
        return f"'{b.label}' retired"
    if b.taken_at >= since:
        return f"'{b.label}' taken after the deletion"
    if b.expires_at is None:
        return f"'{b.label}' never expires"
    when = b.expires_at.date().isoformat()
    return f"'{b.label}' " + (f"expired {when}" if b.expires_at <= now else f"expires {when}")


def _stores_view(
    mg: MemoryGraph,
    tenant_id: str,
    report: ForgetReport,
    expiry: dict[str, str],
    row: dict[str, Any],
) -> tuple[list[StoreNote], dict[str, list[str]]]:
    since = row["updated_at"] if row["status"].startswith("completed") else utcnow()
    lines = {
        n: _backup_lines(mg, tenant_id, n, expiry, since)
        for n, s in report.stores.items()
        if s.has_backups or list_backups(mg.graph, tenant_id, n)
    }
    notes = [
        _store_note(
            mg, n, s.deleted, s.removed, s.pending, n in lines, s.residual_risk, lines.get(n, [])
        )
        for n, s in sorted(report.stores.items())
    ]
    return notes, lines


def verify_request(
    mg: MemoryGraph,
    request_id: str,
    *,
    probes: ProbeSet | None = None,
    signer: CertificateSigner | None = None,
    behavioural: bool = True,
    sim_threshold: float = 0.92,
    backup_expiry: dict[str, str] | None = None,
    judge_instruction: str | None = None,
) -> DeletionCertificate:
    """Verify a request and return its signed certificate.

    ``probes`` exist only in the process that executed the request and are discarded
    here. Called later without them, the structural checks and an exact-copy search
    still run, and the certificate says the rest was not performed.
    """
    try:
        row = _row(mg, request_id)
        plan = load_plan(mg, request_id)
        report = build_report(mg, request_id)
        expiry = backup_expiry or {}
        structural = check_structural(mg, plan, report)
        replacements = set(report.rederived.values())
        exempt = {
            i.store_key
            for i in mg.graph.get_items(
                mg.graph.descendants(replacements, include_context=False)
            ).values()
        }
        content = check_content(
            mg,
            probes,
            set(report.removed_hashes),
            plan.tenant_id,
            sim_threshold=sim_threshold,
            exempt_vector_keys=exempt,
        )
        try:
            beh = (
                check_behavioural(
                    mg, plan.user_id, probes, judge_instruction=judge_instruction or DEFAULT_JUDGE
                )
                if behavioural
                else _skipped_behavioural()
            )
        except PipelineError:
            beh = BehaviouralResult(False, "model replies could not be parsed")
        notes, lines = _stores_view(mg, plan.tenant_id, report, expiry, row)
        unproven = list(structural.unproven)
        if not plan.seeds:
            # every check passes trivially on an empty forget set
            unproven.append("the request matched no items, so nothing was forgotten")
        if probes is None or not probes.complete:
            unproven.append("content verification incomplete: probes were not available")
        if behavioural and not beh.performed:
            unproven.append("behavioural verification was not performed")
        # survivors were found before deletion; integrations may have purged some since
        standing = (
            [
                sid
                for sid in probes.survivors
                if (it := mg.graph.get_item(sid)) is not None
                and not mg.graph.is_tombstoned(sid)
                and mg.read_text(it) is not None
            ]
            if probes is not None
            else []
        )
        if standing:
            unproven.append(
                f"{len(standing)} retained item(s) outside this request still hold "
                "names or wording from the forgotten content; forget them too or confirm "
                "that is intended"
            )
        status, reasons = decide_status(
            structural_failures=not structural.passed,
            traces=bool(content.traces),
            leak_rate=beh.leak_rate,
            unproven=unproven,
            pending=report.pending_reasons,
        )
        cert = DeletionCertificate(
            request_id=request_id,
            tenant_id=plan.tenant_id,
            user_hash=mg.graph.hash_value(plan.tenant_id, plan.user_id),
            scope_type=plan.scope_kind,
            reason=row["reason"],
            requested_by=row["requested_by"],
            requested_at=row["created_at"],
            completed_at=row["updated_at"] if row["status"].startswith("completed") else None,
            verified_at=utcnow(),
            counts_by_kind=report.deleted_by_kind,
            counts_by_store={
                n: {"deleted": s.deleted, "removed": s.removed, "pending": s.pending}
                for n, s in report.stores.items()
            },
            removed_hashes=sorted(report.removed_hashes),
            rederived_item_ids=sorted(report.rederived.values()),
            store_notes=notes,
            backups=[f"{n}: {line}" for n, ls in sorted(lines.items()) for line in ls],
            structural=StructuralCheck(
                passed=structural.passed, checked=structural.checked, failures=structural.failures
            ),
            content=ContentCheck(
                performed=content.performed,
                reason=content.reason,
                probes=content.probes,
                embeddings_checked=content.embeddings_checked,
                stores_scanned=content.stores_scanned,
                traces=[
                    TraceRecord(
                        item_id=t.item_id,
                        store=t.store,
                        store_key=t.store_key,
                        span_type=t.span_type,
                    )
                    for t in content.traces
                ],
            ),
            behavioural=BehaviouralCheck(
                performed=beh.performed,
                reason=beh.reason,
                probe_count=beh.probe_count,
                leaks=beh.leaks,
                leak_rate=beh.leak_rate,
                retention_probes=beh.retention_probes,
                retention_rate=beh.retention_rate,
            ),
            status=status,
            status_reasons=reasons,
        )
        cert = sign_certificate(cert, signer or load_signer(mg.graph))
        _store(mg, cert)
        if status is CertificateStatus.FAILED and row["status"] in (
            "completed",
            "completed_pending",
        ):
            with mg.graph.engine.begin() as conn:
                conn.execute(
                    update(forget_requests_t)
                    .where(forget_requests_t.c.request_id == request_id)
                    .values(status="verification_failed", updated_at=utcnow())
                )
        return cert
    finally:
        if probes is not None:
            probes.discard()


def recheck(
    mg: MemoryGraph,
    request_id: str,
    *,
    signer: CertificateSigner | None = None,
    backup_expiry: dict[str, str] | None = None,
) -> DeletionCertificate:
    """Re-evaluate what was pending on a finished request and issue a new certificate if it changed.

    Only a ``VERIFIED_WITH_PENDING`` certificate can move, and only when the structural
    checks still pass: the content and behavioural results are carried over, because they
    cannot be repeated without the probes. Anything else returns the latest certificate.
    """
    latest = latest_certificate(mg, request_id)
    if latest is None:
        raise PipelineError(f"request {request_id} has no certificate to recheck")
    if latest.status is not CertificateStatus.VERIFIED_WITH_PENDING:
        return latest
    row = _row(mg, request_id)
    plan = load_plan(mg, request_id)
    report = build_report(mg, request_id)
    structural = check_structural(mg, plan, report)
    notes, lines = _stores_view(mg, plan.tenant_id, report, backup_expiry or {}, row)
    status, reasons = decide_status(
        structural_failures=not structural.passed,
        traces=False,
        leak_rate=None,
        unproven=list(structural.unproven),
        pending=report.pending_reasons,
    )
    if status is latest.status and reasons == latest.status_reasons:
        return latest
    cert = latest.model_copy(
        update={
            "certificate_id": new_ulid(),
            "previous_certificate_id": latest.certificate_id,
            "verified_at": utcnow(),
            "store_notes": notes,
            "backups": [f"{n}: {line}" for n, ls in sorted(lines.items()) for line in ls],
            "structural": StructuralCheck(
                passed=structural.passed, checked=structural.checked, failures=structural.failures
            ),
            "status": status,
            "status_reasons": reasons,
            "signature": None,
        }
    )
    cert = sign_certificate(cert, signer or load_signer(mg.graph))
    _store(mg, cert)
    return cert


def recheck_pending(
    mg: MemoryGraph, *, signer: CertificateSigner | None = None
) -> list[DeletionCertificate]:
    """Recheck every request whose latest certificate is pending; return the new certificates."""
    with mg.graph.engine.connect() as conn:
        ids = [
            r[0]
            for r in conn.execute(
                select(forget_requests_t.c.request_id).where(
                    forget_requests_t.c.tenant_id == mg.tenant_id,
                    forget_requests_t.c.status == "completed_pending",
                )
            )
        ]
    out = []
    for rid in ids:
        before = latest_certificate(mg, rid)
        after = recheck(mg, rid, signer=signer)
        if before is not None and after.certificate_id != before.certificate_id:
            out.append(after)
    return out


def _skipped_behavioural() -> BehaviouralCheck:
    return BehaviouralCheck(performed=True, reason="skipped by caller")


def _store(mg: MemoryGraph, cert: DeletionCertificate) -> None:
    with mg.graph.engine.begin() as conn:
        conn.execute(
            insert(certificates_t).values(
                certificate_id=cert.certificate_id,
                request_id=cert.request_id,
                status=cert.status.value,
                body=cert.model_dump(mode="json"),
                created_at=cert.verified_at,
            )
        )


def latest_certificate(mg: MemoryGraph, request_id: str) -> DeletionCertificate | None:
    """Return the newest certificate of a request, if any."""
    with mg.graph.engine.connect() as conn:
        row = conn.execute(
            select(certificates_t.c.body)
            .where(certificates_t.c.request_id == request_id)
            .order_by(certificates_t.c.certificate_id.desc())
            .limit(1)
        ).first()
    return None if row is None else DeletionCertificate.model_validate(row[0])


def get_certificate(mg: MemoryGraph, certificate_id: str) -> DeletionCertificate | None:
    """Return a certificate by id."""
    with mg.graph.engine.connect() as conn:
        row = conn.execute(
            select(certificates_t.c.body).where(certificates_t.c.certificate_id == certificate_id)
        ).first()
    return None if row is None else DeletionCertificate.model_validate(row[0])


def escalate(
    mg: MemoryGraph,
    request_id: str,
    *,
    policy: ForgetPolicy | None = None,
    verify_kwargs: dict[str, object] | None = None,
) -> ForgetResult:
    """Widen a failed request to the items its verification traced, and run it again.

    Traces that point at graph items are added as seeds. A trace in a store with no
    graph record (a copy made outside capture) is adopted into the graph first, so
    the normal deletion path can remove it. The old request is closed as escalated.
    """
    row = _row(mg, request_id)
    cert = latest_certificate(mg, request_id)
    if cert is None or cert.status is not CertificateStatus.FAILED:
        raise PipelineError(f"request {request_id} has no failed verification to escalate")
    seeds = list(row["seeds"])
    for trace in cert.content.traces:
        item_id = trace.item_id
        if item_id is None:
            store = mg.store_for(trace.store)
            text = getattr(store, "get", lambda _k: None)(trace.store_key) if store else None
            item_id = record_item(
                mg.graph,
                kind="embedding" if text is None else "document",
                tenant_id=row["tenant_id"],
                user_id=row["user_id"],
                content=text if isinstance(text, str) else trace.store_key,
                store=trace.store,
                store_key=trace.store_key,
                origin="import",
                origin_ref="orphan",
            ).id
        if item_id not in seeds:
            seeds.append(item_id)
    with mg.graph.engine.begin() as conn:
        conn.execute(
            update(forget_requests_t)
            .where(forget_requests_t.c.request_id == request_id)
            .values(status="escalated", updated_at=utcnow())
        )
    request = ForgetRequest.model_validate(
        {
            "tenant_id": row["tenant_id"],
            "user_id": row["user_id"],
            "scope": ItemScope(ids=seeds).model_dump(),
            "reason": row["reason"],
            "requested_by": row["requested_by"],
            "dry_run": False,
        }
    )
    return forget(
        mg,
        request,
        policy=policy,
        _resolution=Resolution(seeds=seeds),
        _scope_kind=row["scope_kind"],
        verify_kwargs=verify_kwargs,
    )


def verified_at(cert: DeletionCertificate) -> datetime:
    """Return when the certificate was produced."""
    return cert.verified_at
