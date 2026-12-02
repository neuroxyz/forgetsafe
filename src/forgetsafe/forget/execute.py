"""Run a forget plan safely: write-ahead steps, idempotent effects, crash-safe resume.

Order of effects: redact sources, tombstone in the graph (reads stop returning the
items at once), delete from stores, rederive in topological order, re-embed,
compact stores that need it, then finalize. Every step is persisted before it runs
and marked done after, and every effect is safe to repeat.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, insert, select, update

from forgetsafe.backups import backup_reasons
from forgetsafe.forget.plan import (
    EPHEMERAL_STORE,
    Action,
    ForgetPlan,
    ForgetPolicy,
    Phase,
    PlanStep,
    build_plan,
)
from forgetsafe.forget.rederive import rederive_derivation
from forgetsafe.forget.resolve import (
    ConfirmationRequired,
    FactScope,
    ForgetRequest,
    ItemScope,
    Resolution,
    SupersedeScope,
    contains_fact,
    resolve,
    split_sentences,
)
from forgetsafe.lineage.graph import (
    ACTIVE_FORGET,
    forget_requests_t,
    forget_steps_t,
)
from forgetsafe.lineage.model import ItemKind, ItemStatus, Operator, utcnow
from forgetsafe.pipeline.errors import PipelineError

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

log = logging.getLogger("forgetsafe.forget")
FaultHook = Callable[[str, PlanStep], None]


@dataclass
class StoreReport:
    """Per-store outcome of a request."""

    deleted: int = 0
    removed: int = 0
    pending: int = 0
    notes: list[str] = field(default_factory=list)
    has_backups: bool = False
    residual_risk: str = ""


@dataclass
class ForgetReport:
    """Everything known about how far a request got; contains ids, counts and hashes only."""

    request_id: str
    status: str
    deleted_by_kind: dict[str, int] = field(default_factory=dict)
    stores: dict[str, StoreReport] = field(default_factory=dict)
    rederived: dict[str, str] = field(default_factory=dict)
    flagged: list[str] = field(default_factory=list)
    removed_hashes: list[str] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    pending_reasons: list[str] = field(default_factory=list)


@dataclass
class ForgetResult:
    """Returned by :func:`forget`, :func:`confirm` and :func:`resume`."""

    request_id: str
    status: str
    plan: ForgetPlan
    report: ForgetReport | None = None
    certificate: Any = None  # DeletionCertificate; typed loosely to avoid an import cycle


# ----- persistence --------------------------------------------------------------------


# These scopes hold only ids and replacement text, and a confirmed request must repeat
# their resolution to know which sentences to cut, so the request itself is kept.
_PAYLOAD_SCOPES = (SupersedeScope, FactScope)


def _payload_key(request_id: str) -> str:
    return f"req:{request_id}"


def _save(mg: MemoryGraph, request: ForgetRequest, plan: ForgetPlan, policy: ForgetPolicy) -> None:
    now = utcnow()
    meta = {
        "plan": plan.model_dump(mode="json", exclude={"steps"}),
        "policy": policy.model_dump(mode="json"),
        "keep_ids": [i.item_id for i in plan.items if i.action is Action.KEEP_AND_FLAG],
        "has_payload": isinstance(request.scope, _PAYLOAD_SCOPES),
    }
    with mg.graph.engine.begin() as conn:
        conn.execute(
            delete(forget_steps_t).where(forget_steps_t.c.request_id == request.request_id)
        )
        exists = conn.execute(
            select(forget_requests_t.c.status).where(
                forget_requests_t.c.request_id == request.request_id
            )
        ).first()
        values = dict(
            seeds=plan.seeds,
            meta=meta,
            updated_at=now,
            scope_kind=plan.scope_kind,
            status="planned",
        )
        if exists is None:
            conn.execute(
                insert(forget_requests_t).values(
                    request_id=request.request_id,
                    tenant_id=request.tenant_id,
                    user_id=request.user_id,
                    requested_by=request.requested_by,
                    reason=request.reason.value,
                    created_at=now,
                    **values,
                )
            )
        else:
            conn.execute(
                update(forget_requests_t)
                .where(forget_requests_t.c.request_id == request.request_id)
                .values(**values)
            )
        if plan.steps:
            conn.execute(
                insert(forget_steps_t),
                [
                    dict(
                        request_id=request.request_id,
                        idx=s.idx,
                        phase=s.phase.value,
                        action=s.action,
                        item_id=s.item_id,
                        kind=s.kind,
                        store=s.store,
                        status=s.status,
                        result=s.result,
                    )
                    for s in plan.steps
                ],
            )
    # other scopes can name what is being forgotten, so only their seed ids are kept
    if isinstance(request.scope, _PAYLOAD_SCOPES):
        mg.text_store.put(
            _payload_key(request.request_id), request.model_dump_json(exclude={"dry_run"})
        )


def _row(mg: MemoryGraph, request_id: str) -> dict[str, Any]:
    with mg.graph.engine.connect() as conn:
        row = (
            conn.execute(
                select(forget_requests_t).where(forget_requests_t.c.request_id == request_id)
            )
            .mappings()
            .first()
        )
    if row is None:
        raise PipelineError(f"unknown forget request {request_id}")
    return dict(row)


def _steps(mg: MemoryGraph, request_id: str) -> list[PlanStep]:
    with mg.graph.engine.connect() as conn:
        rows = conn.execute(
            select(forget_steps_t)
            .where(forget_steps_t.c.request_id == request_id)
            .order_by(forget_steps_t.c.idx)
        ).mappings()
        return [
            PlanStep(
                idx=r["idx"],
                phase=Phase(r["phase"]),
                action=r["action"],
                item_id=r["item_id"],
                kind=r["kind"],
                store=r["store"],
                status=r["status"],
                result=dict(r["result"]),
            )
            for r in rows
        ]


def _set_status(mg: MemoryGraph, request_id: str, status: str) -> None:
    with mg.graph.engine.begin() as conn:
        conn.execute(
            update(forget_requests_t)
            .where(forget_requests_t.c.request_id == request_id)
            .values(status=status, updated_at=utcnow())
        )


def load_plan(mg: MemoryGraph, request_id: str) -> ForgetPlan:
    """Rebuild a stored plan, including each step's current status."""
    row = _row(mg, request_id)
    return ForgetPlan.model_validate(
        {**row["meta"]["plan"], "steps": [s.model_dump() for s in _steps(mg, request_id)]}
    )


# ----- execution ----------------------------------------------------------------------


class ForgetExecutor:
    """Executes (or resumes) the persisted steps of one request."""

    def __init__(
        self,
        mg: MemoryGraph,
        request_id: str,
        fault: FaultHook | None = None,
        *,
        build_probes: bool = True,
    ) -> None:
        """Prepare to run ``request_id``; ``fault`` is a test hook called around each step."""
        self.build_probes = build_probes
        self.mg = mg
        self.rid = request_id
        self.fault = fault
        row = _row(mg, request_id)
        self.row = row
        self.meta: dict[str, Any] = row["meta"]
        self.tombstoned = set(self.meta["plan"]["tombstone_ids"])
        self.probes: Any = None  # in-memory only; handed to verification, then discarded

    def run(self) -> ForgetReport:
        """Run every pending step; safe to call again after a crash."""
        mg = self.mg
        with mg.guard(self.row["user_id"]):
            token = ACTIVE_FORGET.set(self.rid)
            try:
                if self.row["status"] in ("planned", "running"):
                    _set_status(mg, self.rid, "running")
                    if self.build_probes:
                        from forgetsafe.verify.probes import build_probes

                        # Before anything is deleted; after an interruption that already
                        # deleted text, the probes come out incomplete and say so.
                        try:
                            self.probes = build_probes(mg, self.rid, load_plan(mg, self.rid))
                        except PipelineError:
                            self.probes = None  # deletion proceeds; the certificate says so
                for step in _steps(mg, self.rid):
                    if step.status == "done":
                        continue
                    if self.fault:
                        self.fault("before", step)
                    t0 = time.perf_counter()
                    result = self._do(step)
                    result["secs"] = round(time.perf_counter() - t0, 4)
                    if self.fault:
                        self.fault("effect", step)  # effect applied, not yet recorded
                    self._finish(step, result)
                    log.info("forget %s step %d %s done", self.rid, step.idx, step.phase.value)
            finally:
                ACTIVE_FORGET.reset(token)
        return build_report(mg, self.rid)

    def _finish(self, step: PlanStep, result: dict[str, Any]) -> None:
        with self.mg.graph.engine.begin() as conn:
            conn.execute(
                update(forget_steps_t)
                .where(forget_steps_t.c.request_id == self.rid, forget_steps_t.c.idx == step.idx)
                .values(status="done", result={**step.result, **result})
            )

    def _replacements(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for s in _steps(self.mg, self.rid):
            if s.phase is Phase.REDERIVE and s.status == "done":
                out.update(s.result.get("replaced", {}))
        return out

    def _do(self, step: PlanStep) -> dict[str, Any]:
        handler = {
            Phase.REDACT: self._redact,
            Phase.TOMBSTONE: self._tombstone,
            Phase.DELETE: self._delete,
            Phase.REDERIVE: self._rederive,
            Phase.REEMBED: self._reembed,
            Phase.COMPACT: self._compact,
            Phase.REPLACE: self._replace,
            Phase.FINALIZE: self._finalize,
        }[step.phase]
        return handler(step)

    def _redact(self, step: PlanStep) -> dict[str, Any]:
        from forgetsafe.pipeline.extractor import _ner_tags

        mg, g = self.mg, self.mg.graph
        turn, fact = g.get_item(step.item_id), g.get_item(step.result["fact_id"])
        if turn is None or fact is None:
            return {"note": "source or fact already gone"}
        text = mg.text_store.get(turn.store_key)
        fact_text = mg.text_store.get(fact.store_key)
        if text is None or fact_text is None or not contains_fact(text, fact_text):
            return {"note": "nothing to redact"}  # a repeat after the sentence was removed
        kept = [
            s for s in split_sentences(text) if fact_text.strip().casefold() not in s.casefold()
        ]
        new_text = " ".join(kept)
        if not new_text:
            mg.text_store.delete(turn.store_key)
            g.tombstone([turn.id], self.rid)
            return {"note": "source became empty and was deleted"}
        mg.text_store.put(turn.store_key, new_text)
        g.set_item_content(turn.id, g.hash_value(turn.tenant_id, new_text), ItemStatus.REDERIVED)
        # Tags came from the old text and may name what was just removed.
        with g.derive("custom", transient=True) as d:
            g.replace_subjects(
                turn.id, _ner_tags(mg, d, turn.tenant_id, turn.id, new_text, new_text)
            )
        return {"note": "sentence removed from source"}

    def _tombstone(self, step: PlanStep) -> dict[str, Any]:
        g = self.mg.graph
        g.tombstone(sorted(self.tombstoned), self.rid)
        g.set_status(self.meta["keep_ids"], ItemStatus.PENDING_EXTERNAL)
        return {"count": len(self.tombstoned)}

    def _delete(self, step: PlanStep) -> dict[str, Any]:
        item = self.mg.graph.get_item(step.item_id)
        if item is None:
            return {"physically_removed": True, "note": "no such item"}
        if item.store == EPHEMERAL_STORE:
            return {"physically_removed": True, "note": "no stored content"}
        store = self.mg.store_for(item.store)
        if store is None:
            # Invariant: say so rather than claim success.
            return {
                "physically_removed": False,
                "note": "store is not registered; removal cannot be guaranteed",
            }
        res = store.delete(item.store_key)
        return {"physically_removed": res.physically_removed, "note": res.note}

    def _rederive(self, step: PlanStep) -> dict[str, Any]:
        old = self.mg.graph.get_derivation(step.item_id)
        if old is None:
            return {"replaced": {}, "note": "derivation missing"}
        out = rederive_derivation(
            self.mg, self.rid, old, tombstoned=self.tombstoned, replacements=self._replacements()
        )
        return {"replaced": out.replaced, "note": out.note}

    def _reembed(self, step: PlanStep) -> dict[str, Any]:
        mg, g = self.mg, self.mg.graph
        target_id = self._replacements().get(step.item_id, step.item_id)
        item = g.get_item(target_id)
        if item is None or g.is_tombstoned(item.id) or mg.read_text(item) is None:
            return {"note": "nothing to embed"}
        live = [
            i
            for i in g.get_items(g.descendants([item.id], include_context=False)).values()
            if i.kind is ItemKind.EMBEDDING and not g.is_tombstoned(i.id)
        ]
        if live:
            return {"note": "already embedded"}
        mg.index_item(item)
        return {"note": "re-embedded"}

    def _compact(self, step: PlanStep) -> dict[str, Any]:
        store = self.mg.store_for(step.store)
        if store is None:
            return {"note": "store is not registered"}
        compact = getattr(store, "compact", None)
        finalized = int(compact()) if compact is not None else 0
        return {
            "finalized": finalized,
            "still_pending": len(store.pending_physical_delete()),
            "residual_risk": store.residual_risk(),
        }

    def _replace(self, step: PlanStep) -> dict[str, Any]:
        from forgetsafe.pipeline import extractor

        mg, g = self.mg, self.mg.graph
        payload = mg.text_store.get(_payload_key(self.rid))
        if payload is None:
            return {"note": "request payload already removed"}
        scope = json.loads(payload)["scope"]
        marker = f"supersede:{self.rid}"
        user, tenant = self.row["user_id"], self.row["tenant_id"]
        found = g.find_items(tenant, user, kinds=[ItemKind.RAW_TURN], origin_ref=marker)
        if found:
            turn = found[0]
        else:
            old = g.get_item(scope["old_fact_id"])
            turn = mg.add_turn(
                user,
                (old.session_id if old else None) or "superseded",
                "user",
                scope["new_text"],
                origin_ref=marker,
            )
        if turn.id in extractor.pending_source_ids(mg, user, turn.session_id or ""):
            facts = mg.extract_facts([turn.id])
        else:
            facts = [
                i
                for i in g.get_items(g.descendants([turn.id], include_context=False)).values()
                if i.kind is ItemKind.FACT
            ]
        fresh = [
            f.id for f in facts if f.id not in g.inputs_consumed(Operator.UPDATE_PROFILE, [f.id])
        ]
        if fresh:
            mg.update_profile(user, fresh)
        return {"new_turn": turn.id, "facts": [f.id for f in facts]}

    def _finalize(self, step: PlanStep) -> dict[str, Any]:
        mg = self.mg
        report = build_report(mg, self.rid, finalizing=True)
        audit = _audit_payload(mg, self.row, report)
        if not any(r.get("final") for r in mg.graph.audit_records(self.rid)):
            mg.graph.append_audit(self.rid, audit)
        if self.meta.get("has_payload"):
            mg.text_store.delete(_payload_key(self.rid))
        pending = bool(report.pending_reasons or report.flagged)
        status = "completed_pending" if pending else "completed"
        _set_status(mg, self.rid, status)
        return {"status": status}


def build_report(mg: MemoryGraph, request_id: str, *, finalizing: bool = False) -> ForgetReport:
    """Summarize a request from its persisted steps (ids, counts and hashes only)."""
    row = _row(mg, request_id)
    steps = _steps(mg, request_id)
    g = mg.graph
    compacted = {
        s.store: s.result for s in steps if s.phase is Phase.COMPACT and s.status == "done"
    }
    status = row["status"]
    report = ForgetReport(request_id=request_id, status=status)
    report.flagged = list(row["meta"].get("keep_ids", []))
    deleted = [s for s in steps if s.phase is Phase.DELETE and s.status == "done"]
    items = g.get_items(s.item_id for s in deleted)
    kinds: Counter[str] = Counter()
    reasons: set[str] = set()
    for s in deleted:
        it = items.get(s.item_id)
        if it is not None:
            kinds[it.kind.value] += 1
            report.removed_hashes.append(it.content_hash)
            report.deleted_ids.append(it.id)
        sr = report.stores.setdefault(s.store, StoreReport())
        store = mg.store_for(s.store)
        sr.deleted += 1
        sr.has_backups = bool(store and store.capabilities.has_backups)
        sr.residual_risk = store.residual_risk() if store else ""
        removed = bool(s.result.get("physically_removed"))
        comp = compacted.get(s.store)
        if not removed and comp is not None and comp.get("still_pending", 0) == 0:
            removed = True  # compaction ran and the store reports nothing left
        if removed:
            sr.removed += 1
        else:
            sr.pending += 1
            sr.notes.append(str(s.result.get("note", "")))
    since = row["updated_at"] if status.startswith("completed") else utcnow()
    for name, sr in report.stores.items():
        if sr.pending:
            reasons.add(f"{name}: {sr.pending} item(s) not yet physically removed")
        reasons.update(backup_reasons(g, row["tenant_id"], name, since, sr.has_backups))
        if sr.residual_risk:
            reasons.add(f"{name}: {sr.residual_risk}")
        sr.notes = sorted(set(n for n in sr.notes if n))
    report.deleted_by_kind = dict(kinds)
    report.pending_reasons = sorted(reasons)
    for s in steps:
        if s.phase is Phase.REDERIVE and s.status == "done":
            report.rederived.update(s.result.get("replaced", {}))
        if s.status == "done" and "secs" in s.result:
            report.timings[s.phase.value] = round(
                report.timings.get(s.phase.value, 0.0) + s.result["secs"], 4
            )
    if finalizing:
        report.status = "finalizing"
    return report


def _audit_payload(mg: MemoryGraph, row: dict[str, Any], report: ForgetReport) -> dict[str, Any]:
    """One audit record per request: ids, counts, salted hashes and timings, never content."""
    return {
        "final": True,
        "request_id": row["request_id"],
        "tenant_id": row["tenant_id"],
        "user_hash": mg.graph.hash_value(row["tenant_id"], row["user_id"]),
        "requested_by": row["requested_by"],
        "reason": row["reason"],
        "scope_type": row["scope_kind"],
        "counts_by_kind": report.deleted_by_kind,
        "counts_by_store": {
            n: {"deleted": s.deleted, "removed": s.removed, "pending": s.pending}
            for n, s in report.stores.items()
        },
        "removed_hashes": sorted(report.removed_hashes),
        "rederived": len(report.rederived),
        "flagged": len(report.flagged),
        "pending_reasons": report.pending_reasons,
        "timings": report.timings,
    }


# ----- public entry points --------------------------------------------------------------


def _plan_and_save(
    mg: MemoryGraph,
    request: ForgetRequest,
    policy: ForgetPolicy,
    resolution: Resolution | None = None,
    scope_kind: str | None = None,
) -> ForgetPlan:
    with mg.graph.engine.connect() as conn:
        prior = conn.execute(
            select(forget_requests_t.c.status).where(
                forget_requests_t.c.request_id == request.request_id
            )
        ).first()
    if prior is not None and prior[0] != "planned":
        raise PipelineError(f"request {request.request_id} is {prior[0]} and cannot be replanned")
    res = resolution or resolve(mg, request, policy)
    plan = build_plan(mg, request, res, policy, scope_kind)
    _save(mg, request, plan, policy)
    return plan


def forget(
    mg: MemoryGraph,
    request: ForgetRequest,
    *,
    policy: ForgetPolicy | None = None,
    fault: FaultHook | None = None,
    verify: bool = True,
    verify_kwargs: dict[str, Any] | None = None,
    escalate: bool = False,
    _resolution: Resolution | None = None,
    _scope_kind: str | None = None,
) -> ForgetResult:
    """Plan a request and, unless it is a dry run, execute and verify it.

    With ``escalate=True`` the request id must name a request whose verification
    failed: its scope is widened to the traced items and the request runs again.

    A dry run writes only the plan record (ids and kinds) and changes no memory. If a
    natural-language request needs confirmation, nothing is deleted and
    :class:`ConfirmationRequired` is raised; call :func:`confirm` with the chosen ids.
    """
    policy = policy or ForgetPolicy()
    if escalate:
        from forgetsafe.verify.run import escalate as _escalate

        return _escalate(mg, request.request_id, policy=policy, verify_kwargs=verify_kwargs)
    with mg.guard(request.user_id):
        plan = _plan_and_save(mg, request, policy, _resolution, _scope_kind)
        if request.dry_run:
            return ForgetResult(request.request_id, "planned", plan)
        if plan.needs_confirmation:
            raise ConfirmationRequired(
                f"request {request.request_id} needs confirmation of candidates"
            )
        executor = ForgetExecutor(mg, request.request_id, fault)
        try:
            report = executor.run()
        except BaseException:
            if executor.probes is not None:
                executor.probes.discard()
            raise
        return _finish(mg, request.request_id, plan, report, executor.probes, verify, verify_kwargs)


def _finish(
    mg: MemoryGraph,
    request_id: str,
    plan: ForgetPlan,
    report: ForgetReport,
    probes: Any,
    verify: bool,
    verify_kwargs: dict[str, Any] | None,
) -> ForgetResult:
    cert = None
    if verify:
        from forgetsafe.verify.run import verify_request

        cert = verify_request(mg, request_id, probes=probes, **(verify_kwargs or {}))
    elif probes is not None:
        probes.discard()
    return ForgetResult(request_id, _row(mg, request_id)["status"], plan, report, cert)


def confirm(
    mg: MemoryGraph,
    request_id: str,
    *,
    confirmed_item_ids: list[str] | None = None,
    policy: ForgetPolicy | None = None,
    fault: FaultHook | None = None,
    verify: bool = True,
    verify_kwargs: dict[str, Any] | None = None,
) -> ForgetResult:
    """Execute a planned request, re-planning first so it reflects the current graph."""
    row = _row(mg, request_id)
    if row["status"] == "running":
        return resume(mg, request_id, fault=fault, verify=verify, verify_kwargs=verify_kwargs)
    if row["status"] != "planned":
        raise PipelineError(f"request {request_id} is {row['status']}; it cannot be confirmed")
    meta = row["meta"]
    pol = policy or ForgetPolicy.model_validate(meta["policy"])
    base = {
        "tenant_id": row["tenant_id"],
        "user_id": row["user_id"],
        "requested_by": row["requested_by"],
        "reason": row["reason"],
        "request_id": request_id,
        "dry_run": False,
    }
    if meta.get("has_payload"):
        payload = mg.text_store.get(_payload_key(request_id))
        if payload is None:
            raise PipelineError(f"request {request_id} has no stored payload")
        request = ForgetRequest.model_validate_json(payload).model_copy(update={"dry_run": False})
        return forget(
            mg, request, policy=pol, fault=fault, verify=verify, verify_kwargs=verify_kwargs
        )
    # Re-plan from the stored seed ids: the original scope (which may name the
    # forgotten subject) was never persisted.
    seeds = list(row["seeds"])
    if confirmed_item_ids is not None:
        owned = mg.graph.get_items(confirmed_item_ids)
        seeds = [
            i
            for i in dict.fromkeys(confirmed_item_ids)
            if i in owned
            and owned[i].user_id == row["user_id"]
            and owned[i].tenant_id == row["tenant_id"]
        ]
    elif meta["plan"]["needs_confirmation"]:
        raise ConfirmationRequired(f"request {request_id} needs confirmed_item_ids")
    request = ForgetRequest.model_validate({**base, "scope": ItemScope(ids=seeds).model_dump()})
    return forget(
        mg,
        request,
        policy=pol,
        fault=fault,
        verify=verify,
        verify_kwargs=verify_kwargs,
        _resolution=Resolution(seeds=seeds),
        _scope_kind=row["scope_kind"],
    )


def resume(
    mg: MemoryGraph,
    request_id: str,
    *,
    fault: FaultHook | None = None,
    verify: bool = True,
    verify_kwargs: dict[str, Any] | None = None,
) -> ForgetResult:
    """Continue an interrupted request from its last completed step, then verify it.

    Probes cannot survive a crash, so a resumed request is verified with whatever
    could still be read; the certificate then reports content checks as incomplete.
    """
    row = _row(mg, request_id)
    if row["status"] in ("completed", "completed_pending", "verification_failed"):
        from forgetsafe.verify.run import latest_certificate

        return ForgetResult(
            request_id,
            row["status"],
            load_plan(mg, request_id),
            build_report(mg, request_id),
            latest_certificate(mg, request_id),
        )
    executor = ForgetExecutor(mg, request_id, fault)
    try:
        report = executor.run()
    except BaseException:
        if executor.probes is not None:
            executor.probes.discard()
        raise
    return _finish(
        mg, request_id, load_plan(mg, request_id), report, executor.probes, verify, verify_kwargs
    )


def cancel(mg: MemoryGraph, request_id: str) -> None:
    """Drop a request that was planned but never confirmed, removing its stored payload."""
    row = _row(mg, request_id)
    if row["status"] != "planned":
        raise PipelineError(
            f"request {request_id} is {row['status']}; only planned requests can be cancelled"
        )
    mg.text_store.delete(_payload_key(request_id))  # a no-op unless the scope kept its request
    _set_status(mg, request_id, "cancelled")


__all__ = [
    "ForgetExecutor",
    "ForgetReport",
    "ForgetResult",
    "StoreReport",
    "build_report",
    "cancel",
    "confirm",
    "forget",
    "load_plan",
    "resume",
]
