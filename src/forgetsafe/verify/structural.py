"""Structural verification: every affected item is tombstoned, gone from its store, or rederived cleanly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from forgetsafe.forget.execute import ForgetReport
from forgetsafe.forget.plan import EPHEMERAL_STORE, Action, ForgetPlan

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph


@dataclass
class StructuralResult:
    """Outcome of the structural checks (ids and reasons only)."""

    passed: bool
    checked: int
    failures: list[dict[str, str]] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    unproven: list[str] = field(default_factory=list)


def check_structural(mg: MemoryGraph, plan: ForgetPlan, report: ForgetReport) -> StructuralResult:
    """Check the closure against the graph and the stores.

    * every deleted or rederived item is tombstoned and not retrievable from its store;
    * every replacement has no forgotten item anywhere in its ancestry (inputs or context);
    * stores that cannot yet prove physical removal, and kept items, are listed, not hidden.
    """
    g = mg.graph
    forgotten = set(plan.tombstone_ids) | set(plan.seeds)
    items = g.get_items(i.item_id for i in plan.items)
    result = StructuralResult(passed=True, checked=0)
    for pi in plan.items:
        if pi.action is Action.KEEP_AND_FLAG:
            result.unproven.append(f"{pi.kind} {pi.item_id} kept and flagged by policy")
            continue
        result.checked += 1
        item = items.get(pi.item_id)
        if item is None:
            result.failures.append({"item_id": pi.item_id, "reason": "item missing from graph"})
            continue
        if not g.is_tombstoned(item.id):
            result.failures.append({"item_id": item.id, "reason": "not tombstoned"})
        if item.store != EPHEMERAL_STORE:
            store = mg.store_for(item.store)
            if store is None:
                result.unproven.append(
                    f"store {item.store} is not registered; cannot confirm removal"
                )
            elif store.exists(item.store_key):
                result.failures.append(
                    {"item_id": item.id, "reason": f"still retrievable from store {item.store}"}
                )
        new_id = report.rederived.get(item.id)
        if pi.action is Action.REDERIVE and new_id is not None:
            tainted = g.ancestors([new_id]) & forgotten
            if tainted:
                result.failures.append(
                    {
                        "item_id": new_id,
                        "reason": f"rederived item still depends on {len(tainted)} forgotten item(s)",
                    }
                )
            if g.is_tombstoned(new_id):
                result.failures.append({"item_id": new_id, "reason": "replacement is tombstoned"})
    result.unproven = sorted(set(result.unproven))
    result.pending = list(report.pending_reasons)
    result.passed = not result.failures
    return result
