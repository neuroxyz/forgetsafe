"""Rerun the original operator on clean inputs only, with a context that excludes the forget set."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from forgetsafe.forget.plan import derived_id
from forgetsafe.lineage.model import Derivation, ItemKind, ItemStatus, Operator
from forgetsafe.pipeline import extractor, profile, summarizer

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

CURRENT_VERSIONS: dict[Operator, str] = {
    Operator.EXTRACT_FACTS: extractor.EXTRACT_VERSION,
    Operator.SUMMARIZE: summarizer.SUMMARY_VERSION,
    Operator.UPDATE_PROFILE: profile.PROFILE_VERSION,
}


@dataclass
class RederiveOutcome:
    """Which old outputs were replaced by which new items."""

    replaced: dict[str, str] = field(default_factory=dict)
    note: str = ""


def _clean(
    mg: MemoryGraph, ids: Iterable[str], tombstoned: set[str], replacements: dict[str, str]
) -> list[str]:
    """Map ids to their replacement, drop forgotten ones that have none, keep unaffected ones."""
    out: list[str] = []
    for i in ids:
        j = replacements.get(i)
        if j is None:
            if i in tombstoned:
                continue
            j = i
        if mg.graph.get_item(j) is not None and not mg.graph.is_tombstoned(j):
            out.append(j)
    return list(dict.fromkeys(out))


def rederive_derivation(
    mg: MemoryGraph,
    request_id: str,
    old: Derivation,
    *,
    tombstoned: set[str],
    replacements: dict[str, str],
) -> RederiveOutcome:
    """Regenerate the outputs of ``old`` from its remaining inputs.

    Output ids are derived from the request and the old derivation, so repeating the
    step after a crash finds what it already wrote. If the operator's version has
    changed the current version is used and the change is recorded in the params.
    No clean inputs left means nothing is created (the old outputs stay deleted).
    """
    g = mg.graph
    new_ids = [derived_id(request_id, old.id, j) for j in range(len(old.output_item_ids))]
    existing = g.get_items(new_ids)
    if existing:
        return RederiveOutcome(
            {old.output_item_ids[j]: nid for j, nid in enumerate(new_ids) if nid in existing},
            "already rederived",
        )
    extra: dict[str, object] = {"rederived_of": old.id, "forget_request": request_id}
    current = CURRENT_VERSIONS.get(old.operator)
    if current is not None and current != old.operator_version:
        extra["prior_operator_version"] = old.operator_version
    inputs = _clean(mg, old.input_item_ids, tombstoned, replacements)
    context = _clean(
        mg,
        [c for c in old.context_item_ids if c not in old.input_item_ids],
        tombstoned,
        replacements,
    )
    old_first = g.get_item(old.output_item_ids[0])
    if not inputs or old_first is None:
        return RederiveOutcome(note="no clean inputs remain")

    new_items = []
    if old.operator is Operator.EXTRACT_FACTS:
        new_items = extractor._extract_one(
            mg,
            inputs[0],
            context,
            fact_ids=new_ids,
            index=False,
            status=ItemStatus.REDERIVED,
            extra_params=extra,
        )
    elif old.operator is Operator.SUMMARIZE:
        # Keep the original input order: a dict from get_items follows primary-key order,
        # and replacement ids are hash-derived, so the summary text would vary run to run.
        loaded = g.get_items(inputs)
        sources = [loaded[i] for i in inputs if i in loaded and mg.read_text(loaded[i]) is not None]
        if not sources:
            return RederiveOutcome(note="no readable inputs remain")
        ctx_items = g.get_items(context)
        injected = [ctx_items[i] for i in context if i in ctx_items]
        new_items = [
            summarizer._run(
                mg,
                sources,
                injected,
                scope=str(old.params.get("scope", summarizer.SESSION_SUMMARY)),
                user_id=old_first.user_id,
                session_id=old_first.session_id,
                item_id=new_ids[0],
                status=ItemStatus.REDERIVED,
                extra_params=extra,
            )
        ]
    elif old.operator is Operator.UPDATE_PROFILE:
        item = profile.rederive_field(
            mg,
            old_first.user_id,
            str(old.params["field"]),
            [i for i in inputs if (x := g.get_item(i)) is not None and x.kind is ItemKind.FACT],
            item_id=new_ids[0],
            extra_params=extra,
        )
        new_items = [item] if item is not None else []
    else:
        return RederiveOutcome(note="operator cannot be rederived")

    note = "operator version changed" if "prior_operator_version" in extra else ""
    # Replacement is by position, so a rerun that yields fewer items drops the extras.
    return RederiveOutcome(
        {
            old.output_item_ids[j]: it.id
            for j, it in enumerate(new_items)
            if j < len(old.output_item_ids)
        },
        note,
    )
