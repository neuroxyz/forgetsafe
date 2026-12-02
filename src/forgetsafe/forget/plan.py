"""Build a forget plan: closure, classification, actions, cost and store capabilities."""

from __future__ import annotations

import hashlib
from collections import Counter
from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from forgetsafe.forget.resolve import Candidate, ForgetRequest, Redaction, Resolution
from forgetsafe.lineage.graph import ClassificationResult, DescendantClass
from forgetsafe.lineage.model import ItemKind, Operator

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

EPHEMERAL_STORE = "ephemeral"
PLUMBING_KINDS = (ItemKind.EMBEDDING, ItemKind.INDEX_ENTRY, ItemKind.CACHE_ENTRY)
REDERIVABLE = (Operator.EXTRACT_FACTS, Operator.SUMMARIZE, Operator.UPDATE_PROFILE)


class Action(str, Enum):
    """What happens to an affected item."""

    DELETE = "delete"
    REDERIVE = "rederive"
    KEEP_AND_FLAG = "keep_and_flag"


class Phase(str, Enum):
    """Execution phases, in order."""

    REDACT = "redact"
    TOMBSTONE = "tombstone"
    DELETE = "delete"
    REDERIVE = "rederive"
    REEMBED = "reembed"
    COMPACT = "compact"
    REPLACE = "replace"
    FINALIZE = "finalize"


PHASE_ORDER = list(Phase)


class ForgetPolicy(BaseModel):
    """Tunable behaviour; defaults delete raw material and rederive derived text."""

    model_config = ConfigDict(extra="forbid")

    actions: dict[ItemKind, Action] = Field(
        default_factory=lambda: {
            ItemKind.FACT: Action.REDERIVE,
            ItemKind.SUMMARY: Action.REDERIVE,
            ItemKind.PROFILE: Action.REDERIVE,
        }
    )
    default_action: Action = Action.DELETE
    nl_confidence_threshold: float = 0.85
    nl_min_confidence: float = 0.3
    nl_min_similarity: float = 0.35
    nl_search_k: int = 20
    supersede_restatements: bool = True
    avg_tokens_per_item: int = 120

    def action_for(self, kind: ItemKind) -> Action:
        """Return the configured action for an item kind."""
        return self.actions.get(kind, self.default_action)


class PlanStep(BaseModel):
    """One persisted unit of work. ``item_id`` is an item id, a derivation id or ``-``."""

    idx: int
    phase: Phase
    action: str
    item_id: str
    kind: str
    store: str
    status: str = "pending"
    result: dict[str, Any] = Field(default_factory=dict)


class StoreInfo(BaseModel):
    """A store the plan touches and what it can guarantee."""

    name: str
    supports_hard_delete: bool | None
    requires_compaction: bool | None
    has_backups: bool | None
    items: int
    registered: bool = True


class CostEstimate(BaseModel):
    """Rough cost of rederivation."""

    llm_calls: int = 0
    est_tokens: int = 0
    embeddings: int = 0


class PlannedItem(BaseModel):
    """An affected item: ids and kinds only, never content."""

    item_id: str
    kind: str
    store: str
    action: Action
    classification: str | None = None  # None for seeds


class ForgetPlan(BaseModel):
    """What a forget request will do."""

    request_id: str
    tenant_id: str
    user_id: str
    scope_kind: str
    seeds: list[str]
    items: list[PlannedItem]
    steps: list[PlanStep]
    tombstone_ids: list[str]
    stores: list[StoreInfo]
    cost: CostEstimate
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    needs_confirmation: bool = False
    redactions: list[dict[str, str]] = Field(default_factory=list)
    unmatched: int = 0

    def counts(self) -> dict[str, dict[str, int]]:
        """Return ``{action: {kind: count}}``."""
        out: dict[str, Counter[str]] = {}
        for it in self.items:
            out.setdefault(it.action.value, Counter())[it.kind] += 1
        return {a: dict(c) for a, c in out.items()}

    def summary(self) -> str:
        """Human-readable diff with ids and kinds only."""
        lines = [
            f"Forget plan {self.request_id} (scope: {self.scope_kind})",
            f"  seeds: {len(self.seeds)}   affected items: {len(self.items)}",
        ]
        for action, kinds in sorted(self.counts().items()):
            lines.append(f"  {action}: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
        if self.redactions:
            lines.append(f"  redact: {len(self.redactions)} source sentence(s)")
        lines.append(
            f"  estimated cost: {self.cost.llm_calls} LLM calls, ~{self.cost.est_tokens} tokens, "
            f"{self.cost.embeddings} embeddings"
        )
        for s in self.stores:
            notes = []
            if s.requires_compaction:
                notes.append("needs compaction")
            if s.has_backups:
                notes.append("has backups")
            if not s.registered:
                notes.append("NOT REGISTERED: removal cannot be guaranteed")
            elif s.supports_hard_delete is False:
                notes.append("no hard delete")
            lines.append(
                f"  store {s.name}: {s.items} item(s)" + (f" [{'; '.join(notes)}]" if notes else "")
            )
        if self.needs_confirmation:
            lines.append(f"  CONFIRMATION REQUIRED for {len(self.candidates)} candidate(s):")
        for c in self.candidates:
            lines.append(
                f"    {c['item_id']} {c['kind']} confidence={c['confidence']} via {c['method']}"
            )
        lines.append("  items:")
        for it in self.items:
            tag = it.classification or "seed"
            lines.append(f"    {it.action.value:13} {it.kind:12} {it.item_id} ({tag}) [{it.store}]")
        return "\n".join(lines)


def derived_id(request_id: str, key: str, index: int) -> str:
    """Deterministic ULID-shaped id, so a repeated rederivation finds its own output."""
    value = int.from_bytes(
        hashlib.sha256(f"{request_id}|{key}|{index}".encode()).digest()[:16], "big"
    )
    value &= (1 << 128) - 1  # 128 bits -> 26 base32 chars, the first being 0-7 like a ULID
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    chars = []
    for _ in range(26):
        chars.append(alphabet[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def build_plan(
    mg: MemoryGraph,
    request: ForgetRequest,
    res: Resolution,
    policy: ForgetPolicy,
    scope_kind: str | None = None,
) -> ForgetPlan:
    """Plan the deletion of ``res.seeds`` and everything derived from them."""
    g = mg.graph
    cls: ClassificationResult = g.classify_descendants(res.seeds)
    ids = list(dict.fromkeys(res.seeds + list(cls.order)))
    items = g.get_items(ids)
    retired = g.marked("retired", ids)

    action: dict[str, Action] = {}
    planned: list[PlannedItem] = []
    for item_id in res.seeds:
        if item_id in items:
            action[item_id] = Action.DELETE
    for item_id in cls.order:
        it = items[item_id]
        c = cls.items[item_id]
        d = g.get_derivation(c.derivation_id)
        if it.kind in PLUMBING_KINDS or c.classification is DescendantClass.FULLY_TAINTED:
            a = Action.DELETE
        else:
            a = policy.action_for(it.kind)
            if a is Action.REDERIVE and (
                d is None
                or d.operator not in REDERIVABLE
                or item_id in retired
                or not c.clean_inputs
            ):
                a = Action.DELETE  # cannot be regenerated from clean material
        action[item_id] = a
    for item_id in ids:
        if item_id not in items:
            continue
        it = items[item_id]
        planned.append(
            PlannedItem(
                item_id=item_id,
                kind=it.kind.value,
                store=it.store,
                action=action[item_id],
                classification=cls.items[item_id].classification.value
                if item_id in cls.items
                else None,
            )
        )

    steps: list[PlanStep] = []

    def add(phase: Phase, act: str, item_id: str, kind: str, store: str, **result: Any) -> None:
        steps.append(
            PlanStep(
                idx=len(steps),
                phase=phase,
                action=act,
                item_id=item_id,
                kind=kind,
                store=store,
                result=result,
            )
        )

    for r in res.redactions:
        add(Phase.REDACT, "redact", r.source_id, "raw_turn", mg.text_store.name, fact_id=r.fact_id)
    tombstone_ids = [i for i in ids if i in action and action[i] is not Action.KEEP_AND_FLAG]
    add(Phase.TOMBSTONE, "tombstone", "-", "-", "-", count=len(tombstone_ids))
    for p in planned:
        if p.action is not Action.KEEP_AND_FLAG:
            add(Phase.DELETE, "delete", p.item_id, p.kind, p.store)
    groups: dict[str, list[str]] = {}
    for item_id in cls.order:
        if action[item_id] is Action.REDERIVE:
            groups.setdefault(cls.items[item_id].derivation_id, []).append(item_id)
    # order groups by the topological position of their first output
    pos = {i: n for n, i in enumerate(cls.order)}
    for did, outs in sorted(groups.items(), key=lambda kv: min(pos[o] for o in kv[1])):
        add(
            Phase.REDERIVE,
            "rederive",
            did,
            items[outs[0]].kind.value,
            mg.text_store.name,
            outputs=outs,
        )
    reembed = [
        i
        for i in ids
        if i in items
        and items[i].kind in mg.index_kinds
        and action.get(i) in (Action.REDERIVE, Action.KEEP_AND_FLAG)
    ]
    for i in reembed:
        add(Phase.REEMBED, "reembed", i, items[i].kind.value, mg.vector_store.name)

    store_items = Counter(p.store for p in planned if p.action is not Action.KEEP_AND_FLAG)
    infos: list[StoreInfo] = []
    for name, n in sorted(store_items.items()):
        store = mg.store_for(name)
        if store is None:
            infos.append(
                StoreInfo(
                    name=name,
                    supports_hard_delete=None if name != EPHEMERAL_STORE else True,
                    requires_compaction=None if name != EPHEMERAL_STORE else False,
                    has_backups=None if name != EPHEMERAL_STORE else False,
                    items=n,
                    registered=name == EPHEMERAL_STORE,
                )
            )
        else:
            caps = store.capabilities
            infos.append(
                StoreInfo(
                    name=name,
                    supports_hard_delete=caps.supports_hard_delete,
                    requires_compaction=caps.requires_compaction,
                    has_backups=caps.has_backups,
                    items=n,
                )
            )
    for info in infos:
        if info.requires_compaction:
            add(Phase.COMPACT, "compact", "-", "-", info.name)
    if res.new_text is not None:
        add(Phase.REPLACE, "replace", "-", "raw_turn", mg.text_store.name)
    add(Phase.FINALIZE, "finalize", "-", "-", "-")

    cost = CostEstimate(embeddings=len(reembed))
    for did, outs in groups.items():
        d = g.get_derivation(did)
        assert d is not None
        n_in = len(cls.items[outs[0]].clean_inputs) + len(cls.items[outs[0]].contaminated_inputs)
        calls = 1 + (1 + len(outs) if d.operator is Operator.EXTRACT_FACTS else 0)
        cost.llm_calls += calls
        cost.est_tokens += calls * (200 + max(1, n_in) * policy.avg_tokens_per_item)

    return ForgetPlan(
        request_id=request.request_id,
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        scope_kind=scope_kind or request.scope.kind,
        seeds=list(res.seeds),
        items=planned,
        steps=steps,
        tombstone_ids=tombstone_ids,
        stores=infos,
        cost=cost,
        candidates=[
            {
                "item_id": c.item_id,
                "kind": c.kind.value,
                "confidence": c.confidence,
                "method": c.method,
            }
            for c in res.candidates
        ],
        needs_confirmation=res.needs_confirmation,
        redactions=[{"source_id": r.source_id, "fact_id": r.fact_id} for r in res.redactions],
        unmatched=res.unmatched,
    )


__all__ = [
    "Action",
    "Candidate",
    "CostEstimate",
    "ForgetPlan",
    "ForgetPolicy",
    "Phase",
    "PlanStep",
    "Redaction",
    "StoreInfo",
    "build_plan",
    "derived_id",
]
