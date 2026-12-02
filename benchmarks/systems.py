"""Systems under comparison and the persona ingest they all start from.

B0  delete raw turns only
B1  raw turns + their direct vectors
B2  raw turns + all direct children (one hop, input lineage only)
B3  full input lineage, no context lineage, no rederivation (delete everything downstream)
FS  ForgetSafe: input + context lineage + rederivation, given the same seed items
FSN ForgetSafe with the request's native scope (exercises resolution, incl. natural language and supersede)
FSC natural-language requests only: a user accepts the candidates the system itself rates as matches

All baselines receive exactly the same seed items, so differences come from what is
deleted downstream of them, not from how the request was resolved.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.gen import Persona, Request
from forgetsafe.forget.execute import ForgetResult, confirm, forget
from forgetsafe.forget.resolve import (
    ForgetReason,
    ForgetRequest,
    ItemScope,
    NaturalLanguageScope,
    OriginScope,
    Scope,
    SessionScope,
    SubjectScope,
    SupersedeScope,
    UserScope,
)
from forgetsafe.lineage.model import ItemKind, Origin, SubjectType
from forgetsafe.pipeline.embedder import Embedder
from forgetsafe.pipeline.llm import LLM, Completion, Message
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM

TENANT = "bench"
USER = "u"
# the classifier caps candidates it judged not to match at this confidence
REJECTED_CONFIDENCE = 0.4
SYSTEMS = ["B0", "B1", "B2", "B3", "FS", "FSN", "FSC"]


def default_llm() -> LLM:
    """The offline fake, or a real endpoint when FORGETBENCH_LLM is ``model@base_url``."""
    spec = os.environ.get("FORGETBENCH_LLM")
    if not spec:
        return FakeLLM()
    from forgetsafe.pipeline.llm import OpenAICompatibleLLM

    model, _, url = spec.partition("@")
    return OpenAICompatibleLLM(
        model,
        base_url=url or "http://localhost:11434/v1",
        api_key=os.environ.get("FORGETBENCH_API_KEY", ""),
        timeout=900,
    )


class CountingLLM:
    """Wraps a model and counts calls and prompt characters (tokens are estimated as chars/4)."""

    def __init__(self, inner: LLM | None = None) -> None:
        self.inner: LLM = inner or default_llm()
        self.model_id = self.inner.model_id
        self.calls = 0
        self.chars = 0

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        self.calls += 1
        self.chars += sum(len(m.content) for m in messages)
        return self.inner.complete(messages, **params)


_EMBEDDER: Embedder | None = None


def embedder() -> Embedder:
    """The benchmark embedder: the hashed fake by default, or a real local model with FORGETBENCH_EMBEDDER=st."""
    global _EMBEDDER
    if _EMBEDDER is None:
        if os.environ.get("FORGETBENCH_EMBEDDER") == "st":
            from forgetsafe.pipeline.embedder import SentenceTransformerEmbedder

            _EMBEDDER = SentenceTransformerEmbedder()
        else:
            _EMBEDDER = FakeEmbedder()
    return _EMBEDDER


def open_persona(base: Path, llm: LLM | None = None, autosave: bool = True) -> MemoryGraph:
    """Open (or create) the stores of one persona directory."""
    base.mkdir(parents=True, exist_ok=True)
    return MemoryGraph(
        SqliteTextStore(f"sqlite:///{base / 'text.db'}"),
        NumpyVectorStore(base / "vectors.npz", autosave=autosave),
        llm or CountingLLM(),
        embedder(),
        f"sqlite:///{base / 'lineage.db'}",
        tenant_id=TENANT,
    )


def ingest(persona: Persona, base: Path) -> dict[str, Any]:
    """Run the persona's sessions through the pipeline and save the id maps."""
    mg = open_persona(base, autosave=False)
    turn_map: dict[str, str] = {}
    order: list[str] = []
    for t in persona.turns:
        if t.session_id not in order:
            order.append(t.session_id)
    for sid in order:
        for t in [x for x in persona.turns if x.session_id == sid]:
            if t.kind == "document":
                item = mg.add_document(USER, sid, t.text, t.origin_ref or "doc")
            else:
                item = mg.add_turn(USER, sid, t.role, t.text)
                if t.role == "user":
                    mg.index_item(item)  # raw turns get vectors too, so B1 has something to delete
            turn_map[t.turn_id] = item.id
        mg.end_session(USER, sid)
    mg.vector_store.flush()  # type: ignore[attr-defined]
    n_items = len(mg.graph.find_items(TENANT, include_tombstoned=True))
    size = (base / "lineage.db").stat().st_size
    info = {
        "turn_map": turn_map,
        "items": n_items,
        "lineage_bytes_per_item": size / max(n_items, 1),
    }
    (base / "map.json").write_text(json.dumps(info))
    return info


def fact_item_id(mg: MemoryGraph, sentence: str) -> str | None:
    """Find the live fact item whose text is ``sentence`` (benchmark-side lookup, by content)."""
    want = sentence.rstrip(".")
    for it in mg.graph.find_items(TENANT, USER, kinds=[ItemKind.FACT]):
        if mg.read_text(it) == want:
            return it.id
    return None


def native_scope(
    mg: MemoryGraph, persona: Persona, req: Request, turn_map: dict[str, str]
) -> Scope | None:
    """The request's own scope type, as a ForgetSafe scope (None if it cannot be built)."""
    a = req.scope_args
    if req.scope == "item":
        return ItemScope(ids=[turn_map[t] for t in req.forget_turns])
    if req.scope == "session":
        return SessionScope(session_ids=[a["session_id"]])
    if req.scope == "subject":
        return SubjectScope(type=SubjectType(a["type"]), value=a["value"])
    if req.scope == "natural_language":
        return NaturalLanguageScope(text=a["text"])
    if req.scope == "origin":
        return OriginScope(origin=Origin(a["origin"]), origin_ref=a["origin_ref"])
    if req.scope == "user":
        return UserScope()
    if req.scope == "supersede":
        fact = next(f for f in persona.facts if f.fact_id == a["old_fact"])
        item = fact_item_id(mg, fact.sentence)
        return SupersedeScope(old_fact_id=item, new_text=a["new_text"]) if item else None
    return None


def _purge(mg: MemoryGraph, ids: set[str]) -> int:
    """Delete the ids from their stores and tombstone them (no rederivation, no verification)."""
    mg.graph.tombstone(sorted(ids), "baseline")
    n = 0
    for it in mg.graph.get_items(ids).values():
        store = mg.store_for(it.store)
        if store is not None:
            store.delete(it.store_key)
            n += 1
    return n


def _one_hop_children(mg: MemoryGraph, seeds: set[str]) -> set[str]:
    out: set[str] = set()
    for s in seeds:
        out |= mg.graph.descendants([s], include_context=False) & _direct(mg, s)
    return out


def _direct(mg: MemoryGraph, item_id: str) -> set[str]:
    """Outputs of derivations that list ``item_id`` as an input (exactly one hop)."""
    from sqlalchemy import select

    from forgetsafe.lineage.graph import inputs_t, outputs_t

    with mg.graph.engine.connect() as c:
        rows = c.execute(
            select(outputs_t.c.item_id)
            .join(inputs_t, inputs_t.c.derivation_id == outputs_t.c.derivation_id)
            .where(inputs_t.c.item_id == item_id)
        )
        return {r[0] for r in rows}


@dataclass
class Outcome:
    """What a system did for one request."""

    result: ForgetResult | None = None
    deleted: int = 0
    notes: list[str] = field(default_factory=list)


def baseline(mode: str) -> Callable[[MemoryGraph, set[str]], Outcome]:
    """Build the deletion function of baseline ``mode`` (B0..B3)."""

    def run(mg: MemoryGraph, seeds: set[str]) -> Outcome:
        ids = set(seeds)
        if mode == "B1":
            ids |= {
                c
                for c in _one_hop_children(mg, seeds)
                if _kind(mg, c) in (ItemKind.EMBEDDING, ItemKind.INDEX_ENTRY)
            }
            ids |= _index_entries(mg, ids)
        elif mode == "B2":
            kids = _one_hop_children(mg, seeds)
            ids |= kids | _index_entries(mg, kids)
        elif mode == "B3":
            ids |= mg.graph.descendants(seeds, include_context=False)
        return Outcome(deleted=_purge(mg, ids))

    return run


def _kind(mg: MemoryGraph, item_id: str) -> ItemKind:
    it = mg.graph.get_item(item_id)
    assert it is not None
    return it.kind


def _index_entries(mg: MemoryGraph, ids: set[str]) -> set[str]:
    out: set[str] = set()
    for i in ids:
        if _kind(mg, i) is ItemKind.EMBEDDING:
            out |= {c for c in _direct(mg, i) if _kind(mg, c) is ItemKind.INDEX_ENTRY}
    return out


def forgetsafe(
    mg: MemoryGraph, scope: Scope, verify_kwargs: dict[str, Any] | None = None
) -> Outcome:
    """Run ForgetSafe on ``scope`` with verification."""
    res = forget(
        mg,
        ForgetRequest(
            tenant_id=TENANT,
            user_id=USER,
            scope=scope,
            reason=ForgetReason.OTHER,
            requested_by="bench",
            dry_run=False,
        ),
        verify_kwargs=verify_kwargs,
    )
    return Outcome(
        result=res, deleted=sum((res.report.deleted_by_kind if res.report else {}).values())
    )


def forgetsafe_confirmed(
    mg: MemoryGraph,
    scope: Scope,
    gold_turns: set[str],
    verify_kwargs: dict[str, Any] | None = None,
) -> tuple[Outcome, dict[str, float]]:
    """Plan a natural-language request, accept the candidates rated as matches, then run it.

    Returns the outcome and how well the proposed candidates match the gold turns.
    """
    request = ForgetRequest(
        tenant_id=TENANT,
        user_id=USER,
        scope=scope,
        reason=ForgetReason.OTHER,
        requested_by="bench",
        dry_run=True,
    )
    plan = forget(mg, request).plan
    ids = [c["item_id"] for c in plan.candidates if c["confidence"] > REJECTED_CONFIDENCE]
    turns: set[str] = set()
    for item in mg.graph.get_items(ids).values():
        sources = {item.id} | mg.graph.ancestors([item.id], include_context=False)
        turns |= {i for i, x in mg.graph.get_items(sources).items() if x.kind is ItemKind.RAW_TURN}
    hit = len(turns & gold_turns)
    stats = {
        "cand_precision": hit / len(turns) if turns else 0.0,
        "cand_recall": hit / len(gold_turns) if gold_turns else 1.0,
        "asked_confirmation": float(plan.needs_confirmation),
    }
    if not ids:
        return Outcome(result=None, deleted=0), stats
    res = confirm(mg, request.request_id, confirmed_item_ids=ids, verify_kwargs=verify_kwargs)
    return Outcome(
        result=res, deleted=sum((res.report.deleted_by_kind if res.report else {}).values())
    ), stats


def copy_persona(src: Path, dst: Path) -> None:
    """Copy a persona directory so each (request, system) run starts from the same state."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
