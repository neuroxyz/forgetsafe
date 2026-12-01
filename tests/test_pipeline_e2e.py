"""Whole-pipeline checks: expected items and edges, a stable snapshot, and the rule that
every model call is recorded as lineage."""

from __future__ import annotations

import ast
import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

import forgetsafe
from forgetsafe.lineage.capture import current_derivation
from forgetsafe.lineage.graph import (
    LineageGraph,
    context_t,
    derivations_t,
    inputs_t,
    items_t,
    outputs_t,
    subjects_t,
)
from forgetsafe.lineage.model import ItemKind
from forgetsafe.pipeline.llm import Completion, Message
from forgetsafe.testing.fake_llm import FakeLLM
from forgetsafe.testing.fixtures import make_memory_graph, run_three_sessions

SNAPSHOT = Path(__file__).parent / "snapshots" / "three_sessions.json"
U = "user-1"


@pytest.fixture(autouse=True)
def _fixed_salt(monkeypatch: pytest.MonkeyPatch) -> None:
    # Salted hashes appear in the snapshot, so the salt must be stable.
    monkeypatch.setenv("FORGETSAFE_MASTER_SALT", "snapshot-salt")


def snapshot_of(graph: LineageGraph) -> dict[str, Any]:
    """Canonical, id-free description of the whole graph."""
    with graph.engine.connect() as c:
        rows = (
            c.execute(select(items_t).order_by(items_t.c.created_at, items_t.c.id)).mappings().all()
        )
        alias: dict[str, str] = {}
        counters: Counter[str] = Counter()
        for r in rows:
            counters[r["kind"]] += 1
            alias[r["id"]] = f"{r['kind']}#{counters[r['kind']]}"
        subs: dict[str, list[list[str]]] = {}
        for r in c.execute(select(subjects_t).order_by(subjects_t.c.id)).mappings():
            subs.setdefault(r["item_id"], []).append([r["type"], r["value_hash"][:12]])
        items = []
        for r in rows:
            items.append(
                {
                    "id": alias[r["id"]],
                    "origin": r["origin"],
                    "origin_ref": r["origin_ref"],
                    "session": r["session_id"],
                    "store": r["store"],
                    "status": r["status"],
                    # embeddings hash raw float bytes (not portable across CPUs) and index
                    # entries hash a random embedding id, so neither is snapshot-stable
                    "content_hash": None
                    if r["kind"] in ("embedding", "index_entry")
                    else r["content_hash"][:12],
                    "subjects": sorted(subs.get(r["id"], [])),
                }
            )
        edges: dict[str, dict[str, list[str]]] = {}
        for table, name in ((inputs_t, "inputs"), (context_t, "context"), (outputs_t, "outputs")):
            for r in c.execute(select(table)).mappings():
                edges.setdefault(r["derivation_id"], {}).setdefault(name, []).append(
                    alias[r["item_id"]]
                )
        derivations = []
        for r in c.execute(select(derivations_t)).mappings():
            e = edges.get(r["id"], {})
            derivations.append(
                {
                    "operator": r["operator"],
                    "version": r["operator_version"],
                    "model": r["model_id"],
                    "params": r["params"],
                    "inputs": sorted(e.get("inputs", [])),
                    "context": sorted(e.get("context", [])),
                    "outputs": sorted(e.get("outputs", [])),
                }
            )
    order = {a: i for i, a in enumerate(alias.values())}
    derivations.sort(key=lambda d: min(order[o] for o in d["outputs"]))
    return {"items": items, "derivations": derivations}


def test_three_session_conversation_has_expected_items_and_edges() -> None:
    mg = make_memory_graph()
    run_three_sessions(mg, U)
    items = mg.graph.find_items(mg.tenant_id, U)
    counts = Counter(i.kind for i in items)
    assert counts[ItemKind.RAW_TURN] == 6 and counts[ItemKind.TOOL_OUTPUT] == 1
    assert counts[ItemKind.DOCUMENT] == 1
    assert counts[ItemKind.FACT] == 6  # moved, love, work at, told ex, adopted, enjoy
    assert counts[ItemKind.SUMMARY] == 3 + 3  # per session + a rolling summary per session end
    assert counts[ItemKind.PROFILE] >= 3
    # facts, summaries, tool output and document are embedded; every embedding has an index entry
    indexed = counts[ItemKind.FACT] + 3 + 1 + 1
    assert counts[ItemKind.EMBEDDING] == counts[ItemKind.INDEX_ENTRY] == indexed
    first_turn = next(i for i in items if i.kind is ItemKind.RAW_TURN)
    desc = mg.graph.get_items(mg.graph.descendants([first_turn.id]))
    assert {ItemKind.FACT, ItemKind.EMBEDDING, ItemKind.SUMMARY} <= {d.kind for d in desc.values()}
    # the person tag on "my ex" reached the raw turn that mentions it
    ex = mg.graph.hash_value(mg.tenant_id, "my ex")
    assert any(t.value_hash == ex for t in first_turn.subjects)


def test_lineage_snapshot_is_stable() -> None:
    mg = make_memory_graph()
    run_three_sessions(mg, U)
    mg.add_turn(U, "s3", "assistant", "x")  # keep the snapshot independent of retrieval state
    got = snapshot_of(mg.graph)
    text = json.dumps(got, indent=1, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_SNAPSHOTS") or not SNAPSHOT.exists():
        SNAPSHOT.write_text(text)
    assert SNAPSHOT.read_text() == text, (
        "lineage changed; rerun with UPDATE_SNAPSHOTS=1 if intended"
    )


# ---- every model call must be recorded as lineage ------------------------------------


class SpyLLM(FakeLLM):
    """Fails any call made outside a recording derivation and logs what was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[str, ...]] = []

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        assert current_derivation() is not None, "model called outside graph.derive()"
        out = super().complete(messages, **params)
        self.seen.append(out.context_item_ids)
        return out


def test_every_model_call_happens_inside_a_derivation_and_is_recorded_as_context() -> None:
    spy = SpyLLM()
    mg = make_memory_graph(llm=spy)
    run_three_sessions(mg, U)
    mg.retrieve(U, "where do I live", k=3)
    ans = mg.answer(U, "what do I like", k=3)
    mg.add_turn(U, "s3", "assistant", ans.text, derived_from=[ans.audit_item_id])
    assert len(spy.seen) > 10
    with mg.graph.engine.connect() as c:
        contexts: dict[str, set[str]] = {}
        for r in c.execute(select(context_t)).mappings():
            contexts.setdefault(r["derivation_id"], set()).add(r["item_id"])
    for ids in spy.seen:
        if (
            ids
        ):  # calls that saw no stored items (NER over a not-yet-stored fact) have nothing to record
            assert any(set(ids) <= ctx for ctx in contexts.values()), (
                "prompt items missing from lineage"
            )


def test_spy_detects_a_call_outside_a_derivation() -> None:
    from forgetsafe.pipeline.llm import PromptBuilder

    with pytest.raises(AssertionError, match="outside"):
        SpyLLM().complete(PromptBuilder("summarize", "x").build())


_ALLOWED_RECEIVERS = {"d", "d2"}
_RAW_CALL_ALLOWED_FILES = {
    "pipeline/llm.py",  # the client implements complete()
    "lineage/capture.py",  # DerivationBuilder.complete wraps the raw call
    "testing/fake_llm.py",
}


def test_no_code_calls_complete_without_going_through_capture() -> None:
    root = Path(forgetsafe.__file__).parent
    through_capture = 0
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr != "complete":
                continue
            receiver = node.func.value
            name = receiver.id if isinstance(receiver, ast.Name) else ast.dump(receiver)
            if name in _ALLOWED_RECEIVERS:
                through_capture += 1
            elif rel not in _RAW_CALL_ALLOWED_FILES:
                pytest.fail(f"{rel}:{node.lineno} calls .complete() on {name!r} outside capture")
    assert (
        through_capture >= 5
    )  # extract, ner, summarize, profile, answer, ...; others are rejected above
