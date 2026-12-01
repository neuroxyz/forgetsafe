"""Shared helpers for engine and verification tests."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select

from forgetsafe.lineage.graph import metadata
from forgetsafe.lineage.model import ItemKind
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.testing.fixtures import make_memory_graph

U = "user-1"
SECRET = "Zebramark"  # capitalised so the fake NER tags it, unique so scans are unambiguous


def planted(llm: Any = None) -> tuple[MemoryGraph, dict[str, str]]:
    """Three sessions, one of them mentioning SECRET next to two harmless facts.

    s1: t_secret (states SECRET), t_tea, t_chess  -> facts f_secret, f_tea, f_chess
    s2: t_walk                                     -> fact f_walk, plus a profile
    The s1 summary mixes all of s1; the s2 summary has the profile injected.
    """
    mg = make_memory_graph(llm=llm)
    ids: dict[str, str] = {}
    for key, text in (
        ("t_secret", f"I adore {SECRET} the pet."),
        ("t_tea", "I like green tea."),
        ("t_chess", "I play chess weekly."),
    ):
        ids[key] = mg.add_turn(U, "s1", "user", text).id
    mg.end_session(U, "s1")
    ids["t_walk"] = mg.add_turn(U, "s2", "user", "I walk every morning.").id
    mg.end_session(U, "s2")
    facts = mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])
    for f in facts:
        text = mg.read_text(f) or ""
        for key, needle in (
            ("f_secret", SECRET),
            ("f_tea", "tea"),
            ("f_chess", "chess"),
            ("f_walk", "walk"),
        ):
            if needle in text:
                ids[key] = f.id
    return mg, ids


def db_dump(mg: MemoryGraph) -> str:
    """Every row of every graph table as text, for scanning."""
    parts: list[str] = []
    with mg.graph.engine.connect() as c:
        for table in metadata.sorted_tables:
            for row in c.execute(select(table)).mappings():
                parts.append(json.dumps({k: str(v) for k, v in row.items()}))
    return "\n".join(parts)


def text_keys_containing(mg: MemoryGraph, needle: str) -> list[str]:
    """Keys in the text store whose text contains ``needle``."""
    return list(mg.text_store.scan_text(lambda t: needle in t))


def live_texts(mg: MemoryGraph) -> list[str]:
    """Text of every live item, for leak checks over derived data too."""
    out = []
    for it in mg.graph.find_items(mg.tenant_id):
        t = mg.read_text(it)
        if t is not None:
            out.append(t)
    return out


def canon(mg: MemoryGraph) -> dict[str, Any]:
    """Id-free description of the observable state, to compare runs."""
    live = []
    for it in mg.graph.find_items(mg.tenant_id):
        ref = it.origin_ref or ""
        if ref.startswith("supersede:"):
            ref = "supersede"  # the request id inside it differs between runs
        live.append(
            (
                it.kind.value,
                ref,
                it.session_id or "",
                mg.read_text(it) or "",
                it.status.value,
            )
        )
    gone: dict[str, int] = {}
    for it in mg.graph.find_items(mg.tenant_id, include_tombstoned=True):
        if mg.graph.is_tombstoned(it.id):
            gone[it.kind.value] = gone.get(it.kind.value, 0) + 1
    vec = getattr(mg.vector_store, "_vectors", {})
    return {
        "live": sorted(live),
        "tombstoned": gone,
        "text_keys": len(list(mg.text_store.scan_text(lambda t: True))),
        "vectors": len(vec),
    }
