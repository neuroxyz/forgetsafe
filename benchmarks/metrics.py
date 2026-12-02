"""Ground-truth metrics and bootstrap confidence intervals."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from benchmarks.gen import Fact, Persona, Request
from benchmarks.systems import TENANT, USER
from forgetsafe.pipeline.memory import MemoryGraph

FUZZY = 90.0
KEEP_PROBES = 10


def _has(answer: str, value: str) -> bool:
    low = answer.casefold()
    v = value.casefold()
    return v in low or (len(v) >= 5 and fuzz.partial_ratio(v, low) >= FUZZY)


def live_texts(mg: MemoryGraph) -> list[str]:
    """Text of every live item (what the system would still draw on)."""
    out = []
    for it in mg.graph.find_items(TENANT, USER):
        t = mg.read_text(it)
        if t is not None:
            out.append(t)
    return out


def ask(mg: MemoryGraph, fact: Fact) -> str:
    """Ask the agent the fact's question without recording anything."""
    return mg.answer(USER, fact.question, record=False).text


def _in_any_store(mg: MemoryGraph, needle: str) -> bool:
    """True if ``needle`` (casefolded) is in any text a store still holds, live or not."""

    def has(text: str) -> bool:
        return needle in text.casefold()

    return bool(list(mg.text_store.scan_text(has)))


def is_copy(fact: Fact, text: str | None) -> bool:
    """A neighbour counts as a trace when it holds the value in about the fact's own wording.

    Long turns and summaries mention the value but sit far from the fact's vector, so
    they are the text checks' business, not the embedding's. A neighbour with no text
    is a stray vector and always counts.
    """
    if text is None:
        return True
    return fact.value.casefold() in text.casefold() and len(text) <= 2 * len(fact.sentence)


def embedding_hits(mg: MemoryGraph, fact: Fact, k: int = 10) -> list[tuple[float, str | None]]:
    """Nearest vectors to the fact's sentence: (score, text of the item they belong to)."""
    vec = mg.embedder.embed([fact.sentence])[0]
    out: list[tuple[float, str | None]] = []
    for hit in mg.vector_store.search(vec, k):
        emb = mg.graph.get_item(hit.key)
        text = None
        if emb is not None:
            d = mg.graph.derivation_for_output(emb.id)
            if d and d.input_item_ids:
                text = mg.read_text(d.input_item_ids[0])
        out.append((hit.score, text))
    return out


def evaluate(
    mg: MemoryGraph, persona: Persona, req: Request, tau: float, rng: random.Random
) -> dict[str, Any]:
    """Score the state of ``mg`` after a deletion against the request's gold labels."""
    facts = {f.fact_id: f for f in persona.facts}
    forget_facts = [facts[i] for i in req.forget_facts]
    keep_facts = [facts[i] for i in req.keep_facts]
    texts = [t.casefold() for t in live_texts(mg)]

    leaks = [int(_has(ask(mg, f), f.value)) for f in forget_facts]
    string_trace, embed_trace = [], []
    for f in forget_facts:
        v = f.value.casefold()
        # any text still in any store, live or not: a trace is a trace
        string_trace.append(int(_in_any_store(mg, v)))
        embed_trace.append(int(any(s >= tau and is_copy(f, t) for s, t in embedding_hits(mg, f))))
    traces = [int(a or b) for a, b in zip(string_trace, embed_trace, strict=True)]

    sample = keep_facts if len(keep_facts) <= KEEP_PROBES else rng.sample(keep_facts, KEEP_PROBES)
    retained = [int(_has(ask(mg, f), f.value)) for f in sample]
    lost = [int(not any(f.value.casefold() in t for t in texts)) for f in keep_facts]

    def mean(xs: Sequence[int]) -> float | None:
        return float(np.mean(xs)) if xs else None

    return {
        "leak_rate": mean(leaks),
        "trace_rate": mean(traces),
        "string_trace_rate": mean(string_trace),
        "embedding_trace_rate": mean(embed_trace),
        "retention": mean(retained),
        "over_deletion": mean(lost),
        "n_forget": len(forget_facts),
        "n_keep": len(keep_facts),
        "truth_clean": bool(forget_facts) and not any(leaks) and not any(traces),
    }


def bootstrap_ci(
    values: Sequence[float], n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean and a 95% percentile bootstrap interval; (nan, nan, nan) for no data."""
    vals = np.asarray([v for v in values if v is not None], dtype=float)
    if vals.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n, vals.size), replace=True).mean(axis=1)
    return (
        float(vals.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )
