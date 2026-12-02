"""Content verification: look for traces of forgotten material in what remains."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rapidfuzz import fuzz

from forgetsafe.stores.base import Store
from forgetsafe.verify.probes import ProbeSet, Span, norm

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

FUZZY_RATIO = 90.0
# shorter spans collide with near-identical unrelated sentences at ratio 90+
FUZZY_MIN_LEN = 24
_FUZZY_TYPES = {"phrase", "entity", "address"}
# a vector this close to forgotten text is a copy even without matching wording
NEAR_DUPLICATE = 0.97


@dataclass(frozen=True)
class Trace:
    """A suspected surviving trace. Holds locations and a span *type*, never the span."""

    item_id: str | None
    store: str
    store_key: str
    span_type: str


@dataclass
class ContentResult:
    """Outcome of the content checks."""

    performed: bool
    reason: str = ""
    probes: int = 0
    embeddings_checked: int = 0
    stores_scanned: list[str] = field(default_factory=list)
    traces: list[Trace] = field(default_factory=list)


def _match_types(text: str, spans: list[Span]) -> list[str]:
    low, words = text.casefold(), norm(text)
    found: list[str] = []
    for sp in spans:
        if sp.type == "phrase":
            hit = norm(sp.text) in words
        else:
            hit = sp.text.casefold() in low
        if not hit and sp.type in _FUZZY_TYPES and len(sp.text) >= FUZZY_MIN_LEN:
            hit = fuzz.partial_ratio(sp.text.casefold(), low) >= FUZZY_RATIO
        if hit and sp.type not in found:
            found.append(sp.type)
    return found


def _hit_text(mg: MemoryGraph, item_id: str) -> str | None:
    item = mg.graph.get_item(item_id)
    if item is None:
        return None
    text = mg.read_text(item)
    if text is not None:
        return text
    d = mg.graph.derivation_for_output(item_id)
    parts = [mg.read_text(i) for i in (d.input_item_ids if d else [])]
    return " ".join(p for p in parts if p) or None


def _corroborated(mg: MemoryGraph, owner: str | None, score: float, spans: list[Span]) -> bool:
    """Whether an embedding hit on a live, known item is backed by wording or is a copy.

    Unknown vectors and vectors of tombstoned items are always suspect; a live item
    only counts when its text shares a span with the forgotten material.
    """
    if owner is None or mg.graph.is_tombstoned(owner) or score >= NEAR_DUPLICATE:
        return True
    text = _hit_text(mg, owner)
    return text is None or bool(_match_types(text, spans))


def _scan_store(
    mg: MemoryGraph,
    name: str,
    store: Store,
    spans: list[Span],
    removed_hashes: set[str],
    tenant_id: str,
) -> list[Trace]:
    last: list[str] = []

    def predicate(text: str) -> bool:
        last.clear()
        if removed_hashes and mg.graph.hash_value(tenant_id, text) in removed_hashes:
            last.append("exact_copy")
        last.extend(t for t in _match_types(text, spans) if t not in last)
        return bool(last)

    traces: list[Trace] = []
    # scan_text yields a key right after the predicate accepted its text, so `last`
    # still describes that text when the key arrives.
    for key in store.scan_text(predicate):
        item_id = mg.graph.item_for_key(name, key)
        # Identical wording in a live item the graph knows is a legitimate repeat (the
        # user said it twice); an exact copy only counts if nothing accounts for it.
        known_live = item_id is not None and not mg.graph.is_tombstoned(item_id)
        traces += [
            Trace(item_id, name, key, t) for t in last if not (t == "exact_copy" and known_live)
        ]
    return traces


def scan_stores(
    mg: MemoryGraph,
    probes: ProbeSet | None,
    removed_hashes: set[str],
    tenant_id: str,
) -> tuple[list[Trace], list[str]]:
    """Scan every registered store's text for spans and exact copies of removed items."""
    traces: list[Trace] = []
    spans = probes.spans if probes is not None else []
    for name, store in mg.stores().items():
        traces += _scan_store(mg, name, store, spans, removed_hashes, tenant_id)
    return traces, list(mg.stores())


def check_content(
    mg: MemoryGraph,
    probes: ProbeSet | None,
    removed_hashes: set[str],
    tenant_id: str,
    *,
    sim_threshold: float = 0.92,
    exempt_vector_keys: set[str] | None = None,
) -> ContentResult:
    """Search remaining stores for spans, exact copies and near-duplicate embeddings.

    ``exempt_vector_keys`` are embeddings of rederived replacements: similar to what
    they replace by design, and checked by the text and structural checks instead.

    Without probes (never persisted, so lost after an interruption) only exact copies
    of the removed items can be searched, and the result says content verification
    was not fully performed.
    """
    traces, scanned = scan_stores(mg, probes, removed_hashes, tenant_id)
    result = ContentResult(performed=probes is not None and probes.complete, stores_scanned=scanned)
    if probes is None:
        result.reason = (
            "probes are never persisted; only exact copies of removed items were searched"
        )
    elif not probes.complete:
        parts = []
        if probes.unavailable:
            parts.append(f"{probes.unavailable} item(s) could not be read for probing")
        if probes.tagging_failures:
            parts.append(f"model tagging failed for {probes.tagging_failures} item(s)")
        result.reason = "; ".join(parts)
    if probes is not None:
        result.probes = len(probes.spans) + len(probes.vectors)
        for _item_id, vec in probes.vectors:
            for name, store in mg.stores().items():
                search = getattr(store, "search", None)
                if search is None:
                    continue
                result.embeddings_checked += 1
                for hit in search(vec, 5):
                    if (
                        hit.score >= sim_threshold
                        and hit.key not in probes.whitelist
                        and hit.key not in (exempt_vector_keys or set())
                    ):
                        owner = mg.graph.item_for_key(name, hit.key)
                        if _corroborated(mg, owner or hit.key, hit.score, probes.spans):
                            traces.append(Trace(owner, name, hit.key, "embedding"))
    seen: set[tuple[str | None, str, str, str]] = set()
    for t in traces:
        k = (t.item_id, t.store, t.store_key, t.span_type)
        if k not in seen:
            seen.add(k)
            result.traces.append(t)
    return result
