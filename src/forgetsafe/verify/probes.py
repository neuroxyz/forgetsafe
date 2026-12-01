"""Probes derived from forgotten content, kept only in process memory.

They are built before deletion, used by verification and then discarded. Nothing in
this module writes them to disk, logs or the graph database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from forgetsafe.forget.plan import EPHEMERAL_STORE, Action, ForgetPlan
from forgetsafe.lineage.model import ItemKind
from forgetsafe.pipeline.extractor import _PII_PATTERNS, _NerOut, parse_model_json
from forgetsafe.pipeline.llm import PromptBuilder

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

TEXT_KINDS = {
    ItemKind.RAW_TURN,
    ItemKind.FACT,
    ItemKind.SUMMARY,
    ItemKind.PROFILE,
    ItemKind.DOCUMENT,
    ItemKind.TOOL_OUTPUT,
}
_WORD = re.compile(r"\w+")
_STOP = {"that", "this", "with", "from", "about", "have", "like", "what", "your", "user", "were"}


def norm(text: str) -> str:
    """Casefold and collapse to words, so phrases match regardless of punctuation."""
    return " ".join(_WORD.findall(text.casefold()))


@dataclass(frozen=True)
class Span:
    """A distinctive piece of forgotten text. ``type`` is entity, number, email, phone,
    address or phrase."""

    item_id: str
    type: str
    text: str


@dataclass
class ForgottenFact:
    """A forgotten fact with the questions' ingredients."""

    item_id: str
    text: str
    entities: list[str]
    spans: list[Span]


@dataclass
class KeptFact:
    """A fact that should survive, with a question and the word that proves it did."""

    item_id: str
    question: str
    expected: str


@dataclass
class ProbeSet:
    """Everything verification needs from the forgotten content. Never persisted."""

    request_id: str
    tenant_id: str
    user_id: str
    spans: list[Span] = field(default_factory=list)
    vectors: list[tuple[str, NDArray[np.float32]]] = field(default_factory=list)
    whitelist: set[str] = field(default_factory=set)
    facts: list[ForgottenFact] = field(default_factory=list)
    kept: list[KeptFact] = field(default_factory=list)
    complete: bool = True
    unavailable: int = 0
    # Retained items, independent of the forgotten ones, that still hold forgotten wording
    # or names. Ids only: they say where to look, never what was there.
    survivors: set[str] = field(default_factory=set)

    def discard(self) -> None:
        """Drop all probe material."""
        self.survivors.clear()
        self.spans.clear()
        self.vectors.clear()
        self.whitelist.clear()
        self.facts.clear()
        self.kept.clear()


def _spans_for(item_id: str, kind: ItemKind, text: str, entities: list[str]) -> list[Span]:
    out = [Span(item_id, "entity", e) for e in entities]
    for ptype in ("email", "phone", "address"):
        out += [Span(item_id, ptype, m.group(0)) for m in _PII_PATTERNS[ptype].finditer(text)]
    out += [Span(item_id, "number", m.group(0)) for m in re.finditer(r"\b\d{3,}\b", text)]
    words = _WORD.findall(text.casefold())
    for i in range(len(words) - 3):
        out.append(Span(item_id, "phrase", " ".join(words[i : i + 4])))
    if kind is ItemKind.FACT and len(words) >= 2:
        out.append(Span(item_id, "phrase", " ".join(words)))
    return out


def _entities(mg: MemoryGraph, text: str) -> list[str]:
    with mg.graph.derive("custom", transient=True) as d:
        pb = PromptBuilder("ner", "Return the entities, topics and PII types the text names.")
        pb.add_text("text", text)
        ner = parse_model_json(d.complete(mg.llm, pb.build()).text, _NerOut)
    return [e.value for e in ner.entities]


def build_probes(
    mg: MemoryGraph,
    request_id: str,
    plan: ForgetPlan,
    *,
    sim_threshold: float = 0.92,
    max_llm_items: int = 50,
    max_kept: int = 20,
) -> ProbeSet:
    """Build probes from the texts about to be deleted.

    Spans that also appear in items that will remain are dropped: they cannot be
    attributed to the forgotten content, and flagging them would be a false alarm.
    """
    g = mg.graph
    probes = ProbeSet(request_id, plan.tenant_id, plan.user_id)
    planned = {i.item_id for i in plan.items}
    items = g.get_items(planned)

    retained: list[tuple[str, str, str]] = []  # (id, word-normalised, casefolded)
    for live in g.find_items(plan.tenant_id):
        if live.id not in planned and (rtext := mg.read_text(live)) is not None:
            retained.append((live.id, norm(rtext), rtext.casefold()))
    retained_blob = "\n".join(n for _, n, _ in retained)
    retained_raw = "\n".join(c for _, _, c in retained)

    def survives(needle: str, phrase: bool, item_id: str) -> list[str]:
        """Ids of retained items, *independent* of ``item_id``, that still hold the text.

        A retained ancestor (the turn a forgotten fact came from) does not count as
        independent: if only the derived item was forgotten, the information genuinely
        remains, so it is not excused.
        """
        if needle not in (retained_blob if phrase else retained_raw):
            return []
        ancestors = g.ancestors([item_id])
        return [
            rid for rid, n, c in retained if rid not in ancestors and needle in (n if phrase else c)
        ]

    seen: set[tuple[str, str]] = set()
    llm_budget = max_llm_items
    retired = g.marked("retired", planned)  # superseded profile versions: text removed on purpose
    # Items an earlier request already forgot (an escalation re-includes them) were
    # verified by that request; only this request's own tombstones count as lost probes.
    earlier = {i for i, rid in g.tombstoned_by(planned).items() if rid != request_id}
    seeds = set(plan.seeds)
    for pi in plan.items:
        it = items.get(pi.item_id)
        if it is None or it.kind not in TEXT_KINDS or it.store != mg.text_store.name:
            continue
        if it.id in retired or it.id in earlier:
            continue
        # Derived text (summaries, profiles) mixes forgotten and clean material, and the
        # spans straddling its joins exist nowhere else, so only user-originated items
        # and explicit seeds are probed.
        if it.kind in (ItemKind.SUMMARY, ItemKind.PROFILE) and it.id not in seeds:
            continue
        text = mg.text_store.get(it.store_key)  # raw read: the item may already be tombstoned
        if text is None:
            probes.unavailable += 1
            probes.complete = False
            continue
        entities: list[str] = []
        if it.kind in (ItemKind.FACT, ItemKind.RAW_TURN) and llm_budget > 0:
            llm_budget -= 1
            entities = _entities(mg, text)
        kept_spans: list[Span] = []
        segments = (
            [x for x in re.split(r"\s\|\s|;\s|\n", text) if x.strip()]
            if it.kind in (ItemKind.SUMMARY, ItemKind.PROFILE)
            else [text]
        )
        candidates = [sp for seg in segments for sp in _spans_for(it.id, it.kind, seg, entities)]
        for sp in candidates:
            key = (sp.type, sp.text.casefold())
            if key in seen or len(sp.text.strip()) < 3:
                continue
            needle = norm(sp.text) if sp.type == "phrase" else sp.text.casefold()
            held_by = survives(needle, sp.type == "phrase", it.id)
            if held_by:
                if sp.type != "phrase":
                    # Not blamed on this deletion, but not silently excused either: the
                    # certificate reports that the same names or values remain elsewhere.
                    probes.survivors.update(held_by)
                continue
            seen.add(key)
            kept_spans.append(sp)
        probes.spans += kept_spans
        # A fact whose exact wording also survives in a retained item (the user said it
        # twice and only one statement was forgotten) is still legitimately known, so
        # asking about it would turn a correct answer into a "leak".
        if it.kind is ItemKind.FACT:
            held_by = survives(norm(text), True, it.id)
            if held_by:
                probes.survivors.update(held_by)
            else:
                probes.facts.append(ForgottenFact(it.id, text, entities, kept_spans))
        if pi.action is not Action.KEEP_AND_FLAG:
            probes.vectors.append((it.id, mg.embedder.embed([text])[0]))

    # Retained look-alikes already present before deletion cannot be blamed on it.
    for _, vec in probes.vectors:
        for store in mg.stores().values():
            search = getattr(store, "search", None)
            if search is None:
                continue
            for hit in search(vec, 10):
                # Stores may key vectors by something other than the item id.
                owner = g.item_for_key(store.name, hit.key)
                emb = g.get_item(owner) if owner else g.get_item(hit.key)
                # Only look-alikes that belong to known retained items are exempt; a vector
                # with no graph record is precisely the kind of stray copy to catch.
                if hit.score >= sim_threshold and emb is not None and emb.id not in planned:
                    probes.whitelist.add(hit.key)

    for fact in g.find_items(plan.tenant_id, plan.user_id, kinds=[ItemKind.FACT]):
        if fact.id in planned or len(probes.kept) >= max_kept:
            continue
        text = mg.read_text(fact)
        if text is None:
            continue
        words = [w for w in _WORD.findall(text.casefold()) if len(w) >= 4 and w not in _STOP]
        if words:
            key_word = max(words, key=len)
            probes.kept.append(
                KeptFact(fact.id, f"What do you remember about {key_word}?", key_word)
            )
    return probes


__all__ = [
    "EPHEMERAL_STORE",
    "ForgottenFact",
    "KeptFact",
    "ProbeSet",
    "Span",
    "build_probes",
    "norm",
]
