"""Retrieval with cache lineage, and a minimal question-answering agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from forgetsafe.lineage.capture import make_item
from forgetsafe.lineage.graph import ForgetInProgress
from forgetsafe.lineage.model import ItemKind, MemoryItem, Operator, Origin, new_ulid
from forgetsafe.pipeline.llm import PromptBuilder
from forgetsafe.pipeline.profile import current_profile_items

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

EPHEMERAL_STORE = "ephemeral"
_MAX_SCAN = 4096


@dataclass(frozen=True)
class Memory:
    """One retrieved memory."""

    item_id: str
    kind: ItemKind
    text: str
    score: float


@dataclass(frozen=True)
class Answer:
    """A reply plus the audit record of what produced it.

    ``text`` is not stored anywhere. ``audit_item_id`` is an item of kind ``export``
    whose derivation lists every memory shown to the model; pass it to
    ``add_turn(..., derived_from=[answer.audit_item_id])`` if the reply is kept.
    """

    text: str
    audit_item_id: str
    memory_ids: tuple[str, ...]


def _live_source(mg: MemoryGraph, user_id: str, source_id: str) -> MemoryItem | None:
    item = mg.graph.get_item(source_id)
    if item is None or item.user_id != user_id or mg.graph.is_tombstoned(item.id):
        return None
    return item


def _search(mg: MemoryGraph, user_id: str, query: str, k: int) -> list[Memory]:
    qvec = mg.embedder.embed([query])[0]
    fetch = max(k * 4, 8)
    while True:
        hits = mg.vector_store.search(qvec, fetch)
        found: list[Memory] = []
        seen: set[str] = set()
        embeddings = mg.graph.get_items([h.key for h in hits])
        for hit in hits:
            emb = embeddings.get(hit.key)
            if emb is None or emb.kind is not ItemKind.EMBEDDING or mg.graph.is_tombstoned(emb.id):
                continue
            d = mg.graph.derivation_for_output(emb.id)
            if d is None or not d.input_item_ids:
                continue
            source = _live_source(mg, user_id, d.input_item_ids[0])
            if source is None or source.id in seen:
                continue
            text = mg.read_text(source)
            if text is None:
                continue
            seen.add(source.id)
            found.append(Memory(source.id, source.kind, text, hit.score))
            if len(found) == k:
                return found
        # Hidden or foreign hits can crowd out results; widen until exhausted.
        if len(hits) < fetch or fetch >= _MAX_SCAN:
            return found
        fetch *= 4


def _cached(mg: MemoryGraph, user_id: str, qhash: str, n_index: int) -> list[Memory] | None:
    entries = mg.graph.find_items(
        mg.tenant_id, user_id, kinds=[ItemKind.CACHE_ENTRY], content_hash=qhash
    )
    for entry in reversed(entries):
        raw = mg.read_text(entry)
        if raw is None:
            continue
        payload = json.loads(raw)
        if payload["n"] != n_index:
            continue  # the index changed since; the cached answer may be stale
        out: list[Memory] = []
        for item_id, score in zip(payload["ids"], payload["scores"], strict=True):
            source = _live_source(mg, user_id, item_id)
            text = mg.read_text(source) if source is not None else None
            if source is None or text is None:
                break  # a cached result was forgotten: do not serve the cache
            out.append(Memory(source.id, source.kind, text, score))
        else:
            return out
    return None


def retrieve(
    mg: MemoryGraph, user_id: str, query: str, k: int = 5, *, use_cache: bool = True
) -> list[Memory]:
    """Return up to ``k`` live memories for ``query``, nearest first.

    Tombstoned items are filtered at every hop. A fresh search is recorded as a
    ``cache_entry`` derived from every returned item, so forgetting any of them also
    drops the cache. Only a salted hash of the query is kept, never its text.
    """
    if not use_cache:
        return _search(mg, user_id, query, k)
    qhash = mg.graph.hash_value(mg.tenant_id, f"{user_id}\x00{k}\x00{query}")
    n_index = len(mg.graph.find_items(mg.tenant_id, user_id, kinds=[ItemKind.INDEX_ENTRY]))
    hit = _cached(mg, user_id, qhash, n_index)
    if hit is not None:
        return hit
    memories = _search(mg, user_id, query, k)
    sources = mg.graph.get_items([m.item_id for m in memories])
    payload = json.dumps(
        {"ids": [m.item_id for m in memories], "scores": [m.score for m in memories], "n": n_index}
    )
    try:
        with mg.graph.derive(
            Operator.CACHE, inputs=[sources[m.item_id] for m in memories], params={"k": k}
        ) as d:
            mg.emit(
                d,
                kind=ItemKind.CACHE_ENTRY,
                text=payload,
                user_id=user_id,
                session_id=None,
                origin=Origin.ASSISTANT,
                hash_content=f"{user_id}\x00{k}\x00{query}",
            )
    except ForgetInProgress:
        pass  # reading must keep working during a forget; just skip caching this result
    return memories


def answer(
    mg: MemoryGraph, user_id: str, question: str, k: int = 5, *, record: bool = True
) -> Answer:
    """Answer from retrieved memories and the profile, recording what the model saw.

    The reply is not stored. The audit derivation has the retrieved memories and
    profile fields as inputs and, through the prompt, as context.
    """
    memories = retrieve(mg, user_id, question, k, use_cache=record)
    profile = current_profile_items(mg, user_id)
    # record=False (used by verification) must not add anything to memory, so the
    # derivation is transient: the prompt is still tracked, nothing is written.
    with mg.graph.derive(
        Operator.CUSTOM,
        inputs=[m.item_id for m in memories] + [p.id for p in profile.values()],
        params={"step": "answer", "k": k},
        transient=not record,
    ) as d:
        pb = PromptBuilder("answer", "Answer the question using only the memories provided.")
        for field, item in profile.items():
            text = mg.read_text(item)
            if text is not None:
                pb.add_item("profile", item.id, f"{field}: {text}")
        for m in memories:
            pb.add_item("memory", m.item_id, m.text)
        pb.add_text("question", question)
        reply = d.complete(mg.llm, pb.build())
        out_id = new_ulid()
        if not record:
            return Answer(reply.text, "", tuple(m.item_id for m in memories))
        d.output(
            make_item(
                mg.graph,
                kind=ItemKind.EXPORT,
                tenant_id=mg.tenant_id,
                user_id=user_id,
                content=reply.text,  # hashed only; the text itself goes nowhere
                store=EPHEMERAL_STORE,
                store_key=out_id,
                item_id=out_id,
                origin=Origin.ASSISTANT,
            )
        )
    return Answer(reply.text, out_id, tuple(m.item_id for m in memories))
