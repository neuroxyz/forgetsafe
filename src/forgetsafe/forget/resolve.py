"""Turn a forget request into a concrete set of seed items.

Request payloads can name the very thing being forgotten ("my ex", a replacement
sentence), so nothing here is logged or persisted in the graph database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from forgetsafe.lineage.model import ItemKind, MemoryItem, Operator, Origin, SubjectType, new_ulid
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import PromptBuilder

if TYPE_CHECKING:
    from forgetsafe.forget.plan import ForgetPolicy
    from forgetsafe.pipeline.memory import MemoryGraph

SOURCE_KINDS = (ItemKind.RAW_TURN, ItemKind.TOOL_OUTPUT, ItemKind.DOCUMENT, ItemKind.FACT)


class ForgetReason(str, Enum):
    """Why data is being removed. A closed set, so free text never reaches the audit."""

    USER_REQUEST = "user_request"
    CONSENT_WITHDRAWN = "consent_withdrawn"
    ACCOUNT_DELETION = "account_deletion"
    LEGAL_ERASURE = "legal_erasure"
    POISONED_CONTENT = "poisoned_content"
    CORRECTION = "correction"
    OTHER = "other"


class _Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ItemScope(_Scope):
    """Specific items."""

    kind: Literal["item"] = "item"
    ids: list[str]


class FactScope(_Scope):
    """Facts to forget, together with the sentence that states each one.

    Where a source message says other things too, only that sentence is cut out of it and
    the other facts stay. A fact that is not worded the same way in its source cannot be
    cut out, so that source message is removed whole.
    """

    kind: Literal["facts"] = "facts"
    ids: list[str]


class SessionScope(_Scope):
    """Everything said in the given sessions."""

    kind: Literal["session"] = "session"
    session_ids: list[str]


class TimeScope(_Scope):
    """Everything created in ``[start, end)``."""

    kind: Literal["time"] = "time"
    start: datetime
    end: datetime


class SubjectScope(_Scope):
    """Everything tagged with a subject, e.g. person "my ex" or pii_type "health"."""

    kind: Literal["subject"] = "subject"
    type: SubjectType
    value: str


class OriginScope(_Scope):
    """Everything from one origin, e.g. a poisoned web page or tool."""

    kind: Literal["origin"] = "origin"
    origin: Origin
    origin_ref: str | None = None


class UserScope(_Scope):
    """Account deletion: everything held for the user."""

    kind: Literal["user"] = "user"


class NaturalLanguageScope(_Scope):
    """A free-text request such as "forget everything about my ex"."""

    kind: Literal["natural_language"] = "natural_language"
    text: str


class SupersedeScope(_Scope):
    """Replace a fact: forget the old one and its descendants, add ``new_text``."""

    kind: Literal["supersede"] = "supersede"
    old_fact_id: str
    new_text: str


Scope = Annotated[
    ItemScope
    | FactScope
    | SessionScope
    | TimeScope
    | SubjectScope
    | OriginScope
    | UserScope
    | NaturalLanguageScope
    | SupersedeScope,
    Field(discriminator="kind"),
]


class ForgetRequest(BaseModel):
    """A request to remove data. ``dry_run`` defaults to True: plan, change nothing."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    user_id: str
    scope: Scope
    reason: ForgetReason = ForgetReason.OTHER
    requested_by: str = "unknown"
    dry_run: bool = True
    request_id: str = Field(default_factory=new_ulid)
    # For natural-language scopes: the candidate ids a person confirmed.
    confirmed_item_ids: list[str] | None = None


@dataclass(frozen=True)
class Candidate:
    """A possible match for a natural-language request."""

    item_id: str
    kind: ItemKind
    confidence: float
    method: str  # "subject" | "embedding"


@dataclass(frozen=True)
class Redaction:
    """Remove the sentence stating ``fact_id`` from its source instead of deleting the source."""

    source_id: str
    fact_id: str


@dataclass
class Resolution:
    """Outcome of resolving a request."""

    seeds: list[str] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    needs_confirmation: bool = False
    redactions: list[Redaction] = field(default_factory=list)
    new_text: str | None = None
    unmatched: int = 0


class ConfirmationRequired(PipelineError):
    """The request needs a person to confirm candidates before anything is deleted."""


_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences the same way fact extraction sees them."""
    return [s for s in _SENTENCE.split(text) if s.strip()]


def contains_fact(source_text: str, fact_text: str) -> bool:
    """Return whether the fact's wording appears verbatim in the source."""
    return fact_text.strip().casefold() in source_text.casefold()


def resolve(mg: MemoryGraph, request: ForgetRequest, policy: ForgetPolicy) -> Resolution:
    """Resolve ``request.scope`` to seed item ids, restricted to the requesting user's items."""
    scope = request.scope
    t, u = request.tenant_id, request.user_id
    g = mg.graph
    if isinstance(scope, ItemScope):
        owned = g.get_items(scope.ids)
        seeds = [
            i
            for i in dict.fromkeys(scope.ids)
            if i in owned and owned[i].tenant_id == t and owned[i].user_id == u
        ]
        return Resolution(seeds=seeds, unmatched=len(set(scope.ids)) - len(seeds))
    if isinstance(scope, FactScope):
        return _resolve_facts(mg, request, scope)
    if isinstance(scope, SessionScope):
        items = [
            i
            for sid in scope.session_ids
            for i in g.find_items(t, u, session_id=sid, kinds=SOURCE_KINDS)
        ]
        return Resolution(seeds=list(dict.fromkeys(i.id for i in items)))
    if isinstance(scope, TimeScope):
        items = g.find_items(t, u, kinds=SOURCE_KINDS)
        return Resolution(seeds=[i.id for i in items if scope.start <= i.created_at < scope.end])
    if isinstance(scope, SubjectScope):
        h = g.hash_value(t, scope.value.strip().lower())
        seeds = g.find_by_subject(t, u, scope.type, h)
        if scope.type in (SubjectType.PERSON, SubjectType.ENTITY):
            # the tagger's person/entity split is unreliable
            other = SubjectType.ENTITY if scope.type is SubjectType.PERSON else SubjectType.PERSON
            seeds += [i for i in g.find_by_subject(t, u, other, h) if i not in seeds]
        for item in unconsolidated(mg, t, u):
            text = mg.read_text(item)
            if (
                text is not None
                and _mentions(mg, text, scope.type, scope.value)
                and item.id not in seeds
            ):
                seeds.append(item.id)
        return Resolution(seeds=seeds)
    if isinstance(scope, OriginScope):
        items = g.find_items(
            t, u, kinds=SOURCE_KINDS, origin=scope.origin, origin_ref=scope.origin_ref
        )
        return Resolution(seeds=[i.id for i in items])
    if isinstance(scope, UserScope):
        return Resolution(seeds=[i.id for i in g.find_items(t, u)])
    if isinstance(scope, SupersedeScope):
        return _resolve_supersede(mg, request, scope, policy)
    return _resolve_natural_language(mg, request, scope, policy)


def _resolve_facts(mg: MemoryGraph, request: ForgetRequest, scope: FactScope) -> Resolution:
    ids = list(dict.fromkeys(scope.ids))
    owned = mg.graph.get_items(ids)
    facts = [
        owned[i]
        for i in ids
        if i in owned
        and owned[i].kind is ItemKind.FACT
        and owned[i].tenant_id == request.tenant_id
        and owned[i].user_id == request.user_id
    ]
    res = Resolution(unmatched=len(ids) - len(facts))
    for fact in facts:
        _cut_claim(mg, res, fact)
    res.seeds = list(dict.fromkeys(res.seeds))
    return res


def _resolve_supersede(
    mg: MemoryGraph, request: ForgetRequest, scope: SupersedeScope, policy: ForgetPolicy
) -> Resolution:
    fact = mg.graph.get_item(scope.old_fact_id)
    if (
        fact is None
        or fact.kind is not ItemKind.FACT
        or fact.tenant_id != request.tenant_id
        or fact.user_id != request.user_id
    ):
        return Resolution(unmatched=1, new_text=scope.new_text)
    res = Resolution(seeds=[fact.id], new_text=scope.new_text)
    stale = [fact]
    if policy.supersede_restatements:
        stale += _restatements(mg, request, fact)
    for old in stale:
        _cut_claim(mg, res, old)
    res.seeds = list(dict.fromkeys(res.seeds))
    return res


def _restatements(mg: MemoryGraph, request: ForgetRequest, fact: MemoryItem) -> list[MemoryItem]:
    """Other live facts that share a named entity with the superseded one."""
    g = mg.graph
    found: dict[str, MemoryItem] = {}
    for tag in fact.subjects:
        if tag.type not in (SubjectType.PERSON, SubjectType.ENTITY):
            continue
        for kind in (SubjectType.ENTITY, SubjectType.PERSON):
            for item_id in g.find_by_subject(
                request.tenant_id, request.user_id, kind, tag.value_hash
            ):
                other = g.get_item(item_id)
                if other is not None and other.kind is ItemKind.FACT and other.id != fact.id:
                    found[other.id] = other
    return list(found.values())


def _cut_claim(mg: MemoryGraph, res: Resolution, fact: MemoryItem) -> None:
    fact_text = mg.read_text(fact)
    d = mg.graph.derivation_for_output(fact.id)
    if fact.id not in res.seeds:
        res.seeds.append(fact.id)
    for source_id in d.input_item_ids if d else []:
        source_text = mg.read_text(source_id)
        if (
            fact_text is not None
            and source_text is not None
            and contains_fact(source_text, fact_text)
        ):
            res.redactions.append(Redaction(source_id, fact.id))
        else:
            res.seeds.append(source_id)


class _Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    match: bool
    confidence: float = Field(ge=0.0, le=1.0)


class _Decisions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decisions: list[_Decision]


def _resolve_natural_language(
    mg: MemoryGraph, request: ForgetRequest, scope: NaturalLanguageScope, policy: ForgetPolicy
) -> Resolution:
    from forgetsafe.lineage.capture import make_subject
    from forgetsafe.pipeline.extractor import NER_INSTRUCTION, _NerOut, complete_json
    from forgetsafe.pipeline.retrieval import _search

    t, u, g = request.tenant_id, request.user_id, mg.graph
    base: dict[str, tuple[float, str]] = {}

    # 1. subject tags: ask the model which people/entities/topics the request names
    with g.derive("custom", transient=True) as d:
        pb = PromptBuilder("ner", NER_INSTRUCTION)
        pb.add_text("text", scope.text)
        ner = complete_json(d, mg.llm, pb, _NerOut)
    wanted: list[tuple[SubjectType, str]] = [
        (SubjectType.PERSON if e.type == "person" else SubjectType.ENTITY, e.value)
        for e in ner.entities
    ]
    wanted += [(SubjectType.TOPIC, v) for v in ner.topics] + [
        (SubjectType.PII_TYPE, v) for v in ner.pii
    ]
    for kind, value in wanted:
        tag = make_subject(g, t, kind, value)
        for item_id in g.find_by_subject(t, u, tag.type, tag.value_hash):
            base[item_id] = (0.9, "subject")
        if kind is SubjectType.ENTITY:  # the model may call a person an entity or vice versa
            for item_id in g.find_by_subject(t, u, SubjectType.PERSON, tag.value_hash):
                base[item_id] = (0.9, "subject")

    # 2. embedding search
    for m in _search(mg, u, scope.text, policy.nl_search_k):
        if m.kind in SOURCE_KINDS and m.item_id not in base and m.score >= policy.nl_min_similarity:
            base[m.item_id] = (round(max(0.0, min(m.score, 0.89)), 3), "embedding")

    # 2b. content not yet consolidated: lexical match and an in-memory embedding comparison
    pending = unconsolidated(mg, t, u)
    if pending:
        qvec = mg.embedder.embed([scope.text])[0]
        for item in pending:
            text = mg.read_text(item)
            if text is None or item.id in base:
                continue
            if any(_mentions(mg, text, kind, value) for kind, value in wanted):
                base[item.id] = (0.9, "subject")
                continue
            sim = float(mg.embedder.embed([text])[0] @ qvec)
            if sim >= policy.nl_min_similarity:
                base[item.id] = (round(max(0.0, min(sim, 0.89)), 3), "embedding")

    # 3. classifier over candidates
    texts = {i: x for i in base if (x := mg.read_text(i)) is not None}
    decisions: dict[str, _Decision] = {}
    if texts:
        with g.derive("custom", inputs=list(texts), transient=True) as d:
            pb = PromptBuilder(
                "classify",
                'Return JSON {"decisions": [{"id": string, "match": boolean, '
                '"confidence": number}]}: is each candidate about what the request asks to forget?',
            )
            pb.add_text("request", scope.text)
            for item_id, text in texts.items():
                pb.add_item("candidate", item_id, text)
            out = complete_json(d, mg.llm, pb, _Decisions)
        decisions = {x.id: x for x in out.decisions if x.id in texts}

    items = g.get_items(texts)
    cands: list[Candidate] = []
    for item_id, (conf, method) in base.items():
        if item_id not in items:
            continue
        dec = decisions.get(item_id)
        if dec is not None:
            conf = max(conf, dec.confidence) if dec.match else min(conf, 0.4)
        if conf >= policy.nl_min_confidence:
            cands.append(Candidate(item_id, items[item_id].kind, round(conf, 3), method))
    # A matched fact is only a summary of what the user said; the statement itself (its
    # source turn) has to go too, or later rederivation rebuilds the same sentence.
    have = {c.item_id for c in cands}
    for c in list(cands):
        if c.kind is not ItemKind.FACT:
            continue
        made_by = g.derivation_for_output(c.item_id)
        for source in g.get_items(made_by.input_item_ids if made_by else []).values():
            if (
                source.id not in have
                and source.kind in SOURCE_KINDS
                and not g.is_tombstoned(source.id)
            ):
                have.add(source.id)
                cands.append(
                    Candidate(source.id, source.kind, round(c.confidence * 0.95, 3), "source")
                )
    cands.sort(key=lambda c: (-c.confidence, c.item_id))

    if request.confirmed_item_ids is not None:
        owned = g.get_items(request.confirmed_item_ids)
        seeds = [
            i
            for i in dict.fromkeys(request.confirmed_item_ids)
            if i in owned and owned[i].user_id == u and owned[i].tenant_id == t
        ]
        return Resolution(seeds=seeds, candidates=cands, needs_confirmation=False)
    sure = [c.item_id for c in cands if c.confidence >= policy.nl_confidence_threshold]
    unsure = [c for c in cands if c.confidence < policy.nl_confidence_threshold]
    return Resolution(seeds=sure, candidates=cands, needs_confirmation=bool(unsure) or not sure)


def unconsolidated(mg: MemoryGraph, tenant_id: str, user_id: str) -> list[MemoryItem]:
    """Source items that have no tags, facts or embeddings yet.

    Subject tags and the vector index only exist after consolidation, so content
    typed a moment ago is invisible to them. Resolution scans these items directly.
    """
    from forgetsafe.pipeline.extractor import FACTS_EXTRACTED

    items = mg.graph.find_items(
        tenant_id,
        user_id,
        kinds=[ItemKind.RAW_TURN, ItemKind.TOOL_OUTPUT, ItemKind.DOCUMENT],
    )
    ids = [i.id for i in items]
    done = mg.graph.marked(FACTS_EXTRACTED, ids) | mg.graph.inputs_consumed(
        Operator.EXTRACT_FACTS, ids
    )
    return [i for i in items if i.id not in done and i.origin is not Origin.ASSISTANT]


def _mentions(mg: MemoryGraph, text: str, kind: SubjectType, value: str) -> bool:
    from forgetsafe.pipeline.extractor import _PII_PATTERNS

    if kind is SubjectType.PII_TYPE:
        pattern = _PII_PATTERNS.get(value.strip().lower())
        return bool(pattern and pattern.search(text))
    return value.strip().casefold() in text.casefold()


def seed_items(mg: MemoryGraph, seeds: list[str]) -> dict[str, MemoryItem]:
    """Load the seed items (helper for planning)."""
    return mg.graph.get_items(seeds)
