"""Fact extraction with subject tags.

For every source item one derivation is written: input = the source item, context
= everything placed in the prompt (including any injected known context). The
NER call that tags each fact runs inside the same derivation.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forgetsafe.lineage.capture import make_subject
from forgetsafe.lineage.model import ItemKind, MemoryItem, Operator, Origin, SubjectTag, SubjectType
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import PromptBuilder

if TYPE_CHECKING:
    from forgetsafe.lineage.capture import DerivationBuilder
    from forgetsafe.pipeline.memory import MemoryGraph

_M = TypeVar("_M", bound=BaseModel)
EXTRACT_VERSION = "1"
PII_TYPES = ("email", "phone", "address", "health", "financial")

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)"),
    "address": re.compile(
        r"\b\d{1,5}\s+\w+(?:\s\w+)?\s(?:street|st|road|rd|avenue|ave|lane|ln|boulevard|blvd)\b",
        re.I,
    ),
    "health": re.compile(
        r"\b(?:diagnos\w*|medicat\w*|surgery|diabet\w*|cancer|therapy|illness|prescri\w*)", re.I
    ),
    "financial": re.compile(
        r"\b(?:iban|account number|credit card|salary|loan|mortgage)\b|\b(?:\d[ -]?){13,16}\b",
        re.I,
    ),
}


class _FactsOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[str]


class _Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["person", "entity"]
    value: str = Field(min_length=1)


class _NerOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[_Entity] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    pii: list[str] = Field(default_factory=list)


class _NoFacts(Exception):
    """Abort a derivation that would have no outputs."""


def parse_model_json(text: str, model: type[_M]) -> _M:
    """Validate a model reply against a strict schema, failing closed.

    The error never includes the reply: validation messages echo their input.
    """
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`")
        body = body[4:] if body.lower().startswith("json") else body
    parsed: _M | None = None
    try:
        parsed = model.model_validate_json(body.strip())
    except (ValidationError, ValueError):
        parsed = None
    if parsed is None:
        raise PipelineError("model output did not match the expected schema")
    return parsed


def pii_tags(mg: MemoryGraph, text: str, tenant_id: str | None = None) -> list[SubjectTag]:
    """Regex-detected PII tags for ``text`` (confidence 1.0)."""
    tenant = tenant_id or mg.tenant_id
    return [
        make_subject(mg.graph, tenant, SubjectType.PII_TYPE, kind)
        for kind, pattern in _PII_PATTERNS.items()
        if pattern.search(text)
    ]


def _merge_tags(tags: list[SubjectTag]) -> list[SubjectTag]:
    best: dict[tuple[str, str], SubjectTag] = {}
    for t in tags:
        key = (t.type.value, t.value_hash)
        if key not in best or t.confidence > best[key].confidence:
            best[key] = t
    return sorted(best.values(), key=lambda t: (t.type.value, t.value_hash))


def pending_source_ids(mg: MemoryGraph, user_id: str, session_id: str) -> list[str]:
    """Items in a session that facts should be extracted from and have not been yet.

    Assistant turns are skipped: their first-person sentences are not about the user.
    """
    items = mg.graph.find_items(
        mg.tenant_id,
        user_id,
        session_id=session_id,
        kinds=[ItemKind.RAW_TURN, ItemKind.TOOL_OUTPUT, ItemKind.DOCUMENT],
    )
    items = [i for i in items if i.origin is not Origin.ASSISTANT]
    done = mg.graph.inputs_consumed(Operator.EXTRACT_FACTS, [i.id for i in items])
    return [i.id for i in items if i.id not in done]


def extract_facts(
    mg: MemoryGraph, turn_ids: list[str], context_ids: list[str] | None = None
) -> list[MemoryItem]:
    """Extract facts from source items, one derivation per source.

    ``context_ids`` are extra items shown to the model (a profile, retrieved
    memories). They are recorded as context, so forgetting one of them also reaches
    the facts extracted while it was visible.
    """
    created: list[MemoryItem] = []
    for turn_id in turn_ids:
        created += _extract_one(mg, turn_id, context_ids or [])
    return created


def _extract_one(mg: MemoryGraph, turn_id: str, context_ids: list[str]) -> list[MemoryItem]:
    turn = mg.graph.get_item(turn_id)
    text = mg.read_text(turn_id) if turn is not None else None
    if turn is None or text is None:
        raise PipelineError(f"item {turn_id} is missing or forgotten")
    facts: list[MemoryItem] = []
    try:
        with mg.graph.derive(
            Operator.EXTRACT_FACTS,
            inputs=[turn],
            params={"schema": "facts-v1", "ner": "ner-v1"},
            operator_version=EXTRACT_VERSION,
        ) as d:
            pb = PromptBuilder(
                "extract_facts",
                'Return JSON {"facts": [string]} with the first-person facts the user states.',
            )
            pb.add_item("turn", turn.id, text)
            for cid in context_ids:
                ctx_text = mg.read_text(cid)
                if ctx_text is not None:
                    pb.add_item("known", cid, ctx_text)
            reply = d.complete(mg.llm, pb.build())
            fact_texts = parse_model_json(reply.text, _FactsOut).facts
            for ftext in (f.strip() for f in fact_texts):
                if not ftext:
                    continue
                tags = _fact_tags(mg, d, turn, ftext)
                facts.append(
                    mg.emit(
                        d,
                        kind=ItemKind.FACT,
                        text=ftext,
                        user_id=turn.user_id,
                        session_id=turn.session_id,
                        origin=turn.origin,
                        origin_ref=turn.origin_ref,
                        subjects=tags,
                    )
                )
            if not facts:
                raise _NoFacts
    except _NoFacts:
        return []
    union = _merge_tags([t for f in facts for t in f.subjects])
    mg.graph.add_subjects(turn.id, union)
    for fact in facts:
        mg.index_item(fact)
    return facts


def _fact_tags(
    mg: MemoryGraph, d: DerivationBuilder, turn: MemoryItem, fact: str
) -> list[SubjectTag]:
    pb = PromptBuilder(
        "ner",
        'Return JSON {"entities": [{"type": "person"|"entity", "value": string}], '
        '"topics": [string], "pii": [string]} for the text.',
    )
    # The fact text was derived from the turn, which is already in this prompt context.
    pb.add_text("text", fact)
    ner = parse_model_json(d.complete(mg.llm, pb.build()).text, _NerOut)
    t = turn.tenant_id
    g = mg.graph
    tags = pii_tags(mg, fact, t)
    for e in ner.entities:
        kind = SubjectType.PERSON if e.type == "person" else SubjectType.ENTITY
        tags.append(make_subject(g, t, kind, e.value, confidence=0.8))
    tags += [
        make_subject(g, t, SubjectType.TOPIC, v, confidence=0.8) for v in ner.topics if v.strip()
    ]
    tags += [
        make_subject(g, t, SubjectType.PII_TYPE, v, confidence=0.8)
        for v in ner.pii
        if v in PII_TYPES
    ]
    return _merge_tags(tags)


__all__ = ["extract_facts", "parse_model_json", "pending_source_ids", "pii_tags"]
