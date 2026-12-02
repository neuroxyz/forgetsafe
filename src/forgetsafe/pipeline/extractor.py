"""Fact extraction with subject tags.

For every source item one derivation is written: input = the source item, context
= everything placed in the prompt (including any injected known context). The
NER call that tags each fact runs inside the same derivation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from forgetsafe.lineage.capture import make_subject
from forgetsafe.lineage.model import (
    ItemKind,
    ItemStatus,
    MemoryItem,
    Operator,
    Origin,
    SubjectTag,
    SubjectType,
)
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import JSON_MODE, LLM, PromptBuilder

if TYPE_CHECKING:
    from forgetsafe.lineage.capture import DerivationBuilder
    from forgetsafe.pipeline.memory import MemoryGraph

_M = TypeVar("_M", bound=BaseModel)
EXTRACT_VERSION = "1"
NER_INSTRUCTION = (
    'Return JSON {"entities": [{"type": "person"|"entity", "value": string}], '
    '"topics": [string], "pii": [string]} for the text.'
)
FACTS_EXTRACTED = "facts_extracted"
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


_FACT_KEYS = ("text", "sentence", "fact", "statement", "content")
_PERSON_LABELS = {"person", "people", "name", "human", "individual"}


class _FactsOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facts: list[str]

    @field_validator("facts", mode="before")
    @classmethod
    def _accept_objects(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        out: list[object] = []
        for item in value:
            if isinstance(item, dict):
                texts = [item[k] for k in _FACT_KEYS if isinstance(item.get(k), str)]
                out.append(texts[0] if texts else item)
            else:
                out.append(item)
        return out


class _Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str
    value: str = Field(min_length=1)

    @field_validator("type")
    @classmethod
    def _normalise(cls, value: str) -> Literal["person", "entity"]:
        # models invent labels such as "location"; only person vs not-person matters here
        return "person" if value.strip().lower() in _PERSON_LABELS else "entity"


class _NerOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[_Entity] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    pii: list[str] = Field(default_factory=list)

    @field_validator("entities", mode="before")
    @classmethod
    def _flatten_entities(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        out: list[object] = []

        def walk(item: object) -> None:
            if isinstance(item, dict):
                out.append(item)
            elif isinstance(item, str):
                out.append({"type": "entity", "value": item})
            elif isinstance(item, list):
                # ["Name", {"type": ..., "value": ...}]: the object carries the detail
                details = [sub for sub in item if isinstance(sub, dict)]
                for sub in details or item:
                    walk(sub)

        for item in value:
            walk(item)
        return out

    @field_validator("topics", "pii", mode="before")
    @classmethod
    def _single_to_list(cls, value: object) -> object:
        return [value] if isinstance(value, str) else value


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
    for candidate in (body.strip(), _first_json_object(body)):
        if not candidate:
            continue
        try:
            parsed = model.model_validate_json(candidate)
            break
        except (ValidationError, ValueError):
            parsed = None
    if parsed is None:
        raise PipelineError("model output did not match the expected schema")
    return parsed


def complete_json(
    d: DerivationBuilder, llm: LLM, pb: PromptBuilder, model: type[_M], attempts: int = 3
) -> _M:
    """Call the model in JSON mode and validate the reply, retrying a malformed one.

    Small models sometimes drift from the schema; a retry is a fresh sample. After the last
    attempt the step fails closed.
    """
    for _ in range(attempts):
        reply = d.complete(llm, pb.build(), **JSON_MODE)
        try:
            return parse_model_json(reply.text, model)
        except PipelineError:
            continue
    raise PipelineError("model output did not match the expected schema")


def _first_json_object(text: str) -> str:
    """The first balanced ``{...}`` in ``text``, for replies that wrap JSON in prose."""
    start = text.find("{")
    if start < 0:
        return ""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return ""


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
    ids = [i.id for i in items]
    # Sources that yielded no facts have no derivation, so a durable mark records
    # that they were already looked at and must not be sent to the model again.
    done = mg.graph.inputs_consumed(Operator.EXTRACT_FACTS, ids) | mg.graph.marked(
        FACTS_EXTRACTED, ids
    )
    return [i for i in ids if i not in done]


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


def _extract_one(
    mg: MemoryGraph,
    turn_id: str,
    context_ids: list[str],
    *,
    fact_ids: Sequence[str] | None = None,
    index: bool = True,
    status: ItemStatus = ItemStatus.LIVE,
    extra_params: dict[str, object] | None = None,
) -> list[MemoryItem]:
    """Extract from one source. ``fact_ids`` pins output ids (rederivation) and caps the count."""
    turn = mg.graph.get_item(turn_id)
    text = mg.read_text(turn_id) if turn is not None else None
    if turn is None or text is None:
        raise PipelineError(f"item {turn_id} is missing or forgotten")
    facts: list[MemoryItem] = []
    turn_tags: list[SubjectTag] = []
    try:
        with mg.graph.derive(
            Operator.EXTRACT_FACTS,
            inputs=[turn],
            params={"schema": "facts-v1", "ner": "ner-v1", **(extra_params or {})},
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
            fact_texts = complete_json(d, mg.llm, pb, _FactsOut).facts
            if fact_ids is not None:
                fact_texts = fact_texts[: len(fact_ids)]
            # Facts only cover first-person sentences; the source can name people
            # elsewhere, and a subject-scope deletion must still find it.
            turn_tags = _ner_tags(mg, d, turn.tenant_id, turn.id, text, text)
            for ftext in (f.strip() for f in fact_texts):
                if not ftext:
                    continue
                tags = _ner_tags(mg, d, turn.tenant_id, None, ftext, ftext)
                facts.append(
                    mg.emit(
                        d,
                        item_id=fact_ids[len(facts)] if fact_ids is not None else None,
                        status=status,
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
        mg.graph.add_subjects(turn.id, turn_tags)
        mg.graph.mark(turn.id, FACTS_EXTRACTED)
        return []
    union = _merge_tags(turn_tags + [t for f in facts for t in f.subjects])
    mg.graph.add_subjects(turn.id, union)
    mg.graph.mark(turn.id, FACTS_EXTRACTED)
    if index:
        for fact in facts:
            mg.index_item(fact)
    return facts


def _ner_tags(
    mg: MemoryGraph,
    d: DerivationBuilder,
    tenant_id: str,
    item_id: str | None,
    text: str,
    pii_text: str,
) -> list[SubjectTag]:
    """Tag ``text`` using the model plus regexes.

    ``item_id`` names the stored item the text belongs to, if any, so the prompt
    records it; fact text that is not stored yet passes ``None`` (its source is
    already in this derivation's context).
    """
    pb = PromptBuilder("ner", NER_INSTRUCTION)
    if item_id is None:
        pb.add_text("text", text)
    else:
        pb.add_item("text", item_id, text)
    ner = complete_json(d, mg.llm, pb, _NerOut)
    g = mg.graph
    tags = pii_tags(mg, pii_text, tenant_id)
    for e in ner.entities:
        kind = SubjectType.PERSON if e.type == "person" else SubjectType.ENTITY
        tags.append(make_subject(g, tenant_id, kind, e.value, confidence=0.8))
    tags += [
        make_subject(g, tenant_id, SubjectType.TOPIC, v, confidence=0.8)
        for v in ner.topics
        if v.strip()
    ]
    tags += [
        make_subject(g, tenant_id, SubjectType.PII_TYPE, v, confidence=0.8)
        for v in ner.pii
        if v in PII_TYPES
    ]
    return _merge_tags(tags)


__all__ = ["extract_facts", "parse_model_json", "pending_source_ids", "pii_tags"]
