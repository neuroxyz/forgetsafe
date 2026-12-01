"""Incrementally updated user profile; every field is its own item and derivation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from forgetsafe.lineage.model import ItemKind, ItemStatus, MemoryItem, Operator, Origin, SubjectType
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import PromptBuilder

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

PROFILE_FIELDS = ("preferences", "relationships", "facts")
PROFILE_VERSION = "1"
RETIRED = "retired"
_PREFERENCE = re.compile(r"\b(like|love|prefer|enjoy|hate|dislike|favou?rite)s?\b", re.I)


def field_for_fact(mg: MemoryGraph, fact: MemoryItem, text: str) -> str:
    """Choose the profile field a fact belongs to (deterministic, no model call)."""
    if any(t.type is SubjectType.PERSON for t in fact.subjects):
        return "relationships"
    if _PREFERENCE.search(text):
        return "preferences"
    return "facts"


def current_profile_items(mg: MemoryGraph, user_id: str) -> dict[str, MemoryItem]:
    """Return the newest live version of each profile field."""
    out: dict[str, MemoryItem] = {}
    for item in mg.graph.find_items(mg.tenant_id, user_id, kinds=[ItemKind.PROFILE]):
        if item.origin_ref in PROFILE_FIELDS:
            out[item.origin_ref] = item  # oldest first, so the last one wins
    return out


def get_profile(mg: MemoryGraph, user_id: str) -> dict[str, str]:
    """Return the current profile as ``{field: text}``; forgotten data is never included."""
    return {
        f: text
        for f, item in current_profile_items(mg, user_id).items()
        if (text := mg.read_text(item)) is not None
    }


def update_profile(mg: MemoryGraph, user_id: str, fact_ids: Sequence[str]) -> list[MemoryItem]:
    """Fold new facts into the profile, one derivation per affected field.

    The previous version of a field is shown to the model and so is *context*. The
    *inputs* are all facts supporting the field (earlier ones plus the new ones), so
    the field can later be rederived from whichever facts remain.
    """
    facts = [f for f in mg.graph.get_items(fact_ids).values() if f.kind is ItemKind.FACT]
    by_field: dict[str, list[MemoryItem]] = {}
    texts: dict[str, str] = {}
    for fact in facts:
        text = mg.read_text(fact)
        if text is None:
            continue  # forgotten facts never enter a profile
        texts[fact.id] = text
        by_field.setdefault(field_for_fact(mg, fact, text), []).append(fact)

    current = current_profile_items(mg, user_id)
    created: list[MemoryItem] = []
    for field in PROFILE_FIELDS:
        new = by_field.get(field)
        if not new:
            continue
        prev = current.get(field)
        supporting: list[str] = []
        if prev is not None:
            prev_d = mg.graph.derivation_for_output(prev.id)
            if prev_d is not None:
                live = mg.graph.get_items(prev_d.input_item_ids)
                supporting = [
                    i for i in prev_d.input_item_ids if i in live and not mg.graph.is_tombstoned(i)
                ]
        inputs = list(dict.fromkeys(supporting + [f.id for f in new]))
        with mg.graph.derive(
            Operator.UPDATE_PROFILE,
            inputs=inputs,
            params={"field": field},
            operator_version=PROFILE_VERSION,
        ) as d:
            pb = PromptBuilder(
                f"profile_field:{field}",
                f"Update the user's {field} entry using the previous version and the new facts.",
            )
            prev_text = mg.read_text(prev) if prev is not None else None
            if prev is not None and prev_text is not None:
                pb.add_item("previous", prev.id, prev_text)
            for fact in new:
                pb.add_item("fact", fact.id, texts[fact.id])
            value = d.complete(mg.llm, pb.build()).text.strip()
            if not value:
                raise PipelineError("model returned an empty profile field")
            new_item = mg.emit(
                d,
                kind=ItemKind.PROFILE,
                text=value,
                user_id=user_id,
                session_id=None,
                origin=Origin.ASSISTANT,
                origin_ref=field,
            )
            created.append(new_item)
        if prev is not None:
            # Only the newest version is ever read. Keeping the old text would keep
            # data nobody needs, and forgetting would have to rederive a dead item.
            mg.graph.mark(prev.id, RETIRED)
            mg.text_store.delete(prev.store_key)
    return created


def rederive_field(
    mg: MemoryGraph,
    user_id: str,
    field: str,
    fact_ids: Sequence[str],
    *,
    item_id: str,
    extra_params: dict[str, object],
) -> MemoryItem | None:
    """Rebuild one profile field from exactly ``fact_ids``, with no previous version.

    Used after a forget: the old versions may carry forgotten data, so the field is
    regenerated from the facts that remain. Returns ``None`` if none are readable.
    """
    loaded = mg.graph.get_items(fact_ids)
    facts = [loaded[i] for i in fact_ids if i in loaded and mg.read_text(loaded[i]) is not None]
    if not facts:
        return None
    with mg.graph.derive(
        Operator.UPDATE_PROFILE,
        inputs=facts,
        params={"field": field, **extra_params},
        operator_version=PROFILE_VERSION,
    ) as d:
        pb = PromptBuilder(
            f"profile_field:{field}", f"Write the user's {field} entry from the facts below."
        )
        for fact in facts:
            text = mg.read_text(fact)
            assert text is not None
            pb.add_item("fact", fact.id, text)
        value = d.complete(mg.llm, pb.build()).text.strip()
        if not value:
            raise PipelineError("model returned an empty profile field")
        return mg.emit(
            d,
            kind=ItemKind.PROFILE,
            text=value,
            user_id=user_id,
            session_id=None,
            origin=Origin.ASSISTANT,
            origin_ref=field,
            item_id=item_id,
            status=ItemStatus.REDERIVED,
        )
