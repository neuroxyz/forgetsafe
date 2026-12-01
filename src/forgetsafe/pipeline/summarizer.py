"""Session summaries and rolling summaries across sessions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from forgetsafe.lineage.model import ItemKind, ItemStatus, MemoryItem, Operator, Origin
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import PromptBuilder

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph

SESSION_SUMMARY = "session"
ROLLING_SUMMARY = "rolling"
SUMMARY_VERSION = "1"

_LABELS = {
    ItemKind.RAW_TURN: "turn",
    ItemKind.TOOL_OUTPUT: "tool",
    ItemKind.DOCUMENT: "document",
    ItemKind.FACT: "fact",
    ItemKind.SUMMARY: "summary",
}


def _run(
    mg: MemoryGraph,
    sources: Sequence[MemoryItem],
    injected: Sequence[MemoryItem],
    *,
    scope: str,
    user_id: str,
    session_id: str | None,
    item_id: str | None = None,
    status: ItemStatus = ItemStatus.LIVE,
    extra_params: dict[str, object] | None = None,
) -> MemoryItem:
    with mg.graph.derive(
        Operator.SUMMARIZE,
        inputs=list(sources),
        params={"scope": scope, **(extra_params or {})},
        operator_version=SUMMARY_VERSION,
    ) as d:
        pb = PromptBuilder("summarize", "Summarize the material below in a few sentences.")
        for item in sources:
            text = mg.read_text(item)
            if text is None:
                raise PipelineError(f"item {item.id} is missing or forgotten")
            pb.add_item(_LABELS[item.kind], item.id, text)
        for item in injected:
            text = mg.read_text(item)
            if text is not None:
                # Shown to the model, so it is context even though it is no source.
                pb.add_item("profile" if item.kind is ItemKind.PROFILE else "memory", item.id, text)
        summary = d.complete(mg.llm, pb.build()).text.strip()
        if not summary:
            raise PipelineError("model returned an empty summary")
        return mg.emit(
            d,
            kind=ItemKind.SUMMARY,
            text=summary,
            user_id=user_id,
            session_id=session_id,
            origin=Origin.ASSISTANT,
            origin_ref=scope,
            item_id=item_id,
            status=status,
        )


def summarize_session(
    mg: MemoryGraph, user_id: str, session_id: str, inject_ids: Sequence[str] = ()
) -> MemoryItem | None:
    """Summarize a session's live turns, documents and facts; index the summary.

    Inputs are the session's items. ``inject_ids`` (a profile, retrieved memories)
    are shown to the model as well and recorded as context only. Returns ``None``
    for an empty session.
    """
    sources = mg.graph.find_items(
        mg.tenant_id,
        user_id,
        session_id=session_id,
        kinds=[ItemKind.RAW_TURN, ItemKind.TOOL_OUTPUT, ItemKind.DOCUMENT, ItemKind.FACT],
    )
    if not sources:
        return None
    injected = [i for i in mg.graph.get_items(inject_ids).values()]
    summary = _run(
        mg, sources, injected, scope=SESSION_SUMMARY, user_id=user_id, session_id=session_id
    )
    mg.index_item(summary)
    return summary


def rolling_summary(
    mg: MemoryGraph, user_id: str, inject_ids: Sequence[str] = ()
) -> MemoryItem | None:
    """Summarize all of a user's live session summaries into one cross-session summary.

    Built from the session summaries rather than from the previous rolling summary,
    so forgetting one session never leaves the others dependent on a tainted chain.
    """
    sources = [
        s
        for s in mg.graph.find_items(mg.tenant_id, user_id, kinds=[ItemKind.SUMMARY])
        if s.origin_ref == SESSION_SUMMARY
    ]
    if not sources:
        return None
    injected = [i for i in mg.graph.get_items(inject_ids).values()]
    return _run(mg, sources, injected, scope=ROLLING_SUMMARY, user_id=user_id, session_id=None)


def latest_rolling_summary(mg: MemoryGraph, user_id: str) -> MemoryItem | None:
    """Return the newest live rolling summary, if any."""
    rolls = [
        s
        for s in mg.graph.find_items(mg.tenant_id, user_id, kinds=[ItemKind.SUMMARY])
        if s.origin_ref == ROLLING_SUMMARY
    ]
    return rolls[-1] if rolls else None
