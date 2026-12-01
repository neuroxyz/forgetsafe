"""MemoryGraph: the object applications create to store and recall memories."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from forgetsafe.lineage.capture import DerivationBuilder, make_item, record_item
from forgetsafe.lineage.graph import LineageGraph
from forgetsafe.lineage.model import ItemKind, MemoryItem, Origin, SubjectTag
from forgetsafe.pipeline import extractor, profile, retrieval, summarizer
from forgetsafe.pipeline.embedder import Embedder, index_item
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import LLM
from forgetsafe.stores.base import TextStore, VectorStore

if TYPE_CHECKING:
    pass

_ROLES = {"user": Origin.USER, "assistant": Origin.ASSISTANT}


@dataclass
class SessionResult:
    """What :meth:`MemoryGraph.end_session` produced."""

    facts: list[MemoryItem] = field(default_factory=list)
    profile_items: list[MemoryItem] = field(default_factory=list)
    summary: MemoryItem | None = None
    rolling: MemoryItem | None = None


class MemoryGraph:
    """Text store + vector store + model + embedder, with lineage on every step."""

    def __init__(
        self,
        text_store: TextStore,
        vector_store: VectorStore,
        llm: LLM,
        embedder: Embedder,
        graph_db_url: str = "sqlite://",
        *,
        tenant_id: str = "default",
        index_kinds: Sequence[ItemKind] = (
            ItemKind.FACT,
            ItemKind.SUMMARY,
            ItemKind.DOCUMENT,
            ItemKind.TOOL_OUTPUT,
        ),
    ) -> None:
        """Wire the stores and models together; ``graph_db_url`` holds the lineage graph."""
        self.text_store = text_store
        self.vector_store = vector_store
        self.llm = llm
        self.embedder = embedder
        self.tenant_id = tenant_id
        self.index_kinds = tuple(index_kinds)
        self.graph = LineageGraph(graph_db_url)

    # ----- reading -----------------------------------------------------------------

    def read_text(self, item: MemoryItem | str) -> str | None:
        """Return an item's text, or ``None`` if it is unknown, forgotten or not text."""
        found = item if isinstance(item, MemoryItem) else self.graph.get_item(item)
        if (
            found is None
            or self.graph.is_tombstoned(found.id)
            or found.store != self.text_store.name
        ):
            return None
        return self.text_store.get(found.store_key)

    # ----- ingest ------------------------------------------------------------------

    def _add_raw(
        self,
        kind: ItemKind,
        user_id: str,
        session_id: str,
        text: str,
        origin: Origin,
        origin_ref: str | None,
    ) -> MemoryItem:
        from forgetsafe.lineage.model import new_ulid

        item_id = new_ulid()
        item = record_item(
            self.graph,
            kind=kind,
            tenant_id=self.tenant_id,
            user_id=user_id,
            session_id=session_id,
            content=text,
            store=self.text_store.name,
            store_key=item_id,
            item_id=item_id,
            origin=origin,
            origin_ref=origin_ref,
            subjects=extractor.pii_tags(self, text),
        )
        # Graph first: a row without content is harmless, content without a row
        # could never be found and forgotten.
        self.text_store.put(item_id, text)
        return item

    def add_turn(
        self,
        user_id: str,
        session_id: str,
        role: str,
        text: str,
        origin: Origin | None = None,
        origin_ref: str | None = None,
        *,
        derived_from: Sequence[str] = (),
    ) -> MemoryItem:
        """Store a conversation turn.

        ``derived_from`` links a stored assistant reply to the items it was
        produced from, for example the ``audit_item_id`` of an :class:`Answer`.
        """
        if role not in _ROLES:
            raise ValueError("role must be 'user' or 'assistant'")
        origin = origin or _ROLES[role]
        if not derived_from:
            return self._add_raw(ItemKind.RAW_TURN, user_id, session_id, text, origin, origin_ref)
        with self.graph.derive("custom", inputs=list(derived_from), params={"step": "turn"}) as d:
            item = self.emit(
                d,
                kind=ItemKind.RAW_TURN,
                text=text,
                user_id=user_id,
                session_id=session_id,
                origin=origin,
                origin_ref=origin_ref,
                subjects=extractor.pii_tags(self, text),
            )
        return item

    def add_tool_output(
        self, user_id: str, session_id: str, text: str, tool_name: str
    ) -> MemoryItem:
        """Store output returned by a tool; it is indexed for retrieval."""
        item = self._add_raw(
            ItemKind.TOOL_OUTPUT, user_id, session_id, text, Origin.TOOL, tool_name
        )
        self.index_item(item)
        return item

    def add_document(self, user_id: str, session_id: str, text: str, source: str) -> MemoryItem:
        """Store an imported document (``source`` is a URL or file name); it is indexed."""
        item = self._add_raw(ItemKind.DOCUMENT, user_id, session_id, text, Origin.IMPORT, source)
        self.index_item(item)
        return item

    # ----- helpers shared by pipeline steps -----------------------------------------

    def emit(
        self,
        d: DerivationBuilder,
        *,
        kind: ItemKind,
        text: str,
        user_id: str,
        session_id: str | None,
        origin: Origin = Origin.ASSISTANT,
        origin_ref: str | None = None,
        subjects: Sequence[SubjectTag] = (),
        hash_content: str | None = None,
    ) -> MemoryItem:
        """Create a derived text item as an output of ``d`` and write its text.

        The cleanup hook is registered before the write so a failed derivation
        never leaves content behind that the graph does not know about. ``hash_content``
        replaces the text as the thing hashed into ``content_hash`` (used by caches, so
        they can be found by query hash without storing the query).
        """
        from forgetsafe.lineage.model import new_ulid

        item_id = new_ulid()
        item = make_item(
            self.graph,
            kind=kind,
            tenant_id=self.tenant_id,
            user_id=user_id,
            session_id=session_id,
            content=text if hash_content is None else hash_content,
            store=self.text_store.name,
            store_key=item_id,
            item_id=item_id,
            origin=origin,
            origin_ref=origin_ref,
            subjects=subjects,
        )
        d.output(item)
        d.on_rollback(lambda: self.text_store.delete(item_id))
        self.text_store.put(item_id, text)
        return item

    def index_item(self, item: MemoryItem) -> tuple[MemoryItem, MemoryItem]:
        """Embed and index ``item``; see :func:`forgetsafe.pipeline.embedder.index_item`."""
        return index_item(self, item)

    # ----- pipeline steps ----------------------------------------------------------

    def extract_facts(
        self, turn_ids: Sequence[str], context_ids: Sequence[str] = ()
    ) -> list[MemoryItem]:
        """Extract and index facts from items; see :func:`extractor.extract_facts`."""
        return extractor.extract_facts(self, list(turn_ids), list(context_ids))

    def summarize_session(
        self, user_id: str, session_id: str, inject_ids: Sequence[str] = ()
    ) -> MemoryItem | None:
        """Summarize one session; see :func:`summarizer.summarize_session`."""
        return summarizer.summarize_session(self, user_id, session_id, inject_ids)

    def rolling_summary(self, user_id: str, inject_ids: Sequence[str] = ()) -> MemoryItem | None:
        """Summarize across sessions; see :func:`summarizer.rolling_summary`."""
        return summarizer.rolling_summary(self, user_id, inject_ids)

    def update_profile(self, user_id: str, fact_ids: Sequence[str]) -> list[MemoryItem]:
        """Fold facts into the profile; see :func:`profile.update_profile`."""
        return profile.update_profile(self, user_id, fact_ids)

    def get_profile(self, user_id: str) -> dict[str, str]:
        """Return the current profile as ``{field: text}``."""
        return profile.get_profile(self, user_id)

    def retrieve(self, user_id: str, query: str, k: int = 5) -> list[retrieval.Memory]:
        """Return up to ``k`` live memories for ``query``; see :func:`retrieval.retrieve`."""
        return retrieval.retrieve(self, user_id, query, k)

    def answer(self, user_id: str, question: str, k: int = 5) -> retrieval.Answer:
        """Answer a question from memory; see :func:`retrieval.answer`."""
        return retrieval.answer(self, user_id, question, k)

    def end_session(self, user_id: str, session_id: str) -> SessionResult:
        """Run the consolidation pipeline for a finished session.

        Extract facts from new sources, update the profile, summarize the session
        (with the profile injected into the prompt, hence recorded as context), then
        refresh the rolling summary.
        """
        result = SessionResult()
        result.facts = self.extract_facts(extractor.pending_source_ids(self, user_id, session_id))
        result.profile_items = self.update_profile(user_id, [f.id for f in result.facts])
        injected = [i.id for i in profile.current_profile_items(self, user_id).values()]
        result.summary = self.summarize_session(user_id, session_id, injected)
        result.rolling = self.rolling_summary(user_id)
        return result


__all__ = ["MemoryGraph", "PipelineError", "SessionResult"]
