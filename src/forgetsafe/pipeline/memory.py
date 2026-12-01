"""MemoryGraph: the object applications create to store and recall memories."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from forgetsafe.lineage.capture import DerivationBuilder, make_item, record_item
from forgetsafe.lineage.graph import ForgetInProgress, LineageGraph
from forgetsafe.lineage.model import ItemKind, ItemStatus, MemoryItem, Origin, SubjectTag, new_ulid
from forgetsafe.pipeline import extractor, profile, retrieval, summarizer
from forgetsafe.pipeline.embedder import Embedder, index_item
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import LLM
from forgetsafe.stores.base import Store, TextStore, VectorStore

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
        self.lock_timeout = 30.0
        self._stores: dict[str, Store] = {
            text_store.name: text_store,
            vector_store.name: vector_store,
        }
        self._locks: dict[tuple[str, str], threading.RLock] = {}
        self._locks_mutex = threading.Lock()

    # ----- stores and writer safety ---------------------------------------------------

    def register_store(self, store: Store) -> None:
        """Make another physical store known so forgetting can reach it."""
        self._stores[store.name] = store

    def store_for(self, name: str) -> Store | None:
        """Return the registered store called ``name``, if any."""
        return self._stores.get(name)

    def stores(self) -> dict[str, Store]:
        """Return all registered stores by name."""
        return dict(self._stores)

    @contextmanager
    def guard(self, user_id: str) -> Iterator[None]:
        """Serialize writers for one user; a forget holds this for its whole run.

        Waits up to ``lock_timeout`` seconds, then fails cleanly instead of risking a
        derivation from items that are being forgotten.
        """
        with self._locks_mutex:
            lock = self._locks.setdefault((self.tenant_id, user_id), threading.RLock())
        if not lock.acquire(timeout=self.lock_timeout):
            raise ForgetInProgress("a forget request is running for this user; retry later")
        try:
            yield
        finally:
            lock.release()

    def _user_of(self, item_id: str) -> str:
        item = self.graph.get_item(item_id)
        if item is None:
            raise PipelineError(f"item {item_id} is unknown")
        return item.user_id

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
        with self.guard(user_id):
            return self._add_raw_locked(kind, user_id, session_id, text, origin, origin_ref)

    def _add_raw_locked(
        self,
        kind: ItemKind,
        user_id: str,
        session_id: str,
        text: str,
        origin: Origin,
        origin_ref: str | None,
    ) -> MemoryItem:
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
        with (
            self.guard(user_id),
            self.graph.derive("custom", inputs=list(derived_from), params={"step": "turn"}) as d,
        ):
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
        item_id: str | None = None,
        status: ItemStatus = ItemStatus.LIVE,
    ) -> MemoryItem:
        """Create a derived text item as an output of ``d`` and write its text.

        The cleanup hook is registered before the write so a failed derivation
        never leaves content behind that the graph does not know about. ``hash_content``
        replaces the text as the thing hashed into ``content_hash`` (used by caches, so
        they can be found by query hash without storing the query).
        """
        item_id = item_id or new_ulid()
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
            status=status,
        )
        d.output(item)
        d.on_rollback(lambda: self.text_store.delete(item_id))
        self.text_store.put(item_id, text)
        return item

    def index_item(self, item: MemoryItem) -> tuple[MemoryItem, MemoryItem]:
        """Embed and index ``item``; see :func:`forgetsafe.pipeline.embedder.index_item`."""
        with self.guard(item.user_id):
            return index_item(self, item)

    # ----- pipeline steps ----------------------------------------------------------

    def extract_facts(
        self, turn_ids: Sequence[str], context_ids: Sequence[str] = ()
    ) -> list[MemoryItem]:
        """Extract and index facts from items; see :func:`extractor.extract_facts`."""
        out: list[MemoryItem] = []
        for tid in turn_ids:
            with self.guard(self._user_of(tid)):
                out += extractor.extract_facts(self, [tid], list(context_ids))
        return out

    def summarize_session(
        self, user_id: str, session_id: str, inject_ids: Sequence[str] = ()
    ) -> MemoryItem | None:
        """Summarize one session; see :func:`summarizer.summarize_session`."""
        with self.guard(user_id):
            return summarizer.summarize_session(self, user_id, session_id, inject_ids)

    def rolling_summary(self, user_id: str, inject_ids: Sequence[str] = ()) -> MemoryItem | None:
        """Summarize across sessions; see :func:`summarizer.rolling_summary`."""
        with self.guard(user_id):
            return summarizer.rolling_summary(self, user_id, inject_ids)

    def update_profile(self, user_id: str, fact_ids: Sequence[str]) -> list[MemoryItem]:
        """Fold facts into the profile; see :func:`profile.update_profile`."""
        with self.guard(user_id):
            return profile.update_profile(self, user_id, fact_ids)

    def get_profile(self, user_id: str) -> dict[str, str]:
        """Return the current profile as ``{field: text}``."""
        return profile.get_profile(self, user_id)

    def retrieve(self, user_id: str, query: str, k: int = 5) -> list[retrieval.Memory]:
        """Return up to ``k`` live memories for ``query``; see :func:`retrieval.retrieve`."""
        return retrieval.retrieve(self, user_id, query, k)

    def answer(
        self, user_id: str, question: str, k: int = 5, *, record: bool = True
    ) -> retrieval.Answer:
        """Answer a question from memory; see :func:`retrieval.answer`."""
        with self.guard(user_id):
            return retrieval.answer(self, user_id, question, k, record=record)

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
