"""Integration adapter for Mem0 (``mem0ai``, class ``mem0.Memory``).

:class:`ForgetSafeMem0` wraps a ``Memory`` instance. ``add``, ``update`` and ``delete``
go through Mem0 as usual and additionally record lineage (raw messages, extracted
memories, vectors, history rows). ``forget`` removes data through Mem0's own API and
then through the stores underneath it, because Mem0's delete is partial: it leaves the
old text in the SQLite ``history`` table, never touches the ``messages`` buffer and
only cleans the entity collection when it was opened in the current process.

Mem0 (and the Qdrant client it uses) is imported lazily, so importing this module needs
neither. Mem0 objects are typed ``Any`` on purpose: the library ships no type hints.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forgetsafe.forget.execute import ForgetResult
from forgetsafe.forget.execute import forget as run_forget
from forgetsafe.forget.plan import Action, ForgetPolicy
from forgetsafe.forget.resolve import (
    ForgetReason,
    ForgetRequest,
    ItemScope,
    Scope,
    SupersedeScope,
    UserScope,
)
from forgetsafe.lineage.capture import make_item, record_item
from forgetsafe.lineage.model import ULID_RE, ItemKind, ItemStatus, MemoryItem, Operator, Origin
from forgetsafe.pipeline.embedder import Embedder
from forgetsafe.pipeline.llm import LLM, Completion, Message, prompt_item_ids
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector

log = logging.getLogger("forgetsafe.integrations.mem0")

MEMORY_STORE = "mem0_memories"
VECTOR_STORE = "mem0_vectors"
HISTORY_STORE = "mem0_history"
MESSAGE_STORE = "mem0_messages"
ENTITY_STORE = "mem0_entities"
GRAPH_STORE = "mem0_graph"  # never registered: Mem0 graph memory is an external service

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ROLE_ORIGIN = {
    "user": Origin.USER,
    "assistant": Origin.ASSISTANT,
    "tool": Origin.TOOL,
    "system": Origin.IMPORT,
}
_MAX_BYTE_SCAN = 256 * 1024 * 1024


# ----- keys ---------------------------------------------------------------------------


def key_for_uuid(value: str) -> str:
    """Encode a Mem0 uuid as a 26-character key that is also a valid ForgetSafe item id.

    Vector hits must carry the id of their embedding item (the retrieval and
    verification code looks hits up in the graph by that value), and Mem0 chooses its
    own uuids, so the embedding item takes the id derived from the uuid.
    """
    n = uuid.UUID(value).int
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[n & 31])
        n >>= 5
    return "".join(reversed(chars))


def uuid_for_key(key: str) -> str | None:
    """Decode :func:`key_for_uuid`; ``None`` for keys that are not Mem0 ids."""
    if not ULID_RE.match(key):
        return None
    n = 0
    for ch in key:
        n = (n << 5) | _CROCKFORD.index(ch)
    return str(uuid.UUID(int=n))


def _owner(user_id: str | None, agent_id: str | None, run_id: str | None) -> str:
    if user_id:
        return user_id.strip()
    if agent_id:
        return f"agent:{agent_id.strip()}"
    if run_id:
        return f"run:{run_id.strip()}"
    raise ValueError("one of user_id, agent_id or run_id is required")


def _payload_owner(payload: Mapping[str, Any]) -> str | None:
    for key, prefix in (("user_id", ""), ("agent_id", "agent:"), ("run_id", "run:")):
        if payload.get(key):
            return f"{prefix}{payload[key]}"
    return None


# ----- access to Mem0's physical stores ---------------------------------------------------


def _iter_rows(store: Any, page: int = 256) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(id, payload)`` for every record of a Mem0 vector store."""
    client = getattr(store, "client", None)
    collection = getattr(store, "collection_name", None)
    if client is not None and collection is not None and hasattr(client, "scroll"):
        offset: Any = None
        while True:
            points, offset = client.scroll(
                collection_name=collection,
                limit=page,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                yield str(p.id), dict(p.payload or {})
            if offset is None:
                return
    else:
        listed = store.list(top_k=100_000)
        rows = listed[0] if listed and isinstance(listed[0], list) else listed
        for r in rows or []:
            yield str(r.id), dict(getattr(r, "payload", None) or {})


def _vacuum(conn: sqlite3.Connection) -> None:
    """Rebuild the file so freed pages (which still hold deleted bytes) disappear."""
    conn.commit()
    conn.execute("VACUUM")


def _file_contains(paths: Iterable[Path], needles: Sequence[str]) -> bool:
    encoded = [n.encode("utf-8") for n in needles if n.strip()]
    if not encoded:
        return False
    for path in paths:
        try:
            if path.stat().st_size > _MAX_BYTE_SCAN:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if any(n in data for n in encoded):
            return True
    return False


class _Backend:
    """Everything the adapters need from a ``mem0.Memory``, looked up fresh each time.

    ``Memory.reset()`` replaces its vector store and history database, so nothing here
    caches them.
    """

    def __init__(self, memory: Any) -> None:
        self.memory = memory
        self.gaps: list[str] = []

    # --- vector store ---------------------------------------------------------------

    @property
    def vs(self) -> Any:
        return self.memory.vector_store

    def local_qdrant_files(self) -> list[Path] | None:
        """``storage.sqlite`` files of an on-disk local Qdrant, or ``None`` for anything else."""
        inner = getattr(getattr(self.vs, "client", None), "_client", None)
        if inner is None or type(inner).__name__ != "QdrantLocal":
            return None
        if not getattr(inner, "persistent", False):
            return []
        return sorted((Path(inner.location) / "collection").glob("*/storage.sqlite"))

    def is_local_qdrant(self) -> bool:
        return self.local_qdrant_files() is not None

    def point_text(self, point_id: str) -> str | None:
        point = self.vs.get(vector_id=point_id)
        if point is None:
            return None
        data = (point.payload or {}).get("data")
        return data if isinstance(data, str) else ""

    def vector_exists(self, point_id: str) -> bool:
        return bool(self.vs.get(vector_id=point_id) is not None)

    # --- history database -------------------------------------------------------------

    @contextmanager
    def history(self) -> Iterator[sqlite3.Connection | None]:
        """The shared history connection under Mem0's own lock, with secure_delete on."""
        db = getattr(self.memory, "db", None)
        conn = getattr(db, "connection", None)
        if conn is None:
            yield None
            return
        with getattr(db, "_lock", None) or nullcontext():
            before = conn.execute("PRAGMA secure_delete").fetchone()[0]
            conn.execute("PRAGMA secure_delete=ON")
            try:
                yield conn
            finally:
                conn.execute(f"PRAGMA secure_delete={int(before)}")

    def history_path(self) -> Path | None:
        path = getattr(getattr(self.memory, "db", None), "db_path", None)
        if not path or path == ":memory:" or not Path(path).exists():
            return None
        return Path(path)

    def purge_history(self, memory_id: str) -> list[str]:
        """Delete every history row of a memory; return the texts they held."""
        with self.history() as conn:
            if conn is None:
                return []
            rows = conn.execute(
                "SELECT old_memory, new_memory FROM history WHERE memory_id = ?", (memory_id,)
            ).fetchall()
            if rows:
                conn.execute("DELETE FROM history WHERE memory_id = ?", (memory_id,))
                _vacuum(conn)
        return [t for row in rows for t in row if isinstance(t, str)]

    def purge_history_rows(self, row_id: str) -> str | None:
        """Delete one history row by id; return its text."""
        with self.history() as conn:
            if conn is None:
                return None
            row = conn.execute(
                "SELECT old_memory, new_memory FROM history WHERE id = ?", (row_id,)
            ).fetchone()
            if row is not None:
                conn.execute("DELETE FROM history WHERE id = ?", (row_id,))
                _vacuum(conn)
        return None if row is None else str(row[1] or row[0] or "")

    def history_rows(self, memory_id: str | None = None) -> list[dict[str, Any]]:
        with self.history() as conn:
            if conn is None:
                return []
            sql = "SELECT id, memory_id, old_memory, new_memory FROM history"
            rows = conn.execute(
                sql + (" WHERE memory_id = ?" if memory_id else ""),
                (memory_id,) if memory_id else (),
            ).fetchall()
        return [{"id": r[0], "memory_id": r[1], "old": r[2], "new": r[3]} for r in rows]

    # --- messages buffer ----------------------------------------------------------------

    def message_rows(self, scope: str | None) -> list[tuple[str, str | None, str | None]]:
        with self.history() as conn:
            if conn is None:
                return []
            sql = "SELECT id, role, content FROM messages"
            args: tuple[Any, ...] = ()
            if scope is not None:
                sql += " WHERE session_scope = ?"
                args = (scope,)
            rows = conn.execute(sql + " ORDER BY rowid", args).fetchall()
        return [(str(r[0]), r[1], r[2]) for r in rows]

    def purge_message(self, row_id: str) -> str | None:
        with self.history() as conn:
            if conn is None:
                return None
            row = conn.execute("SELECT content FROM messages WHERE id = ?", (row_id,)).fetchone()
            if row is not None:
                conn.execute("DELETE FROM messages WHERE id = ?", (row_id,))
                _vacuum(conn)
        return None if row is None else str(row[0] or "")

    # --- entity collection --------------------------------------------------------------

    def entity_store(self) -> Any | None:
        """Mem0's entity collection, opened even if this process never used it."""
        try:
            return self.memory.entity_store
        except Exception:
            log.warning("mem0 entity store is not reachable")
            return None

    def unlink_entities(self, memory_id: str) -> bool:
        """Strip a memory id from entity records, deleting records left without a link.

        Mem0 does this itself but only when the entity collection was opened earlier in the
        same process, so a restart in between leaves the entity text behind.
        Returns False when the entity collection could not be cleaned.
        """
        store = self.entity_store()
        if store is None:
            return False
        for row_id, payload in list(_iter_rows(store)):
            linked = payload.get("linked_memory_ids")
            if not isinstance(linked, list) or memory_id not in linked:
                continue
            remaining = [m for m in linked if m != memory_id]
            if not remaining:
                store.delete(vector_id=row_id)
                continue
            new_payload = {**payload, "linked_memory_ids": remaining}
            try:
                store.update(vector_id=row_id, vector=None, payload=new_payload)
            except Exception:
                vec = self.memory.embedding_model.embed(str(payload.get("data", "")), "update")
                store.update(vector_id=row_id, vector=vec, payload=new_payload)
        return True

    # --- physical removal -------------------------------------------------------------------

    def vacuum_local_qdrant(self) -> bool:
        files = self.local_qdrant_files()
        if files is None:
            return False
        for path in files:
            conn = sqlite3.connect(str(path), timeout=10)
            try:
                conn.execute("PRAGMA secure_delete=ON")
                _vacuum(conn)
            finally:
                conn.close()
        return True

    def purge_memory(self, memory_id: str) -> DeleteResult:
        """Delete a memory through Mem0, then everything Mem0 leaves behind.

        Idempotent: a repeat after a crash finds nothing left to do and still reports
        the state of the physical stores.
        """
        texts: list[str] = []
        text = self.point_text(memory_id)
        if text is not None:
            texts.append(text)
            try:
                self.memory.delete(memory_id)  # Mem0's own API: vector, history event, entities
            except ValueError:
                pass  # removed concurrently
            if self.vector_exists(memory_id):
                self.vs.delete(vector_id=memory_id)
        texts += self.purge_history(memory_id)  # includes the DELETE event Mem0 just wrote
        entities_ok = self.unlink_entities(memory_id)
        notes: list[str] = []
        if not entities_ok:
            notes.append("entity collection could not be cleaned")
        removed = entities_ok
        if self.vacuum_local_qdrant():
            # Only the Qdrant files are byte-scanned: history.db legitimately still holds
            # the source messages at this point, and it was rebuilt by VACUUM above.
            if _file_contains(self.local_qdrant_files() or [], texts):
                removed = False
                notes.append("deleted bytes are still present in a storage file")
        else:
            removed = False
            notes.append("vector store is not an on-disk local Qdrant: physical removal unproven")
        return DeleteResult(
            removed, "; ".join(notes) or "removed through mem0 and underlying stores"
        )


# ----- ForgetSafe store adapters -------------------------------------------------------


class _AdapterBase:
    """Shared behaviour: tracking of deletions that are not yet proven physical."""

    name = ""

    def __init__(self, backend: _Backend) -> None:
        self._b = backend
        self._pending: set[str] = set()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Hard delete only where the files can be inspected (an on-disk local Qdrant)."""
        return StoreCapabilities(
            supports_hard_delete=self._b.is_local_qdrant(),
            requires_compaction=False,
            has_backups=False,
        )

    def _record(self, key: str, res: DeleteResult) -> DeleteResult:
        if res.physically_removed:
            self._pending.discard(key)
        else:
            self._pending.add(key)
        return res

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys whose removal was not proven physical."""
        return frozenset(self._pending)

    def residual_risk(self) -> str:
        """Gaps Mem0 itself cannot close for this store."""
        if self._b.is_local_qdrant():
            return ""
        return "vector store is not an on-disk local Qdrant; deletion cannot be inspected"


class Mem0MemoryStore(_AdapterBase):
    """Memory texts, which Mem0 keeps in the ``data`` field of vector payloads.

    ``delete`` goes through ``Memory.delete`` and then removes what that leaves behind.
    """

    name = MEMORY_STORE

    def put(self, key: str, text: str) -> None:
        """Not supported: memories are created by ``Memory.add`` only."""
        raise NotImplementedError("mem0 memories are written by Memory.add")

    def get(self, key: str) -> str | None:
        """Return the memory text for an encoded Mem0 id."""
        mid = uuid_for_key(key)
        return None if mid is None else self._b.point_text(mid)

    def exists(self, key: str) -> bool:
        """Return whether the memory is still in the vector store."""
        mid = uuid_for_key(key)
        return mid is not None and self._b.vector_exists(mid)

    def delete(self, key: str) -> DeleteResult:
        """Delete through Mem0 and its underlying stores; unknown keys are a no-op."""
        mid = uuid_for_key(key)
        if mid is None:
            return DeleteResult(True, "not a mem0 key")
        return self._record(key, self._b.purge_memory(mid))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys of memories whose text, or any other payload string, matches."""
        for row_id, payload in _iter_rows(self._b.vs):
            extra = " ".join(
                str(v) for k, v in payload.items() if k != "data" and isinstance(v, str)
            )
            data = payload.get("data")
            if (isinstance(data, str) and predicate(data)) or (extra and predicate(extra)):
                yield key_for_uuid(row_id)


class Mem0VectorStore(_AdapterBase):
    """The same Qdrant points seen as vectors; deleting a vector deletes its memory."""

    name = VECTOR_STORE

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Not supported: vectors are written by ``Memory.add``."""
        raise NotImplementedError("mem0 vectors are written by Memory.add")

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored vector (Qdrant only)."""
        mid = uuid_for_key(key)
        client = getattr(self._b.vs, "client", None)
        if mid is None or client is None or not hasattr(client, "retrieve"):
            return None
        found = client.retrieve(
            collection_name=self._b.vs.collection_name, ids=[mid], with_vectors=True
        )
        if not found:
            return None
        vec = found[0].vector
        vec = vec.get("") if isinstance(vec, dict) else vec
        return None if vec is None else np.asarray(vec, dtype=np.float32)

    def exists(self, key: str) -> bool:
        """Return whether the point is still in the vector store."""
        mid = uuid_for_key(key)
        return mid is not None and self._b.vector_exists(mid)

    def delete(self, key: str) -> DeleteResult:
        """Delete the point (and, through Mem0, its memory and history)."""
        mid = uuid_for_key(key)
        if mid is None:
            return DeleteResult(True, "not a mem0 key")
        return self._record(key, self._b.purge_memory(mid))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield nothing: the text of a point is scanned through the memory store."""
        return iter(())

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Nearest points, keyed by the encoded Mem0 id."""
        hits = self._b.vs.search(
            query="", vectors=[float(x) for x in np.asarray(vector)], top_k=k, filters=None
        )
        return [SearchHit(key_for_uuid(str(h.id)), float(h.score)) for h in hits]

    def compact(self) -> int:
        """Rebuild local Qdrant files so freed pages are gone; return keys finalized."""
        done = len(self._pending) if self._b.vacuum_local_qdrant() else 0
        if done:
            self._pending.clear()
        return done


class Mem0HistoryStore(_AdapterBase):
    """Mem0's SQLite ``history`` table, which keeps old and new memory text for ever."""

    name = HISTORY_STORE

    @property
    def capabilities(self) -> StoreCapabilities:
        """Rows are deleted with secure_delete and the file is rebuilt."""
        return StoreCapabilities(True, False, False)

    def residual_risk(self) -> str:
        """None inside the file after VACUUM."""
        return ""

    def exists(self, key: str) -> bool:
        """Return whether the history row is still present."""
        rid = uuid_for_key(key)
        return rid is not None and any(r["id"] == rid for r in self._b.history_rows())

    def delete(self, key: str) -> DeleteResult:
        """Delete one history row and rebuild the database file."""
        rid = uuid_for_key(key)
        if rid is None:
            return DeleteResult(True, "not a mem0 key")
        self._b.purge_history_rows(rid)
        return self._record(key, DeleteResult(True, "row purged and database file rebuilt"))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield ids of rows whose old or new memory text matches."""
        for row in self._b.history_rows():
            if any(isinstance(t, str) and predicate(t) for t in (row["new"], row["old"])):
                yield key_for_uuid(row["id"])


class Mem0MessageStore(_AdapterBase):
    """Mem0's SQLite ``messages`` table: the last 10 raw messages per session scope."""

    name = MESSAGE_STORE

    @property
    def capabilities(self) -> StoreCapabilities:
        """Rows are deleted with secure_delete and the file is rebuilt."""
        return StoreCapabilities(True, False, False)

    def residual_risk(self) -> str:
        """None inside the file after VACUUM."""
        return ""

    def exists(self, key: str) -> bool:
        """Return whether the message row is still buffered."""
        rid = uuid_for_key(key)
        return rid is not None and any(r[0] == rid for r in self._b.message_rows(None))

    def delete(self, key: str) -> DeleteResult:
        """Delete one buffered message; a message that was never buffered is a no-op."""
        rid = uuid_for_key(key)
        if rid is None:
            return DeleteResult(True, "not a mem0 key")
        self._b.purge_message(rid)
        return self._record(key, DeleteResult(True, "row purged and database file rebuilt"))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield ids of buffered messages whose content matches."""
        for rid, _role, content in self._b.message_rows(None):
            if isinstance(content, str) and predicate(content):
                yield key_for_uuid(rid)


class Mem0EntityStore(_AdapterBase):
    """Mem0's ``<collection>_entities`` collection: entity text linked to memory ids.

    Registered so verification scans it. Records are removed through memory deletion
    (they have no lineage items of their own because one record can link many memories).
    """

    name = ENTITY_STORE

    def exists(self, key: str) -> bool:
        """Return whether an entity record with this encoded id exists."""
        rid = uuid_for_key(key)
        store = self._b.entity_store()
        return rid is not None and store is not None and store.get(vector_id=rid) is not None

    def delete(self, key: str) -> DeleteResult:
        """Delete one entity record (used when verification traced a stray one)."""
        rid = uuid_for_key(key)
        store = self._b.entity_store()
        if rid is None or store is None:
            return DeleteResult(False, "entity collection unreachable")
        store.delete(vector_id=rid)
        return self._record(key, DeleteResult(self._b.vacuum_local_qdrant(), "record deleted"))

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield ids of entity records whose text matches."""
        store = self._b.entity_store()
        if store is None:
            return
        for row_id, payload in _iter_rows(store):
            data = payload.get("data")
            if isinstance(data, str) and predicate(data):
                yield key_for_uuid(row_id)


# ----- adapters from Mem0's models to ForgetSafe's protocols ------------------------------


class Mem0Embedder:
    """Mem0's embedder as a ForgetSafe :class:`Embedder`."""

    def __init__(self, memory: Any) -> None:
        """Wrap ``memory.embedding_model``."""
        self._memory = memory
        self.model_id = type(memory.embedding_model).__name__
        vcfg = memory.config.vector_store.config
        dims = (
            vcfg.get("embedding_model_dims")
            if isinstance(vcfg, dict)
            else vcfg.embedding_model_dims
        )
        self.dim = int(dims or 0)

    def embed(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        """Embed with the search action, as Mem0 does for queries."""
        return [
            np.asarray(self._memory.embedding_model.embed(t, "search"), dtype=np.float32)
            for t in texts
        ]


class Mem0LLM:
    """Mem0's chat model as a ForgetSafe :class:`LLM`, used only by verification."""

    def __init__(self, memory: Any) -> None:
        """Wrap ``memory.llm``."""
        self._memory = memory
        self.model_id = type(memory.llm).__name__

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        """Run the chat through ``memory.llm.generate_response``."""
        text = self._memory.llm.generate_response(
            messages=[{"role": m.role, "content": m.content} for m in messages]
        )
        return Completion(str(text), prompt_item_ids(messages), self.model_id)


# ----- the wrapper ---------------------------------------------------------------------


def _scope_string(user_id: str | None, agent_id: str | None, run_id: str | None) -> str | None:
    try:
        main = importlib.import_module("mem0.memory.main")
        return str(
            main._build_session_scope({"user_id": user_id, "agent_id": agent_id, "run_id": run_id})
        )
    except (ImportError, AttributeError):
        return None


def _default_policy() -> ForgetPolicy:
    # Mem0 builds its extraction prompt internally, so a memory cannot be rebuilt
    # from clean inputs: derived memories are deleted, never rederived.
    return ForgetPolicy(
        actions={
            ItemKind.FACT: Action.DELETE,
            ItemKind.SUMMARY: Action.DELETE,
            ItemKind.PROFILE: Action.DELETE,
        }
    )


class ForgetSafeMem0:
    """A ``mem0.Memory`` with lineage capture and certified deletion.

    Unknown attributes (``search``, ``get``, ``get_all``, ``history`` ...) are passed
    through to the wrapped ``Memory``. ``AsyncMemory`` is not supported.

    By default lineage is input-only: an extracted memory depends on the messages of the
    ``add`` call. Mem0 also shows the extraction model the closest existing memories and
    the last buffered messages of the session; with ``capture_prompt_context=True`` these
    are recorded as context, so forgetting any of them also deletes memories extracted
    while they were visible (safer, but it deletes more).
    """

    def __init__(
        self,
        memory: Any,
        *,
        tenant_id: str = "default",
        graph_db_url: str = "sqlite://",
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        capture_prompt_context: bool = False,
    ) -> None:
        """Wrap ``memory``; ``llm`` and ``embedder`` default to Mem0's own (verification only)."""
        self.memory = memory
        self._b = _Backend(memory)
        self.capture_prompt_context = capture_prompt_context
        self.graph_memory = bool(
            getattr(memory, "enable_graph", False) or getattr(memory, "graph", None) is not None
        )
        self.mg = MemoryGraph(
            Mem0MemoryStore(self._b),
            Mem0VectorStore(self._b),
            llm or Mem0LLM(memory),
            embedder or Mem0Embedder(memory),
            graph_db_url,
            tenant_id=tenant_id,
        )
        for store in (
            Mem0HistoryStore(self._b),
            Mem0MessageStore(self._b),
            Mem0EntityStore(self._b),
        ):
            self.mg.register_store(store)
        self._local = threading.local()
        if capture_prompt_context:
            self._hook_prompt_context()

    def __getattr__(self, name: str) -> Any:
        """Pass everything else (``search``, ``get_all``, ``history`` ...) to ``Memory``."""
        if name in ("memory", "_b", "mg"):
            raise AttributeError(name)
        return getattr(self.memory, name)

    # ----- prompt context ---------------------------------------------------------------

    def _hook_prompt_context(self) -> None:
        vs, db = self.memory.vector_store, self.memory.db
        search, last = vs.search, db.get_last_messages

        def seen_search(*args: Any, **kwargs: Any) -> Any:
            hits = search(*args, **kwargs)
            bucket = getattr(self._local, "context", None)
            if bucket is not None:
                bucket["memories"] += [str(h.id) for h in hits]
            return hits

        def seen_last(*args: Any, **kwargs: Any) -> Any:
            rows = last(*args, **kwargs)
            bucket = getattr(self._local, "context", None)
            if bucket is not None:
                bucket["messages"] += [r.get("content") or "" for r in rows]
            return rows

        vs.search, db.get_last_messages = seen_search, seen_last

    def _context_items(self, owner: str, bucket: Mapping[str, list[str]]) -> list[str]:
        g = self.mg.graph
        found: list[str] = []
        for mid in bucket["memories"]:
            item_id = g.item_for_key(MEMORY_STORE, key_for_uuid(mid))
            if item_id:
                found.append(item_id)
        for content in bucket["messages"]:
            found += [
                i.id
                for i in g.find_items(
                    self.mg.tenant_id,
                    owner,
                    kinds=[ItemKind.RAW_TURN],
                    content_hash=g.hash_value(self.mg.tenant_id, content),
                )
            ]
        return list(dict.fromkeys(i for i in found if not g.is_tombstoned(i)))

    # ----- add ----------------------------------------------------------------------------

    def add(
        self,
        messages: Any,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        infer: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Call ``Memory.add`` and record lineage.

        The result is Mem0's, with an extra ``"forgetsafe"`` key holding
        ``raw_item_ids`` (one per message) and ``memory_item_ids`` (memory uuid to item id).
        Writers are serialized per owner against a running forget.
        """
        owner = _owner(user_id, agent_id, run_id)
        msgs = self._normalize(messages)
        scope = _scope_string(user_id, agent_id, run_id)
        with self.mg.guard(owner):
            before = {r[0] for r in self._b.message_rows(scope)}
            self._local.context = {"memories": [], "messages": []}
            try:
                result = self.memory.add(
                    messages,
                    user_id=user_id,
                    agent_id=agent_id,
                    run_id=run_id,
                    metadata=metadata,
                    infer=infer,
                    **kwargs,
                )
                bucket = self._local.context
            finally:
                self._local.context = None
            added = [
                (str(r["id"]), str(r.get("memory", "")))
                for r in result.get("results", [])
                if r.get("event") == "ADD"
            ]
            try:
                info = self._record_add(
                    owner,
                    run_id,
                    msgs,
                    added,
                    scope,
                    before,
                    infer,
                    self._context_items(owner, bucket) if self.capture_prompt_context else [],
                )
            except BaseException:
                # Content without a lineage record could never be found and forgotten.
                for mid, _ in added:
                    self._b.purge_memory(mid)
                raise
        result["forgetsafe"] = info
        out: dict[str, Any] = result
        return out

    @staticmethod
    def _normalize(messages: Any) -> list[dict[str, Any]]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        if isinstance(messages, dict):
            return [messages]
        return [m for m in messages if isinstance(m, dict)]

    def _record_add(
        self,
        owner: str,
        run_id: str | None,
        msgs: list[dict[str, Any]],
        added: list[tuple[str, str]],
        scope: str | None,
        before: set[str],
        infer: bool,
        context: list[str],
    ) -> dict[str, Any]:
        g, tenant = self.mg.graph, self.mg.tenant_id
        rows = [r for r in self._b.message_rows(scope) if r[0] not in before]
        raws: list[MemoryItem] = []
        for m in msgs:
            content = m.get("content")
            if not isinstance(content, str):
                continue
            match = next((r for r in rows if r[1] == m.get("role") and r[2] == content), None)
            if match is not None:
                rows.remove(match)
            # A message Mem0 did not buffer (infer=False, evicted) has no physical copy:
            # it still anchors the lineage, under a key that decodes to no row.
            key = key_for_uuid(match[0] if match else str(uuid.uuid4()))
            raws.append(
                record_item(
                    g,
                    kind=ItemKind.RAW_TURN,
                    tenant_id=tenant,
                    user_id=owner,
                    session_id=run_id,
                    content=content,
                    store=MESSAGE_STORE,
                    store_key=key,
                    origin=_ROLE_ORIGIN.get(str(m.get("role")), Origin.USER),
                )
            )
        facts: dict[str, MemoryItem] = {}
        if added:
            with g.derive(
                Operator.CUSTOM,
                inputs=raws,
                context=context,
                params={"step": "mem0_extract", "infer": infer},
            ) as d:
                for mid, text in added:
                    facts[mid] = d.output(self._fact(owner, run_id, mid, text))
        for mid, fact in facts.items():
            self._track_vector(fact, mid)
            self._track_history(fact, mid)
        if self.graph_memory:
            self._flag_graph_gap(owner, run_id, raws)
        return {
            "raw_item_ids": [r.id for r in raws],
            "memory_item_ids": {mid: f.id for mid, f in facts.items()},
        }

    def _fact(self, owner: str, run_id: str | None, mid: str, text: str) -> MemoryItem:
        return make_item(
            self.mg.graph,
            kind=ItemKind.FACT,
            tenant_id=self.mg.tenant_id,
            user_id=owner,
            session_id=run_id,
            content=text,
            store=MEMORY_STORE,
            store_key=key_for_uuid(mid),
            origin=Origin.ASSISTANT,
        )

    def _track_vector(self, fact: MemoryItem, mid: str) -> None:
        g, key = self.mg.graph, key_for_uuid(mid)
        emb_item = make_item(
            g,
            kind=ItemKind.EMBEDDING,
            tenant_id=fact.tenant_id,
            user_id=fact.user_id,
            session_id=fact.session_id,
            content=f"vec:{key}",  # the vector itself is not read back
            store=VECTOR_STORE,
            store_key=key,
            item_id=key,
            origin=Origin.ASSISTANT,
        )
        with g.derive(
            Operator.EMBED,
            inputs=[fact],
            context=[fact],
            model_id=self.mg.embedder.model_id,
            params={"dim": self.mg.embedder.dim},
        ) as d:
            d.output(emb_item)
        entry = make_item(
            g,
            kind=ItemKind.INDEX_ENTRY,
            tenant_id=fact.tenant_id,
            user_id=fact.user_id,
            session_id=fact.session_id,
            content=key,
            store=VECTOR_STORE,
            store_key=key,
            origin=Origin.ASSISTANT,
        )
        with g.derive(Operator.INDEX, inputs=[emb_item], params={"index": VECTOR_STORE}) as d2:
            d2.output(entry)

    def _track_history(self, fact: MemoryItem, mid: str) -> None:
        g = self.mg.graph
        new = [
            r
            for r in self._b.history_rows(mid)
            if g.item_for_key(HISTORY_STORE, key_for_uuid(r["id"])) is None
        ]
        if not new:
            return
        with g.derive(Operator.CUSTOM, inputs=[fact], params={"step": "mem0_history"}) as d:
            for r in new:
                d.output(
                    make_item(
                        g,
                        kind=ItemKind.CACHE_ENTRY,
                        tenant_id=fact.tenant_id,
                        user_id=fact.user_id,
                        session_id=fact.session_id,
                        content=r["new"] or r["old"] or "",
                        store=HISTORY_STORE,
                        store_key=key_for_uuid(r["id"]),
                        origin=Origin.ASSISTANT,
                    )
                )

    def _flag_graph_gap(self, owner: str, run_id: str | None, raws: list[MemoryItem]) -> None:
        # Graph memory lives in an external service (Neo4j and similar) that is neither
        # reachable nor registered here; an item in an unregistered store makes every
        # certificate for it INCOMPLETE instead of silently claiming success.
        g = self.mg.graph
        with g.derive(Operator.CUSTOM, inputs=raws, params={"step": "mem0_graph"}) as d:
            d.output(
                make_item(
                    g,
                    kind=ItemKind.CACHE_ENTRY,
                    tenant_id=self.mg.tenant_id,
                    user_id=owner,
                    session_id=run_id,
                    content="graph relations",
                    store=GRAPH_STORE,
                    store_key=key_for_uuid(str(uuid.uuid4())),
                    origin=Origin.ASSISTANT,
                )
            )

    # ----- adopting memories Mem0 created outside the wrapper ---------------------------

    def adopt_existing(
        self,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
    ) -> list[str]:
        """Record lineage items for memories ForgetSafe has not seen; return their item ids.

        Needed once for data written before the wrapper was installed. Raw messages of
        such memories are unknown, so the memories become roots of the lineage.
        """
        g = self.mg.graph
        adopted: list[str] = []
        for row_id, payload in _iter_rows(self._b.vs):
            owner = _payload_owner(payload)
            if owner is None or not self._matches(payload, user_id, agent_id, run_id):
                continue
            if g.item_for_key(MEMORY_STORE, key_for_uuid(row_id)) is not None:
                continue
            with self.mg.guard(owner):
                fact = record_item(
                    g,
                    kind=ItemKind.FACT,
                    tenant_id=self.mg.tenant_id,
                    user_id=owner,
                    session_id=payload.get("run_id"),
                    content=str(payload.get("data", "")),
                    store=MEMORY_STORE,
                    store_key=key_for_uuid(row_id),
                    origin=Origin.IMPORT,
                    origin_ref="mem0-existing",
                )
                self._track_vector(fact, row_id)
                self._track_history(fact, row_id)
            adopted.append(fact.id)
        return adopted

    @staticmethod
    def _matches(
        payload: Mapping[str, Any], user_id: str | None, agent_id: str | None, run_id: str | None
    ) -> bool:
        return all(
            want is None or payload.get(key) == want
            for key, want in (("user_id", user_id), ("agent_id", agent_id), ("run_id", run_id))
        )

    def item_id_for_memory(self, memory_id: str) -> str | None:
        """Return the lineage item id of a Mem0 memory uuid, if recorded."""
        return self.mg.graph.item_for_key(MEMORY_STORE, key_for_uuid(memory_id))

    # ----- update -------------------------------------------------------------------------

    def update(
        self,
        memory_id: str,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        scrub_history: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Call ``Memory.update`` and keep the lineage current.

        Mem0 keeps the superseded text in the history table. With ``scrub_history=True``
        that text is erased from the memory's history rows (the rows stay, without it).
        Entity records of the old text are cleaned even if Mem0 would skip it.
        """
        payload = self._b.vs.get(vector_id=memory_id)
        if payload is None:
            raise ValueError(f"Memory with id {memory_id} not found")
        previous = str((payload.payload or {}).get("data", ""))
        owner = _payload_owner(payload.payload or {}) or "unknown"
        fact_id = self.item_id_for_memory(memory_id)
        if fact_id is None:
            self.adopt_existing()
            fact_id = self.item_id_for_memory(memory_id)
        with self.mg.guard(owner):
            changed = text is not None and text != previous
            if changed:
                self._b.unlink_entities(memory_id)
            result: dict[str, Any] = self.memory.update(
                memory_id, text=text, metadata=metadata, **kwargs
            )
            fact = self.mg.graph.get_item(fact_id) if fact_id else None
            if fact is not None and changed and text is not None:
                g = self.mg.graph
                g.set_item_content(fact.id, g.hash_value(fact.tenant_id, text), ItemStatus.LIVE)
                self._track_history(fact, memory_id)
            if changed and scrub_history:
                self._scrub_history(memory_id, previous)
        return result

    def _scrub_history(self, memory_id: str, old_text: str) -> None:
        with self._b.history() as conn:
            if conn is None:
                return
            conn.execute(
                "UPDATE history SET old_memory = NULL WHERE memory_id = ? AND old_memory = ?",
                (memory_id, old_text),
            )
            conn.execute(
                "UPDATE history SET new_memory = NULL WHERE memory_id = ? AND new_memory = ?",
                (memory_id, old_text),
            )
            _vacuum(conn)

    # ----- delete -------------------------------------------------------------------------

    def delete(self, memory_id: str, *, include_sources: bool = False) -> dict[str, Any]:
        """Delete one memory with a certificate.

        Mem0's ``delete`` leaves the old text in history and the source messages in the
        buffer. This forgets the memory with everything derived from it; verification
        will report the buffered source message if it still carries the same content.
        ``include_sources=True`` also forgets the raw messages it came from, and with them
        every other memory extracted from those messages.
        """
        if self.item_id_for_memory(memory_id) is None:
            if not self._b.vector_exists(memory_id):
                raise ValueError(f"Memory with id {memory_id} not found")
            self.adopt_existing()
        item_id = self.item_id_for_memory(memory_id)
        assert item_id is not None
        item = self.mg.graph.get_item(item_id)
        assert item is not None
        ids = [item_id]
        if include_sources:
            d = self.mg.graph.derivation_for_output(item_id)
            ids += list(d.input_item_ids) if d is not None else []
        res = self.forget(
            ItemScope(ids=ids), user_id=item.user_id, reason=ForgetReason.USER_REQUEST
        )
        return {
            "message": "Memory deleted successfully!",
            "forgetsafe": {"request_id": res.request_id, "certificate": res.certificate},
        }

    def delete_all(
        self,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete every memory of the given scope with a certificate.

        With only ``user_id`` this is account erasure: raw messages, memories, vectors and
        history rows of the user are all forgotten. With an agent or run scope only the
        matching memories and what derives from them are.
        """
        owner = _owner(user_id, agent_id, run_id)
        self.adopt_existing(user_id, agent_id, run_id)
        scope: Scope
        if user_id and not agent_id and not run_id:
            scope = UserScope()
        else:
            g = self.mg.graph
            ids = [
                i.id
                for i in g.find_items(self.mg.tenant_id, owner, kinds=[ItemKind.FACT])
                if run_id is None or i.session_id == run_id
            ]
            if not ids:
                return {"message": "Memories deleted successfully!", "forgetsafe": None}
            scope = ItemScope(ids=ids)
        res = self.forget(scope, user_id=owner, reason=ForgetReason.USER_REQUEST)
        return {
            "message": "Memories deleted successfully!",
            "forgetsafe": {"request_id": res.request_id, "certificate": res.certificate},
        }

    def reset(self) -> list[ForgetResult]:
        """Forget every known owner, then reset Mem0 and the entity collection.

        ``Memory.reset`` drops the history tables and recreates the vector store but
        resets the entity collection only if it was opened in this process; the entity
        collection is reset here regardless.
        """
        owners = {i.user_id for i in self.mg.graph.find_items(self.mg.tenant_id)}
        results = [
            self.forget(UserScope(), user_id=o, reason=ForgetReason.ACCOUNT_DELETION)
            for o in sorted(owners)
        ]
        self.memory.reset()
        entities = self._b.entity_store()
        if entities is not None and hasattr(entities, "reset"):
            entities.reset()
        self._b.vacuum_local_qdrant()
        return results

    # ----- forget -------------------------------------------------------------------------

    def forget(
        self,
        scope: Scope,
        *,
        user_id: str,
        reason: ForgetReason = ForgetReason.OTHER,
        requested_by: str = "unknown",
        dry_run: bool = False,
        policy: ForgetPolicy | None = None,
        verify: bool = True,
        verify_kwargs: dict[str, Any] | None = None,
    ) -> ForgetResult:
        """Forget ``scope`` and everything derived from it, then verify.

        Memories are deleted through ``Memory.delete`` and then through every underlying
        store; anything that cannot be proven removed is reported in the certificate.
        The default policy deletes extracted memories (they cannot be rebuilt, since
        Mem0 builds its prompt internally). Replacement scopes are not supported; use
        :meth:`update`.
        """
        if isinstance(scope, SupersedeScope):
            raise ValueError("supersede scopes are not supported for mem0; use update()")
        self.adopt_existing(user_id=user_id if not user_id.startswith(("agent:", "run:")) else None)
        request = ForgetRequest(
            tenant_id=self.mg.tenant_id,
            user_id=user_id,
            scope=scope,
            reason=reason,
            requested_by=requested_by,
            dry_run=dry_run,
        )
        return run_forget(
            self.mg,
            request,
            policy=policy or _default_policy(),
            verify=verify,
            verify_kwargs=verify_kwargs,
        )


# ----- offline helpers (demos and tests) -------------------------------------------------

_NEW_MESSAGES = re.compile(r"## New Messages\n(.*?)\n## Observation Date", re.S)


class _OfflineExtractionLLM:
    """Stand-in for Mem0's extraction model: one memory per user sentence, no network."""

    def __init__(self, config: Any = None) -> None:
        self.config = config

    def generate_response(self, messages: Any, response_format: Any = None, **_: Any) -> str:
        import json

        found = _NEW_MESSAGES.search(str(messages[-1]["content"]))
        memories: list[dict[str, str]] = []
        for line in (found.group(1) if found else "").splitlines():
            if line.startswith("user:"):
                for sentence in re.split(r"(?<=[.!?])\s+", line[5:].strip()):
                    if sentence.strip(" ."):
                        memories.append({"text": sentence.strip().rstrip(".")})
        return json.dumps({"memory": memories})


class _OfflineEmbedder:
    """Stand-in for Mem0's embedder, built on the deterministic ForgetSafe fake."""

    def __init__(self, dim: int) -> None:
        from forgetsafe.testing.fake_embedder import FakeEmbedder

        self._fake = FakeEmbedder(dim)
        self.config = type("Cfg", (), {"embedding_dims": dim})()

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        return [float(x) for x in self._fake.embed([text])[0]]

    def embed_batch(self, texts: Sequence[str], memory_action: str = "add") -> list[list[float]]:
        return [self.embed(t) for t in texts]


def _stand_in_entities(texts: Sequence[str], batch_size: int = 32) -> list[list[tuple[str, str]]]:
    return [[("PROPER", w) for w in re.findall(r"\b[A-Z][a-z]{4,}\b", t)] for t in texts]


def build_offline_memory(directory: str | os.PathLike[str], *, dim: int = 64) -> Any:
    """Build a real ``mem0.Memory`` that needs no network, key or model download.

    Storage is an on-disk local Qdrant plus the SQLite history database under
    ``directory``. The extraction model and embedder are deterministic stand-ins, and
    entity extraction (spaCy in Mem0) is replaced by a capitalised-word rule in this
    process. Set ``MEM0_TELEMETRY=False`` before importing mem0 to stop its analytics.
    """
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    os.environ.setdefault("MEM0_DIR", str(Path(directory) / "mem0_home"))
    try:
        main: Any = importlib.import_module("mem0.memory.main")
        config_mod = importlib.import_module("mem0.configs.base")
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("install forgetsafe[mem0] to use the mem0 integration") from exc
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    config = config_mod.MemoryConfig(
        vector_store={
            "provider": "qdrant",
            "config": {
                "path": str(root / "qdrant"),
                "collection_name": "mem0",
                "embedding_model_dims": dim,
                "on_disk": True,
            },
        },
        llm={"provider": "openai", "config": {"api_key": "offline"}},
        embedder={"provider": "openai", "config": {"api_key": "offline"}},
        history_db_path=str(root / "history.db"),
    )
    memory = main.Memory(config)
    memory.llm = _OfflineExtractionLLM()
    memory.embedding_model = _OfflineEmbedder(dim)
    main.extract_entities_batch = _stand_in_entities
    return memory


def close_memory(memory: Any) -> None:
    """Release the Qdrant lock and the SQLite connection of a ``Memory``."""
    client = getattr(memory.vector_store, "client", None)
    if client is not None and hasattr(client, "close"):
        client.close()
    memory.close()


__all__ = [
    "ForgetSafeMem0",
    "Mem0Embedder",
    "Mem0EntityStore",
    "Mem0HistoryStore",
    "Mem0LLM",
    "Mem0MemoryStore",
    "Mem0MessageStore",
    "Mem0VectorStore",
    "build_offline_memory",
    "close_memory",
    "key_for_uuid",
    "uuid_for_key",
]
