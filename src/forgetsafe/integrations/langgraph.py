"""ForgetSafe for LangGraph long-term memory (``langgraph.store.base.BaseStore``).

:class:`ForgetSafeStore` wraps any ``BaseStore``. Every ``put`` becomes a lineage item,
``get``/``search`` results can be declared as the context of later writes, and forget
requests over a namespace prefix delete the items, their embeddings and everything
written from them, through the inner store's own API *and* through the physical tables
or dicts underneath it, so that gaps show up in the certificate instead of being hidden.

LangGraph never tells a store what the caller read before writing, so context lineage
exists only when the caller declares it: ``with store.track_context():`` (everything
the wrapper returns inside the block counts) or ``put(..., context=[...])``. Reading
code that does neither produces writes with no lineage at all, which is reported as a
gap by :meth:`ForgetSafeStore.lineage_gaps` rather than guessed.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
from langgraph.store.base import (
    NOT_PROVIDED,
    BaseStore,
    GetOp,
    Item,
    NotProvided,
    Op,
    PutOp,
    Result,
    SearchOp,
)
from numpy.typing import NDArray

from forgetsafe.forget.execute import ForgetResult, forget
from forgetsafe.forget.plan import ForgetPolicy
from forgetsafe.forget.resolve import ForgetReason, ForgetRequest, ItemScope
from forgetsafe.lineage.capture import make_item, record_item
from forgetsafe.lineage.graph import LineageGraph
from forgetsafe.lineage.model import ItemKind, MemoryItem, Operator, Origin, new_ulid
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.llm import Completion, Message, prompt_item_ids
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit

Namespace = tuple[str, ...]

ITEM_STORE = "langgraph"
VECTOR_STORE = "langgraph_vectors"
_PAGE = 200
_UNTRACKED = "untracked:"
_ORPHAN = "orphan:"


class UntrackedItemError(LookupError):
    """A declared context/input item is not known to the lineage graph.

    Call :meth:`ForgetSafeStore.adopt` for data that was written before the wrapper
    existed or through the inner store directly.
    """


# ----------------------------------------------------------------------------------------
# small helpers


def text_view(value: Mapping[str, Any]) -> str:
    """Return the text ForgetSafe stores, hashes, scans and probes for an item value.

    All string leaves (and scalars as text), keys sorted, joined by newlines. Field
    names are left out on purpose so that a single indexed field looks exactly like the
    text that was embedded. Two values that differ only in field names look the same.
    """
    parts: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, Mapping):
            for k in sorted(node, key=str):
                walk(node[k])
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)
        elif node is not None:
            parts.append(json.dumps(node, default=str))

    walk(value)
    return "\n".join(parts)


def item_ref(namespace: Sequence[str], key: str) -> str:
    """Encode ``(namespace, key)`` as the ``origin_ref`` of a lineage item."""
    return json.dumps([list(namespace), key], separators=(",", ":"), ensure_ascii=False)


def parse_item_ref(ref: str | None) -> tuple[Namespace, str] | None:
    """Decode :func:`item_ref`; ``None`` for anything else."""
    if not ref:
        return None
    try:
        ns, key = json.loads(ref)
        if isinstance(key, str) and isinstance(ns, list) and all(isinstance(s, str) for s in ns):
            return tuple(ns), key
    except (ValueError, TypeError):
        pass
    return None


def _special_key(prefix: str, namespace: Namespace, key: str) -> str:
    raw = item_ref(namespace, key).encode("utf-8")
    return prefix + base64.urlsafe_b64encode(raw).decode("ascii")


def _parse_special_key(prefix: str, store_key: str) -> tuple[Namespace, str] | None:
    if not store_key.startswith(prefix):
        return None
    try:
        raw = base64.urlsafe_b64decode(store_key[len(prefix) :].encode("ascii"))
    except ValueError:
        return None
    return parse_item_ref(raw.decode("utf-8", "replace"))


def default_user_of(namespace: Namespace) -> str:
    """Map a namespace to the user that owns it.

    LangGraph's convention is ``("memories", user_id, ...)``, so the second label is the
    user; a one-label namespace is its own user. Pass ``user_of=`` to the wrapper if
    your layout differs: forget requests are scoped to one user at a time.
    """
    if not namespace:
        return "default"
    return namespace[1] if len(namespace) > 1 else namespace[0]


def _under(namespace: Namespace, prefix: Namespace) -> bool:
    return namespace[: len(prefix)] == prefix


# ----------------------------------------------------------------------------------------
# physical backends: where each inner store really keeps its bytes


class _Backend:
    """Access to the inner store's data; the base class only has the public API.

    Unknown store types get exactly this: deletes go through ``BaseStore.delete`` and are
    reported as *not physically removed*, because nothing below that call can be seen.
    """

    kind = "generic"
    has_vectors = False

    def __init__(self, inner: BaseStore) -> None:
        self.inner = inner

    def items(self, prefix: Namespace = ()) -> Iterator[tuple[Namespace, str, dict[str, Any]]]:
        """Yield every stored item under ``prefix`` through the public search API."""
        offset = 0
        while True:
            page = self.inner.search(prefix, limit=_PAGE, offset=offset, refresh_ttl=False)
            for it in page:
                yield it.namespace, it.key, dict(it.value)
            if len(page) < _PAGE:
                return
            offset += _PAGE

    def get(self, namespace: Namespace, key: str) -> dict[str, Any] | None:
        """Return the current value without refreshing its TTL."""
        found = self.inner.get(namespace, key, refresh_ttl=False)
        return None if found is None else dict(found.value)

    def delete(self, namespace: Namespace, key: str) -> bool:
        """Delete an item and its vectors; return whether the bytes are gone now."""
        self.inner.delete(namespace, key)
        self.drop_vectors(namespace, key)
        return self.delete_is_physical()

    def vector_rows(self) -> Iterator[tuple[Namespace, str, str, list[float]]]:
        """Yield ``(namespace, key, field path, vector)`` for every stored vector."""
        return iter(())

    def drop_vectors(self, namespace: Namespace, key: str) -> int:
        """Remove every vector of an item; return how many rows went."""
        return 0

    def delete_is_physical(self) -> bool:
        """Whether a delete leaves nothing behind inside the store."""
        return False

    def compact(self) -> bool:
        """Do what the store needs to drop deleted bytes; return whether it succeeded."""
        return False

    def residual_risk(self) -> str:
        """Places inside the store where deleted bytes can linger."""
        return (
            f"{type(self.inner).__name__} is not a store ForgetSafe can look inside: only "
            "BaseStore.delete is used, so physical removal and any vector index cannot be confirmed"
        )

    def requires_compaction(self) -> bool:
        """Whether :meth:`compact` is needed after deletes."""
        return False

    def supports_hard_delete(self) -> bool:
        """Whether deletes can be physical at all."""
        return False


class InMemoryBackend(_Backend):
    """``InMemoryStore``: ``_data[ns][key] -> Item`` and ``_vectors[ns][key][path] -> vector``."""

    kind = "memory"

    def __init__(self, inner: BaseStore) -> None:
        super().__init__(inner)
        self.has_vectors = bool(getattr(inner, "index_config", None))

    def vector_rows(self) -> Iterator[tuple[Namespace, str, str, list[float]]]:
        """Walk ``_vectors`` (a copy of the keys, since reads elsewhere may mutate it)."""
        vectors: Mapping[Any, Any] = getattr(self.inner, "_vectors", {})
        for ns in list(vectors):
            for key in list(vectors[ns]):
                for path, vec in list(vectors[ns][key].items()):
                    yield ns, key, path, list(vec)

    def drop_vectors(self, namespace: Namespace, key: str) -> int:
        """Pop the item's vector paths; ``put`` never clears paths a new value lacks."""
        vectors = getattr(self.inner, "_vectors", None)
        if vectors is None:
            return 0
        per_ns = vectors.get(namespace)
        if per_ns is None:
            return 0
        removed = len(per_ns.get(key, {}))
        per_ns.pop(key, None)
        return int(removed)

    def delete(self, namespace: Namespace, key: str) -> bool:
        """Delete, then drop the empty namespace dicts that ``defaultdict`` leaves behind."""
        super().delete(namespace, key)
        self.prune_namespaces()
        return True

    def prune_namespaces(self) -> int:
        """Remove empty namespace entries: their labels (often user ids) would survive a delete."""
        pruned = 0
        for attr in ("_data", "_vectors"):
            table = getattr(self.inner, attr, None)
            if table is None:
                continue
            for ns in [n for n, v in list(table.items()) if not v]:
                del table[ns]
                pruned += 1
        return pruned

    def delete_is_physical(self) -> bool:
        """Dict entries are dropped at once."""
        return True

    def compact(self) -> bool:
        """Only empty namespaces can linger."""
        self.prune_namespaces()
        return True

    def supports_hard_delete(self) -> bool:
        """Entries are removed from the dicts."""
        return True

    def get(self, namespace: Namespace, key: str) -> dict[str, Any] | None:
        """Read ``_data`` without letting its ``defaultdict`` create an empty namespace."""
        found = getattr(self.inner, "_data", {}).get(namespace, {}).get(key)
        return None if found is None else dict(found.value)

    def residual_risk(self) -> str:
        """None inside the store; process-memory caveats are in the integration doc."""
        return ""


class SqliteBackend(_Backend):
    """``SqliteStore``: tables ``store`` and ``store_vectors`` in the caller's connection.

    The store never switches on ``PRAGMA foreign_keys``, so deleting from ``store`` leaves
    the matching ``store_vectors`` rows behind; this backend deletes them explicitly. It
    also turns on ``secure_delete`` for the connection, and treats WAL mode as not
    physical until :meth:`compact` has checkpointed and truncated the log.
    """

    kind = "sqlite"

    def __init__(self, inner: BaseStore) -> None:
        super().__init__(inner)
        self.conn: Any = inner.conn  # type: ignore[attr-defined]
        self.lock: Any = inner.lock  # type: ignore[attr-defined]
        inner.setup()  # type: ignore[attr-defined]  # creates the tables if they are missing
        self.has_vectors = bool(getattr(inner, "index_config", None))
        self._run("PRAGMA secure_delete=ON")
        self._dirty = False  # deletes since the WAL was last truncated

    def _run(self, sql: str, params: Sequence[Any] = ()) -> tuple[list[Any], int]:
        with self.lock:
            cur = self.conn.execute(sql, params)
            rows = cur.fetchall()
            count = int(cur.rowcount)
            if self.conn.in_transaction:
                self.conn.commit()
        return rows, count

    def _journal_mode(self) -> str:
        rows, _ = self._run("PRAGMA journal_mode")
        return str(rows[0][0]).lower() if rows else "unknown"

    def _secure_delete(self) -> bool:
        rows, _ = self._run("PRAGMA secure_delete")
        return bool(rows and int(rows[0][0]) != 0)

    def vector_rows(self) -> Iterator[tuple[Namespace, str, str, list[float]]]:
        """Decode the float32 blobs of ``store_vectors``."""
        if not self.has_vectors:
            return
        rows, _ = self._run("SELECT prefix, key, field_name, embedding FROM store_vectors")
        for prefix, key, path, blob in rows:
            if blob is None:
                continue
            vec = np.frombuffer(blob, dtype=np.float32).tolist()
            yield tuple(str(prefix).split(".")), str(key), str(path), vec

    def drop_vectors(self, namespace: Namespace, key: str) -> int:
        """Delete the item's vector rows, which the store's own delete orphans."""
        if not self.has_vectors:
            return 0
        _, count = self._run(
            "DELETE FROM store_vectors WHERE prefix = ? AND key = ?", (".".join(namespace), key)
        )
        self._dirty = True
        return max(count, 0)

    def delete(self, namespace: Namespace, key: str) -> bool:
        """Delete through the store; in WAL mode the old page images stay until compaction."""
        self._dirty = True
        return super().delete(namespace, key)

    def delete_is_physical(self) -> bool:
        """Zeroed pages in a rollback-journal database; WAL keeps old images until truncated."""
        return self._secure_delete() and (self._journal_mode() != "wal" or not self._dirty)

    def requires_compaction(self) -> bool:
        """WAL databases need a checkpoint."""
        return self._journal_mode() == "wal"

    def supports_hard_delete(self) -> bool:
        """``secure_delete`` zeroes freed pages."""
        return True

    def orphan_vector_count(self) -> int:
        """Vector rows whose item row is gone."""
        if not self.has_vectors:
            return 0
        rows, _ = self._run(
            "SELECT COUNT(*) FROM store_vectors v WHERE NOT EXISTS "
            "(SELECT 1 FROM store s WHERE s.prefix = v.prefix AND s.key = v.key)"
        )
        return int(rows[0][0])

    def expired_unswept(self) -> int:
        """Rows past their TTL that are still stored and still returned by ``get``."""
        rows, _ = self._run(
            "SELECT COUNT(*) FROM store WHERE expires_at IS NOT NULL AND expires_at < CURRENT_TIMESTAMP"
        )
        return int(rows[0][0])

    def compact(self) -> bool:
        """Remove orphaned vectors, checkpoint and truncate the WAL."""
        if self.has_vectors:
            self._run(
                "DELETE FROM store_vectors WHERE NOT EXISTS "
                "(SELECT 1 FROM store s WHERE s.prefix = store_vectors.prefix "
                "AND s.key = store_vectors.key)"
            )
        if self._journal_mode() == "wal":
            rows, _ = self._run("PRAGMA wal_checkpoint(TRUNCATE)")
            self._dirty = not (bool(rows) and int(rows[0][0]) == 0)
            return not self._dirty
        self._dirty = False
        return True

    def residual_risk(self) -> str:
        """What a SQLite file can still hold."""
        extra = []
        n = self.expired_unswept()
        if n:
            extra.append(f"{n} expired row(s) are still stored until sweep_ttl runs")
        n = self.orphan_vector_count()
        if n:
            extra.append(f"{n} orphaned vector row(s) remain from deletes made outside ForgetSafe")
        if self._dirty and self._journal_mode() == "wal":
            extra.append("WAL mode: old page images stay in the -wal file until it is truncated")
        return "; ".join(extra)


class PostgresBackend(_Backend):
    """``PostgresStore``: tables ``store`` and ``store_vectors`` reached over ``connection``.

    ``connection`` must be an autocommit psycopg connection (the one the store itself
    uses is fine). A ``DELETE`` leaves dead tuples in the heap, in indexes and in the WAL
    until a vacuum rewrites them, so deletes are never reported as physical before
    :meth:`compact` (``VACUUM FULL``) succeeded. Replicas and backups are out of reach.
    """

    kind = "postgres"

    def __init__(self, inner: BaseStore, connection: Any) -> None:
        super().__init__(inner)
        self.conn = connection
        self.has_vectors = bool(getattr(inner, "index_config", None))
        self._vacuumed = False
        self.last_error = ""

    def _run(self, sql: str, params: Sequence[Any] = ()) -> tuple[list[Any], int]:
        cur = self.conn.execute(sql, params)
        try:
            rows = list(cur.fetchall())
        except Exception:  # statements without a result set
            rows = []
        return rows, int(getattr(cur, "rowcount", -1))

    def vector_rows(self) -> Iterator[tuple[Namespace, str, str, list[float]]]:
        """Read vectors as text so no pgvector client adapter is required."""
        if not self.has_vectors:
            return
        rows, _ = self._run("SELECT prefix, key, field_name, embedding::text FROM store_vectors")
        for prefix, key, path, text in rows:
            if text is None:
                continue
            yield (
                tuple(str(prefix).split(".")),
                str(key),
                str(path),
                [float(x) for x in json.loads(text)],
            )

    def drop_vectors(self, namespace: Namespace, key: str) -> int:
        """Delete the item's vector rows (the foreign key cascade normally does it already)."""
        if not self.has_vectors:
            return 0
        _, count = self._run(
            "DELETE FROM store_vectors WHERE prefix = %s AND key = %s", (".".join(namespace), key)
        )
        self._vacuumed = False
        return max(count, 0)

    def delete(self, namespace: Namespace, key: str) -> bool:
        """Delete through the store, then clear the vacuum flag: dead tuples exist now."""
        super().delete(namespace, key)
        self._vacuumed = False
        return False

    def delete_is_physical(self) -> bool:
        """Only after a successful ``VACUUM FULL`` and with no later deletes."""
        return self._vacuumed

    def requires_compaction(self) -> bool:
        """Always: MVCC keeps the old row versions."""
        return True

    def supports_hard_delete(self) -> bool:
        """``VACUUM FULL`` rewrites the tables."""
        return True

    def compact(self) -> bool:
        """Rewrite both tables; failure is recorded and leaves the deletes pending."""
        try:
            self._run("VACUUM FULL store")
            if self.has_vectors:
                self._run("VACUUM FULL store_vectors")
        except Exception as exc:
            self.last_error = type(exc).__name__
            return False
        self._vacuumed = True
        self.last_error = ""
        return True

    def residual_risk(self) -> str:
        """What PostgreSQL keeps after a delete."""
        base = "dead row versions and WAL segments persist until vacuum; replicas and backups are untouched"
        return base + (f"; last VACUUM FULL failed ({self.last_error})" if self.last_error else "")


def _pick_backend(inner: BaseStore, postgres_connection: Any) -> _Backend:
    names = {c.__name__ for c in type(inner).__mro__}
    if "InMemoryStore" in names:
        return InMemoryBackend(inner)
    if "SqliteStore" in names and hasattr(inner, "conn") and hasattr(inner, "lock"):
        return SqliteBackend(inner)
    if "PostgresStore" in names:
        conn = postgres_connection or getattr(inner, "conn", None)
        if conn is not None and hasattr(conn, "execute"):
            return PostgresBackend(inner, conn)
    return _Backend(inner)


# ----------------------------------------------------------------------------------------
# ForgetSafe Store adapters


class _Binding:
    """Late-bound graph and tenant; the adapters exist before the MemoryGraph does."""

    def __init__(self) -> None:
        self.graph: LineageGraph | None = None
        self.tenant_id = "default"

    def get_graph(self) -> LineageGraph:
        if self.graph is None:
            raise PipelineError("store adapter used before it was attached to a MemoryGraph")
        return self.graph


class LangGraphItemStore:
    """The inner store's items as a ForgetSafe ``TextStore`` (registered as ``langgraph``).

    A store key is the lineage item id. It resolves to ``(namespace, key)`` through the
    item's ``origin_ref`` and counts as present only while the stored value still hashes
    to the item's ``content_hash``: after an overwrite the old version is gone, and
    forgetting it must not delete its successor. Content found in the store that no item
    accounts for is reported under an ``untracked:`` key.
    """

    name = ITEM_STORE

    def __init__(self, backend: _Backend, binding: _Binding, *, has_backups: bool = False) -> None:
        self._backend = backend
        self._b = binding
        self._has_backups = has_backups
        self._pending: set[str] = set()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Taken from the physical backend."""
        return StoreCapabilities(
            supports_hard_delete=self._backend.supports_hard_delete(),
            requires_compaction=self._backend.requires_compaction(),
            has_backups=self._has_backups,
        )

    def _current(self, store_key: str) -> tuple[Namespace, str, str] | None:
        special = _parse_special_key(_UNTRACKED, store_key)
        if special is not None:
            value = self._backend.get(*special)
            return None if value is None else (special[0], special[1], text_view(value))
        g = self._b.get_graph()
        item = g.get_item(store_key)
        ref = parse_item_ref(item.origin_ref) if item is not None else None
        if item is None or item.store != self.name or ref is None:
            return None
        value = self._backend.get(*ref)
        if value is None:
            return None
        text = text_view(value)
        if g.hash_value(self._b.tenant_id, text) != item.content_hash:
            return None
        return ref[0], ref[1], text

    def put(self, key: str, text: str) -> None:
        """Not supported: writes go through :meth:`ForgetSafeStore.put` so lineage is kept."""
        raise NotImplementedError("write LangGraph items through ForgetSafeStore.put")

    def get(self, key: str) -> str | None:
        """Return the text view of the current value, or ``None``."""
        cur = self._current(key)
        return None if cur is None else cur[2]

    def exists(self, key: str) -> bool:
        """Whether this version of the item is still stored."""
        return self._current(key) is not None

    def delete(self, key: str) -> DeleteResult:
        """Delete through ``BaseStore.delete`` and the physical tables."""
        special = _parse_special_key(_UNTRACKED, key)
        cur = self._current(key)
        if cur is None:
            item = None if special else self._b.get_graph().get_item(key)
            ref = parse_item_ref(item.origin_ref) if item is not None else None
            if ref is not None and self._backend.get(*ref) is not None:
                return DeleteResult(
                    physically_removed=self._backend.delete_is_physical(),
                    note="value was overwritten earlier; this version is no longer stored",
                )
            return DeleteResult(physically_removed=True, note="not stored")
        physical = self._backend.delete(cur[0], cur[1])
        if not physical:
            self._pending.add(key)
        return DeleteResult(
            physically_removed=physical,
            note=f"deleted via BaseStore.delete and {self._backend.kind} tables",
        )

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys of stored items whose text view satisfies ``predicate``."""
        g = self._b.get_graph()
        for ns, key, value in self._backend.items():
            text = text_view(value)
            if not predicate(text):
                continue
            found = [
                i
                for i in g.find_items(
                    self._b.tenant_id,
                    origin_ref=item_ref(ns, key),
                    content_hash=g.hash_value(self._b.tenant_id, text),
                    include_tombstoned=True,
                )
                if i.store == self.name
            ]
            yield found[-1].id if found else _special_key(_UNTRACKED, ns, key)

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted but not yet physically gone."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """Run the backend's compaction (checkpoint, vacuum); clear pending on success."""
        done = self._backend.compact()
        finalized = len(self._pending) if done else 0
        if done:
            self._pending.clear()
        return finalized

    def residual_risk(self) -> str:
        """What can linger inside the backend."""
        return self._backend.residual_risk()


class LangGraphVectorStore:
    """The inner store's vector index as a ForgetSafe ``VectorStore`` (``langgraph_vectors``).

    A key is the id of the ``embedding`` lineage item created when the value was written.
    Vectors for one item live under several field paths; deleting the key drops them all.
    A key that belongs to an older version of an overwritten item is a no-op, because the
    wrapper already replaced those vectors. Vectors nothing accounts for (left by deletes
    made directly on the inner store) are found by :meth:`search` under ``orphan:`` keys.
    """

    name = VECTOR_STORE

    def __init__(self, backend: _Backend, binding: _Binding, *, has_backups: bool = False) -> None:
        self._backend = backend
        self._b = binding
        self._has_backups = has_backups
        self._pending: set[str] = set()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Taken from the physical backend."""
        return StoreCapabilities(
            supports_hard_delete=self._backend.supports_hard_delete(),
            requires_compaction=self._backend.requires_compaction(),
            has_backups=self._has_backups,
        )

    def _owner(self, store_key: str) -> tuple[Namespace, str] | None:
        special = _parse_special_key(_ORPHAN, store_key)
        if special is not None:
            return special
        item = self._b.get_graph().get_item(store_key)
        if item is None or item.store != self.name:
            return None
        return parse_item_ref(item.origin_ref)

    def _newest(self, ns: Namespace, key: str) -> str | None:
        found = self._b.get_graph().find_items(
            self._b.tenant_id,
            kinds=[ItemKind.EMBEDDING],
            origin_ref=item_ref(ns, key),
            include_tombstoned=True,
        )
        ids = [i.id for i in found if i.store == self.name]
        return max(ids) if ids else None

    def _key_for(self, ns: Namespace, key: str) -> str:
        newest = self._newest(ns, key)
        return newest if newest is not None else _special_key(_ORPHAN, ns, key)

    def _vectors_of(self, ns: Namespace, key: str) -> list[list[float]]:
        return [v for n, k, _p, v in self._backend.vector_rows() if n == ns and k == key]

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Not supported: the inner store computes and writes its own embeddings."""
        raise NotImplementedError("vectors are written by the inner store on ForgetSafeStore.put")

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the first stored vector of the key's item, if any."""
        owner = self._owner(key)
        if owner is None or (not key.startswith(_ORPHAN) and self._newest(*owner) != key):
            return None
        vecs = self._vectors_of(*owner)
        return unit(vecs[0]) if vecs else None

    def exists(self, key: str) -> bool:
        """Whether vectors for this version of the item are still stored."""
        return self.get(key) is not None

    def delete(self, key: str) -> DeleteResult:
        """Drop every vector of the item."""
        owner = self._owner(key)
        if owner is None:
            return DeleteResult(physically_removed=True, note="unknown key")
        if not key.startswith(_ORPHAN) and self._newest(*owner) != key:
            return DeleteResult(True, "superseded version: its vectors were replaced on overwrite")
        n = self._backend.drop_vectors(*owner)
        if not self._backend.has_vectors:
            return DeleteResult(False, "vector index of this store type is not reachable")
        physical = self._backend.delete_is_physical()
        if not physical:
            self._pending.add(key)
        return DeleteResult(
            physical, f"dropped {n} vector row(s) from the {self._backend.kind} index"
        )

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Cosine search over every stored vector, best field path per item."""
        q = unit(vector)
        best: dict[tuple[Namespace, str], float] = {}
        for ns, key, _path, vec in self._backend.vector_rows():
            v = unit(vec)
            if v.shape != q.shape:
                continue
            score = float(np.dot(q, v))
            if score > best.get((ns, key), -2.0):
                best[(ns, key)] = score
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:k]
        return [SearchHit(self._key_for(ns, key), score) for (ns, key), score in ranked]

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Vectors hold no text."""
        return iter(())

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted but not yet physically gone."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """Run the backend's compaction; clear pending on success."""
        done = self._backend.compact()
        finalized = len(self._pending) if done else 0
        if done:
            self._pending.clear()
        return finalized

    def residual_risk(self) -> str:
        """What can linger inside the backend."""
        return self._backend.residual_risk()


class _InnerEmbedder:
    """ForgetSafe ``Embedder`` over the inner store's own embedding function.

    Probes must be embedded with the same model as the stored vectors, or the
    near-duplicate check compares unrelated spaces.
    """

    def __init__(self, inner: BaseStore) -> None:
        cfg = getattr(inner, "index_config", None) or {}
        self._emb = getattr(inner, "embeddings", None)
        self.dim = int(cfg.get("dims", 1))
        self.model_id = f"langgraph:{type(self._emb).__name__}" if self._emb else "none"

    def embed(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        """Embed with the inner store's model; zero vectors if the store has no index."""
        if self._emb is None:
            return [np.zeros(self.dim, dtype=np.float32) for _ in texts]
        return [np.asarray(v, dtype=np.float32) for v in self._emb.embed_documents(list(texts))]


class _NoEntityLLM:
    """Fallback model: finds no entities, refuses every other task.

    Content verification then relies on phrase, number, e-mail and phone spans plus exact
    copies. Pass a real ``llm=`` to get entity probes and use ``kind=ItemKind.FACT``.
    """

    model_id = "langgraph-no-llm"

    def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
        """Answer the entity-extraction task with an empty result."""
        if messages and messages[0].content.startswith("TASK:ner"):
            return Completion(
                '{"entities": [], "topics": [], "pii": []}',
                prompt_item_ids(messages),
                self.model_id,
            )
        raise PipelineError("this operation needs an LLM: pass llm= to ForgetSafeStore")


# ----------------------------------------------------------------------------------------
# context declaration


class ReadScope:
    """Collects the lineage ids of items the wrapper returned while it was active."""

    def __init__(self, store: ForgetSafeStore, parent: ReadScope | None) -> None:
        self._store = store
        self._parent = parent
        self.item_ids: list[str] = []
        self.untracked = 0  # results that were not in the lineage graph

    def _add(self, item_id: str | None) -> None:
        scope: ReadScope | None = self
        while scope is not None:
            if item_id is None:
                scope.untracked += 1
            elif item_id not in scope.item_ids:
                scope.item_ids.append(item_id)
            scope = scope._parent

    def declare(self, *refs: Item | MemoryItem | str) -> None:
        """Mark items as read although they did not come through the wrapper."""
        for ref in refs:
            self._add(self._store.lineage_id(ref))


@dataclass
class _PutOptions:
    context: tuple[Any, ...] = ()
    inputs: tuple[Any, ...] = ()
    kind: ItemKind | None = None
    origin: Origin | None = None
    session_id: str | None = None


_SCOPE: ContextVar[ReadScope | None] = ContextVar("forgetsafe_langgraph_scope", default=None)
_OPTIONS: ContextVar[_PutOptions | None] = ContextVar("forgetsafe_langgraph_options", default=None)


@dataclass
class _Written:
    item: MemoryItem
    embedding: MemoryItem | None
    namespace: Namespace
    key: str


@dataclass
class LineageGaps:
    """Counters of writes and reads that could not be linked; see ``lineage_gaps``."""

    writes_without_lineage: int = 0
    untracked_reads: int = 0
    items: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------------------
# the wrapper


class ForgetSafeStore(BaseStore):
    """A ``BaseStore`` that records lineage and can forget namespaces completely.

    Args:
        inner: any ``BaseStore`` (``InMemoryStore``, ``SqliteStore``, ``PostgresStore``, ...).
        tenant_id: tenant of the lineage graph.
        graph_db_url: SQLAlchemy URL of the lineage graph (in-memory SQLite by default;
            use a file or Postgres URL so lineage survives restarts).
        user_of: maps a namespace to the owning user (default: second label).
        llm: optional model for entity probes during verification.
        session_id: default session id recorded on items.
        kind: :class:`ItemKind` of items written without declared lineage (``DOCUMENT``);
            items with inputs or context default to ``SUMMARY``.
        origin: default :class:`Origin` of written items (``ASSISTANT``).
        postgres_connection: autocommit psycopg connection for ``PostgresStore`` internals.
        has_backups: declare that the inner store's data is backed up (shown on certificates).
    """

    def __init__(
        self,
        inner: BaseStore,
        *,
        tenant_id: str = "default",
        graph_db_url: str = "sqlite://",
        user_of: Callable[[Namespace], str] = default_user_of,
        llm: Any = None,
        session_id: str | None = None,
        kind: ItemKind = ItemKind.DOCUMENT,
        origin: Origin = Origin.ASSISTANT,
        postgres_connection: Any = None,
        has_backups: bool = False,
    ) -> None:
        self.inner = inner
        self.supports_ttl = inner.supports_ttl
        self.ttl_config = inner.ttl_config
        self._user_of = user_of
        self._kind = kind
        self._origin = origin
        self._session_id = session_id
        self._indexed = bool(getattr(inner, "index_config", None))
        self._gaps = LineageGaps()
        self.backend = _pick_backend(inner, postgres_connection)
        binding = _Binding()
        self.items = LangGraphItemStore(self.backend, binding, has_backups=has_backups)
        self.vectors = LangGraphVectorStore(self.backend, binding, has_backups=has_backups)
        self.memory = MemoryGraph(
            self.items,
            self.vectors,
            llm or _NoEntityLLM(),
            _InnerEmbedder(inner),
            graph_db_url,
            tenant_id=tenant_id,
            index_kinds=(),
        )
        binding.graph = self.memory.graph
        binding.tenant_id = tenant_id

    # ----- lineage ids ---------------------------------------------------------------

    @property
    def graph(self) -> LineageGraph:
        """The lineage graph."""
        return self.memory.graph

    @property
    def tenant_id(self) -> str:
        """Tenant of the lineage graph."""
        return self.memory.tenant_id

    def lineage_id(self, ref: Item | MemoryItem | str) -> str | None:
        """Return the lineage id of a LangGraph ``Item`` (this exact version), a
        :class:`MemoryItem`, or an id string; ``None`` if an ``Item`` is not tracked."""
        if isinstance(ref, MemoryItem):
            return ref.id
        if isinstance(ref, str):
            if self.graph.get_item(ref) is None:
                raise UntrackedItemError(f"item {ref} is not in the lineage graph")
            return ref
        text = text_view(ref.value)
        found = [
            i
            for i in self.graph.find_items(
                self.tenant_id,
                origin_ref=item_ref(ref.namespace, ref.key),
                content_hash=self.graph.hash_value(self.tenant_id, text),
                include_tombstoned=True,
            )
            if i.store == ITEM_STORE
        ]
        return found[-1].id if found else None

    def _ids(self, refs: Iterable[Any]) -> list[str]:
        out: list[str] = []
        for ref in refs:
            item_id = self.lineage_id(ref)
            if item_id is None:
                raise UntrackedItemError(
                    "a declared item is not in the lineage graph; call ForgetSafeStore.adopt() "
                    "for data written outside the wrapper"
                )
            out.append(item_id)
        return out

    def lineage_gaps(self) -> LineageGaps:
        """Counts of writes made with no declared lineage and reads that were untracked."""
        return self._gaps

    # ----- declaring context ---------------------------------------------------------

    @contextmanager
    def track_context(self, *declared: Item | MemoryItem | str) -> Iterator[ReadScope]:
        """Declare that everything read through this wrapper inside the block was in context.

        Every ``Item`` returned by ``get``/``search`` (sync or async) while the block is
        active becomes a *context* edge of each item ``put`` inside the block, in addition
        to anything passed as ``context=``. ``declared`` adds items that were read by other
        means. Blocks nest; reads count for every enclosing block. Works across ``await``
        because it is a context variable.
        """
        scope = ReadScope(self, _SCOPE.get())
        scope.declare(*declared)
        token = _SCOPE.set(scope)
        try:
            yield scope
        finally:
            _SCOPE.reset(token)

    @contextmanager
    def _options(self, opts: _PutOptions) -> Iterator[None]:
        token = _OPTIONS.set(opts)
        try:
            yield
        finally:
            _OPTIONS.reset(token)

    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: Mapping[str, Any],
        index: Any = None,
        *,
        ttl: float | None | NotProvided = NOT_PROVIDED,
        context: Iterable[Item | MemoryItem | str] = (),
        inputs: Iterable[Item | MemoryItem | str] = (),
        kind: ItemKind | None = None,
        origin: Origin | None = None,
        session_id: str | None = None,
    ) -> None:
        """Store an item. ``inputs`` are the intended sources, ``context`` everything the
        writer saw; both are ``Item`` objects from ``get``/``search``, lineage ids or
        :class:`MemoryItem`. A forgotten item raises ``ForgottenInputError``."""
        opts = _PutOptions(tuple(context), tuple(inputs), kind, origin, session_id)
        with self._options(opts):
            super().put(namespace, key, value, index, ttl=ttl)

    async def aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: Mapping[str, Any],
        index: Any = None,
        *,
        ttl: float | None | NotProvided = NOT_PROVIDED,
        context: Iterable[Item | MemoryItem | str] = (),
        inputs: Iterable[Item | MemoryItem | str] = (),
        kind: ItemKind | None = None,
        origin: Origin | None = None,
        session_id: str | None = None,
    ) -> None:
        """Async :meth:`put`."""
        opts = _PutOptions(tuple(context), tuple(inputs), kind, origin, session_id)
        with self._options(opts):
            await super().aput(namespace, key, value, index, ttl=ttl)

    # ----- BaseStore ------------------------------------------------------------------

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Run ``ops`` on the inner store, recording lineage for puts and reads."""
        ops = list(ops)
        with ExitStack() as stack:
            written = self._before_write(ops, stack)
            try:
                results = self.inner.batch(ops)
            except BaseException:
                self._abort(written)
                raise
            self._after_write(ops)
        self._note_reads(ops, results)
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Async :meth:`batch`. Note: the per-user writer guard is a threading lock, so
        while a forget runs in another thread a write waits (up to ``lock_timeout``)
        on the event loop thread, then fails with ``ForgetInProgress``."""
        ops = list(ops)
        with ExitStack() as stack:
            written = self._before_write(ops, stack)
            try:
                results = await self.inner.abatch(ops)
            except BaseException:
                self._abort(written)
                raise
            self._after_write(ops)
        self._note_reads(ops, results)
        return results

    def _before_write(self, ops: list[Op], stack: ExitStack) -> list[_Written]:
        puts: dict[tuple[Namespace, str], PutOp] = {}
        for op in ops:
            if isinstance(op, PutOp) and op.value is not None:
                puts[(op.namespace, op.key)] = op  # the inner stores keep the last write
        if not puts:
            return []
        for user in sorted({self._user_of(ns) for ns, _ in puts}):
            stack.enter_context(self.memory.guard(user))
        opts = _OPTIONS.get() or _PutOptions()
        scope = _SCOPE.get()
        inputs = self._ids(opts.inputs)
        context = self._ids(opts.context) + (scope.item_ids if scope else [])
        written: list[_Written] = []
        try:
            for op in puts.values():
                written.append(self._record(op, opts, inputs, list(dict.fromkeys(context))))
        except BaseException:
            self._abort(written)
            raise
        for w in written:
            # put() never clears vector paths the new value lacks: an overwrite would keep
            # the old text's embedding searchable, so the old vectors go first.
            self.backend.drop_vectors(w.namespace, w.key)
        return written

    def _record(
        self, op: PutOp, opts: _PutOptions, inputs: list[str], context: list[str]
    ) -> _Written:
        value = dict(op.value or {})
        item_id = new_ulid()
        item = make_item(
            self.graph,
            # Derived text is a SUMMARY: ForgetSafe probes only user-originated items and seeds,
            # because the joins inside derived text match retained look-alikes by fuzzy search.
            kind=opts.kind or (ItemKind.SUMMARY if inputs or context else self._kind),
            tenant_id=self.tenant_id,
            user_id=self._user_of(op.namespace),
            session_id=opts.session_id or self._session_id,
            content=text_view(value),
            store=ITEM_STORE,
            store_key=item_id,
            item_id=item_id,
            origin=opts.origin or self._origin,
            origin_ref=item_ref(op.namespace, op.key),
        )
        # Lineage is committed before the content exists: a row without content is
        # harmless, content without a row could never be found and forgotten.
        if inputs or context:
            with self.graph.derive(
                Operator.CUSTOM,
                inputs=inputs,
                context=context,
                params={"operator": "langgraph.put"},
            ) as d:
                d.output(item)
        else:
            self._gaps.writes_without_lineage += 1
            self._gaps.items.append(item.id)
            self.graph.add_item(item)
        embedding = None
        if self._indexed and op.index is not False:
            emb_id = new_ulid()
            embedding = make_item(
                self.graph,
                kind=ItemKind.EMBEDDING,
                tenant_id=self.tenant_id,
                user_id=item.user_id,
                session_id=item.session_id,
                content=f"vector:{item.content_hash}",
                store=VECTOR_STORE,
                store_key=emb_id,
                item_id=emb_id,
                origin=Origin.ASSISTANT,
                origin_ref=item_ref(op.namespace, op.key),
            )
            with self.graph.derive(
                Operator.EMBED, inputs=[item], context=[item], params={"index": "langgraph"}
            ) as d2:
                d2.output(embedding)
        return _Written(item, embedding, op.namespace, op.key)

    def _abort(self, written: list[_Written]) -> None:
        ids = [x.id for w in written for x in (w.item, w.embedding) if x is not None]
        if ids:
            # The content was never written; tombstoning keeps the graph from listing it.
            self.graph.tombstone(ids, "aborted-write")

    def _after_write(self, ops: list[Op]) -> None:
        for op in ops:
            if isinstance(op, PutOp) and op.value is None:
                # SqliteStore deletes do not cascade to store_vectors; InMemoryStore leaves
                # empty namespace dicts. Both are cleaned here.
                self.backend.drop_vectors(op.namespace, op.key)
                if isinstance(self.backend, InMemoryBackend):
                    self.backend.prune_namespaces()

    def _note_reads(self, ops: list[Op], results: list[Result]) -> None:
        scope = _SCOPE.get()
        if scope is None:
            return
        for op, res in zip(ops, results, strict=True):
            returned: list[Item] = []
            if isinstance(op, GetOp) and isinstance(res, Item):
                returned = [res]
            elif isinstance(op, SearchOp) and isinstance(res, list):
                returned = [r for r in res if isinstance(r, Item)]
            for it in returned:
                item_id = self.lineage_id(it)
                scope._add(item_id)
                if item_id is None:
                    self._gaps.untracked_reads += 1

    # ----- adopting existing data -----------------------------------------------------

    def adopt(
        self,
        namespace_prefix: Namespace = (),
        *,
        user_id: str | None = None,
        origin: Origin = Origin.IMPORT,
        kind: ItemKind | None = None,
    ) -> list[MemoryItem]:
        """Record lineage items for stored values the graph does not know yet.

        For data that predates the wrapper or was written straight to the inner store.
        Returns the new items. ``forget_namespace`` calls this first, so untracked values
        under the prefix are deleted too.
        """
        made: list[MemoryItem] = []
        for ns, key, value in self.backend.items(namespace_prefix):
            probe = Item(value=value, key=key, namespace=ns, created_at=_EPOCH, updated_at=_EPOCH)
            if self.lineage_id(probe) is not None:
                continue
            item_id = new_ulid()
            made.append(
                record_item(
                    self.graph,
                    kind=kind or self._kind,
                    tenant_id=self.tenant_id,
                    user_id=user_id or self._user_of(ns),
                    session_id=self._session_id,
                    content=text_view(value),
                    store=ITEM_STORE,
                    store_key=item_id,
                    item_id=item_id,
                    origin=origin,
                    origin_ref=item_ref(ns, key),
                )
            )
        return made

    # ----- forgetting ------------------------------------------------------------------

    def namespace_item_ids(
        self, prefix: Namespace = (), *, user_id: str | None = None
    ) -> dict[str, list[str]]:
        """Lineage ids of every live item written under ``prefix``, grouped by user.

        Includes items whose stored value is already gone (deleted by the agent, expired):
        what was derived from them must still be forgotten.
        """
        out: dict[str, list[str]] = {}
        for it in self.graph.find_items(self.tenant_id, user_id):
            ref = parse_item_ref(it.origin_ref)
            if it.store == ITEM_STORE and ref is not None and _under(ref[0], tuple(prefix)):
                out.setdefault(it.user_id, []).append(it.id)
        return out

    def namespace_scope(self, prefix: Namespace, *, user_id: str) -> ItemScope:
        """An ``ItemScope`` of one user's items under ``prefix``, for ``forget(...)``."""
        return ItemScope(ids=self.namespace_item_ids(prefix, user_id=user_id).get(user_id, []))

    def forget_namespace(
        self,
        prefix: Namespace,
        *,
        requested_by: str,
        reason: ForgetReason = ForgetReason.USER_REQUEST,
        user_id: str | None = None,
        dry_run: bool = False,
        policy: ForgetPolicy | None = None,
        adopt_untracked: bool = True,
    ) -> dict[str, ForgetResult]:
        """Forget everything under a namespace prefix, per owning user.

        Deletes the items, their vectors and everything derived from them (including
        items written with declared context), through ``BaseStore`` and the physical
        tables, and returns one result with a signed certificate per user. Call it from a
        worker thread (``aforget_namespace``) when the inner store is async-only.
        """
        if adopt_untracked and not dry_run:
            self.adopt(prefix, user_id=user_id)
        results: dict[str, ForgetResult] = {}
        for uid, ids in sorted(self.namespace_item_ids(prefix, user_id=user_id).items()):
            request = ForgetRequest(
                tenant_id=self.tenant_id,
                user_id=uid,
                scope=ItemScope(ids=ids),
                reason=reason,
                requested_by=requested_by,
                dry_run=dry_run,
            )
            results[uid] = forget(self.memory, request, policy=policy)
        return results

    async def aforget_namespace(self, prefix: Namespace, **kwargs: Any) -> dict[str, ForgetResult]:
        """:meth:`forget_namespace` in a worker thread, safe next to a running event loop."""
        return await asyncio.to_thread(self.forget_namespace, prefix, **kwargs)


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

__all__ = [
    "ITEM_STORE",
    "VECTOR_STORE",
    "ForgetSafeStore",
    "InMemoryBackend",
    "LangGraphItemStore",
    "LangGraphVectorStore",
    "LineageGaps",
    "PostgresBackend",
    "ReadScope",
    "SqliteBackend",
    "UntrackedItemError",
    "default_user_of",
    "item_ref",
    "parse_item_ref",
    "text_view",
]
