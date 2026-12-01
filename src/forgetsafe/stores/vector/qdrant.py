"""Qdrant vector store.

How deletion works in Qdrant (server 1.x, checked by grepping the storage
directory after a delete):

* ``delete`` hides the point, but its payload stays in the segment's
  ``payload_storage`` pages and in the collection's write-ahead log. Asking the
  optimizer to vacuum (``deleted_threshold`` / ``vacuum_min_vector_number``, minimum
  100) did not remove it, as small appendable segments are not vacuumed.
* Dropping a collection removes its segment and log files.

So deletes report ``physically_removed=False`` and :meth:`QdrantVectorStore.compact`
rebuilds: it copies the live points into a new collection, atomically repoints the
alias that the store uses as its name, then drops the old collection. A crash
before the alias switch leaves the old collection authoritative; leftovers are
dropped on the next ``compact``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit

try:
    from qdrant_client import QdrantClient, models
except ImportError as exc:  # pragma: no cover
    raise ImportError("install forgetsafe[qdrant] to use QdrantVectorStore") from exc

_NS = uuid.UUID("6f0f1d0e-5a7e-4c58-9a58-0d7d0c1f6e11")
_PAGE = 256


def _pid(key: str) -> str:
    # Qdrant ids must be ints or UUIDs; derive a stable UUID from the key.
    return str(uuid.uuid5(_NS, key))


class QdrantVectorStore:
    """Cosine search backed by a Qdrant collection reached through an alias."""

    name = "qdrant"

    def __init__(
        self,
        collection: str,
        dim: int,
        *,
        client: Any | None = None,
        url: str | None = None,
        location: str | None = None,
        has_backups: bool = False,
    ) -> None:
        """Connect with ``client``, ``url`` (server) or ``location`` (``:memory:`` or a path)."""
        if client is None:
            client = QdrantClient(url=url) if url else QdrantClient(location=location or ":memory:")
        self._c: Any = client
        self._alias = collection
        self._dim = dim
        self._has_backups = has_backups
        self._pending: set[str] = set()
        if self._current_target() is None:
            physical = self._create_physical()
            self._c.update_collection_aliases(
                change_aliases_operations=[
                    models.CreateAliasOperation(
                        create_alias=models.CreateAlias(
                            collection_name=physical, alias_name=self._alias
                        )
                    )
                ]
            )

    def _current_target(self) -> str | None:
        for alias in self._c.get_aliases().aliases:
            if alias.alias_name == self._alias:
                return str(alias.collection_name)
        return None

    def _create_physical(self) -> str:
        name = f"{self._alias}__{uuid.uuid4().hex[:12]}"
        self._c.create_collection(
            name,
            vectors_config=models.VectorParams(size=self._dim, distance=models.Distance.COSINE),
        )
        return name

    @property
    def capabilities(self) -> StoreCapabilities:
        """Soft delete; a rebuild is needed to remove bytes."""
        return StoreCapabilities(False, True, self._has_backups)

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Insert or replace ``key`` (an overwrite also leaves old bytes until compact)."""
        if self.exists(key):
            self._pending.add(key)
        payload: dict[str, Any] = {"key": key}
        if text is not None:
            payload["text"] = text
        self._c.upsert(
            self._alias,
            points=[
                models.PointStruct(id=_pid(key), vector=unit(vector).tolist(), payload=payload)
            ],
            wait=True,
        )

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored vector."""
        pts = self._c.retrieve(self._alias, ids=[_pid(key)], with_vectors=True, with_payload=False)
        return np.asarray(pts[0].vector, dtype=np.float32) if pts else None

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is live."""
        return bool(self._c.retrieve(self._alias, ids=[_pid(key)], with_payload=False))

    def delete(self, key: str) -> DeleteResult:
        """Hide ``key``; payload bytes remain until :meth:`compact`."""
        self._c.delete(
            self._alias, points_selector=models.PointIdsList(points=[_pid(key)]), wait=True
        )
        self._pending.add(key)
        return DeleteResult(
            False, "point hidden; payload stays in segment storage and the WAL until compact()"
        )

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` nearest live keys."""
        if k <= 0:
            return []
        res = self._c.query_points(
            self._alias, query=unit(vector).tolist(), limit=k, with_payload=["key"]
        )
        return [SearchHit(str(p.payload["key"]), float(p.score)) for p in res.points]

    def _scroll(self, *, vectors: bool) -> Iterator[Any]:
        offset = None
        while True:
            pts, offset = self._c.scroll(
                self._alias, limit=_PAGE, offset=offset, with_payload=True, with_vectors=vectors
            )
            yield from pts
            if offset is None:
                return

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose payload text satisfies ``predicate``."""
        for p in self._scroll(vectors=False):
            text = (p.payload or {}).get("text")
            if text is not None and predicate(text):
                yield str(p.payload["key"])

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted in this process that compaction has not yet finalized."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """Rebuild into a fresh collection and drop the old one (always; idempotent)."""
        old = self._current_target()
        new = self._create_physical()
        batch: list[Any] = []
        for p in self._scroll(vectors=True):
            batch.append(models.PointStruct(id=p.id, vector=p.vector, payload=p.payload))
            if len(batch) >= _PAGE:
                self._c.upsert(new, points=batch, wait=True)
                batch = []
        if batch:
            self._c.upsert(new, points=batch, wait=True)
        ops: list[Any] = []
        if old is not None:
            ops.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self._alias))
            )
        ops.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=new, alias_name=self._alias)
            )
        )
        self._c.update_collection_aliases(change_aliases_operations=ops)  # one atomic switch
        # Drop the old collection and any leftovers from interrupted rebuilds.
        for col in self._c.get_collections().collections:
            if col.name.startswith(self._alias + "__") and col.name != new:
                self._c.delete_collection(col.name)
        finalized = len(self._pending)
        self._pending.clear()
        return finalized

    def residual_risk(self) -> str:
        """None inside Qdrant once compacted; the WAL belongs to the new collection."""
        return ""
