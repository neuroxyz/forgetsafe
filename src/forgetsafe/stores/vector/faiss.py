"""FAISS vector store.

How deletion works in FAISS:

* ``IndexFlat`` wrapped in ``IndexIDMap2`` supports ``remove_ids``, which really
  compacts the arrays: mode ``"flat"`` reports a physical delete.
* Graph indexes such as ``IndexHNSWFlat`` raise on ``remove_ids`` (verified against
  faiss 1.16). Mode ``"hnsw"`` therefore hides deleted keys at query time and
  reports ``physically_removed=False`` until :meth:`FaissVectorStore.compact`
  rebuilds the in-memory graph from the vectors that remain.

The optional ``path`` snapshot only ever contains live vectors and is rewritten on
every change, so it is clean immediately; "pending" refers to the in-process graph.

FAISS has no text payload; text passed to ``put`` is kept in a side table so that
content verification can scan it.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit

try:
    import faiss
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("install forgetsafe[faiss] to use FaissVectorStore") from exc


class FaissVectorStore:
    """Cosine search with FAISS, exact (``flat``) or graph-based (``hnsw``)."""

    name = "faiss"

    def __init__(
        self,
        dim: int,
        *,
        mode: str = "flat",
        path: str | os.PathLike[str] | None = None,
        has_backups: bool = False,
    ) -> None:
        """Create an index of ``dim`` dimensions; ``path`` is an optional npz snapshot."""
        if mode not in ("flat", "hnsw"):
            raise ValueError("mode must be 'flat' or 'hnsw'")
        self._dim, self._mode = dim, mode
        self._path = Path(path) if path is not None else None
        self._has_backups = has_backups
        self._vectors: dict[str, NDArray[np.float32]] = {}
        self._texts: dict[str, str] = {}
        self._slot_key: dict[int, str] = {}  # faiss id -> key
        self._key_slot: dict[str, int] = {}
        self._next_slot = 0
        self._pending: set[str] = set()  # hnsw: keys deleted but still inside the graph
        self._pending_slots: set[int] = set()
        self._index: Any = self._new_index()
        self._loading = False
        if self._path is not None and self._path.exists():
            self._load()

    def _new_index(self) -> Any:
        if self._mode == "flat":
            return faiss.IndexIDMap2(faiss.IndexFlatIP(self._dim))
        return faiss.IndexHNSWFlat(self._dim, 32, faiss.METRIC_INNER_PRODUCT)

    @property
    def capabilities(self) -> StoreCapabilities:
        """Flat: hard delete. HNSW: needs a rebuild."""
        flat = self._mode == "flat"
        return StoreCapabilities(flat, not flat, self._has_backups)

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Insert or replace ``key``."""
        vec = unit(vector)
        if vec.shape != (self._dim,):
            raise ValueError("vector dimension does not match the index")
        if key in self._key_slot:
            self._drop(key)
        slot = self._next_slot
        self._next_slot += 1
        if self._mode == "flat":
            self._index.add_with_ids(vec[None, :], np.array([slot], dtype=np.int64))
        else:
            self._index.add(vec[None, :])  # hnsw ids are insertion positions == slot
        self._vectors[key] = vec
        self._slot_key[slot] = key
        self._key_slot[key] = slot
        if text is None:
            self._texts.pop(key, None)
        else:
            self._texts[key] = text
        self._persist()

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored (unit) vector."""
        vec = self._vectors.get(key)
        return None if vec is None else vec.copy()

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is live."""
        return key in self._vectors

    def _drop(self, key: str) -> bool:
        """Remove ``key`` from the index; return True if bytes are gone."""
        slot = self._key_slot.pop(key)
        del self._slot_key[slot]
        del self._vectors[key]
        self._texts.pop(key, None)
        if self._mode == "flat":
            self._index.remove_ids(np.array([slot], dtype=np.int64))
            return True
        self._pending_slots.add(slot)
        self._pending.add(key)
        return False

    def delete(self, key: str) -> DeleteResult:
        """Delete ``key``; for HNSW the vector stays in the graph until ``compact``."""
        if key not in self._key_slot:
            return DeleteResult(key not in self._pending, "absent")
        removed = self._drop(key)
        self._persist()
        if removed:
            return DeleteResult(True, "removed with remove_ids; snapshot rewritten")
        return DeleteResult(
            False, "hidden from queries; vector remains in the HNSW graph until compact()"
        )

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` nearest live keys."""
        if not self._vectors or k <= 0:
            return []
        want = min(k + len(self._pending_slots), self._index.ntotal)
        scores, ids = self._index.search(unit(vector)[None, :], want)
        hits: list[SearchHit] = []
        for score, slot in zip(scores[0], ids[0], strict=True):
            key = self._slot_key.get(int(slot))
            if slot >= 0 and key is not None:
                hits.append(SearchHit(key, float(score)))
            if len(hits) == k:
                break
        return hits

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose side-table text satisfies ``predicate``."""
        for key, text in list(self._texts.items()):
            if predicate(text):
                yield key

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys hidden but still inside an HNSW graph."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """Rebuild the index from live vectors, dropping everything deleted."""
        finalized = len(self._pending)
        if self._mode == "hnsw":
            live = list(self._vectors.items())
            self._index = self._new_index()
            self._slot_key.clear()
            self._key_slot.clear()
            self._next_slot = 0
            for key, vec in live:
                self._index.add(vec[None, :])
                self._slot_key[self._next_slot] = key
                self._key_slot[key] = self._next_slot
                self._next_slot += 1
            self._pending.clear()
            self._pending_slots.clear()
        self._persist()
        return finalized

    def _persist(self) -> None:
        if self._path is None or self._loading:
            return
        keys = list(self._vectors)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(
                    fh,
                    keys=np.array(keys, dtype=str),
                    vectors=np.stack([self._vectors[x] for x in keys])
                    if keys
                    else np.zeros((0, self._dim), dtype=np.float32),
                    has_text=np.array([x in self._texts for x in keys], dtype=bool),
                    texts=np.array([self._texts.get(x, "") for x in keys], dtype=str),
                )
            os.replace(tmp, self._path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _load(self) -> None:
        assert self._path is not None
        self._loading = True  # avoid rewriting the snapshot once per loaded vector
        try:
            with np.load(self._path, allow_pickle=False) as data:
                for key, vec, has, text in zip(
                    data["keys"], data["vectors"], data["has_text"], data["texts"], strict=True
                ):
                    self.put(str(key), vec, str(text) if has else None)
        finally:
            self._loading = False

    def residual_risk(self) -> str:
        """No known residue inside the store."""
        return ""
