"""Exact-search vector store in memory, optionally persisted as an ``.npz`` file."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit


class NumpyVectorStore:
    """Brute-force cosine search over a dict of vectors.

    Deletion removes the entry and, when a ``path`` is configured, rewrites the
    file atomically at once, so the delete is physical. Older copies of the file
    (backups) are out of reach; declare them with ``has_backups``.
    """

    name = "numpy"

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        has_backups: bool = False,
        autosave: bool = True,
    ):
        """Create an empty store, or load ``path`` if it exists.

        ``autosave=False`` defers writing the file to :meth:`flush`, for bulk loads.
        Deletes always rewrite the file immediately, so they stay physical.
        """
        self._autosave = autosave
        self._path = Path(path) if path is not None else None
        self._vectors: dict[str, NDArray[np.float32]] = {}
        self._texts: dict[str, str] = {}
        self._has_backups = has_backups
        if self._path is not None and self._path.exists():
            self._load()

    @property
    def capabilities(self) -> StoreCapabilities:
        """Hard delete, no compaction."""
        return StoreCapabilities(True, False, self._has_backups)

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Insert or replace ``key``."""
        vec = unit(vector)
        if self._vectors and vec.shape != next(iter(self._vectors.values())).shape:
            raise ValueError("vector dimension does not match the store")
        self._vectors[key] = vec
        if text is None:
            self._texts.pop(key, None)
        else:
            self._texts[key] = text
        if self._autosave:
            self._persist()

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored (unit) vector."""
        vec = self._vectors.get(key)
        return None if vec is None else vec.copy()

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is stored."""
        return key in self._vectors

    def delete(self, key: str) -> DeleteResult:
        """Remove ``key`` from memory and from the persisted file."""
        self._vectors.pop(key, None)
        self._texts.pop(key, None)
        self._persist()
        note = "removed from memory" + ("; file rewritten" if self._path else "")
        if self._has_backups:
            note += "; backups are not touched"
        return DeleteResult(True, note)

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Return the ``k`` most similar keys."""
        if not self._vectors or k <= 0:
            return []
        keys = list(self._vectors)
        scores = np.stack([self._vectors[x] for x in keys]) @ unit(vector)
        order = np.argsort(-scores, kind="stable")[:k]
        return [SearchHit(keys[i], float(scores[i])) for i in order]

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose stored text satisfies ``predicate``."""
        for key, text in list(self._texts.items()):
            if predicate(text):
                yield key

    def flush(self) -> None:
        """Write the file now (needed after puts when ``autosave`` is off)."""
        self._persist()

    def compact(self) -> int:
        """Nothing to do: deletes are already physical."""
        return 0

    def pending_physical_delete(self) -> frozenset[str]:
        """Always empty."""
        return frozenset()

    def _persist(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._vectors)
        dim = len(next(iter(self._vectors.values()))) if keys else 0
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(
                    fh,
                    keys=np.array(keys, dtype=str),
                    vectors=np.stack([self._vectors[x] for x in keys])
                    if keys
                    else np.zeros((0, dim), dtype=np.float32),
                    has_text=np.array([x in self._texts for x in keys], dtype=bool),
                    texts=np.array([self._texts.get(x, "") for x in keys], dtype=str),
                )
            os.replace(tmp, self._path)  # atomic: a crash leaves the old or new file, never half
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _load(self) -> None:
        assert self._path is not None
        with np.load(self._path, allow_pickle=False) as data:
            for key, vec, has, text in zip(
                data["keys"], data["vectors"], data["has_text"], data["texts"], strict=True
            ):
                self._vectors[str(key)] = vec.astype(np.float32)
                if has:
                    self._texts[str(key)] = str(text)

    def residual_risk(self) -> str:
        """No known residue inside the store."""
        return ""
