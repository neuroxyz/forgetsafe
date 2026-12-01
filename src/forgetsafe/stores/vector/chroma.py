"""Chroma vector store.

How deletion works in Chroma (chromadb 1.5, checked by inspecting the persisted
files after a delete):

* ``collection.delete`` hides the record from reads, but the original ``add``
  record, including the document text, stays in the ``embeddings_queue``
  write-ahead table of ``chroma.sqlite3`` until the log is purged, and ``chroma
  vacuum`` alone did not remove it.
* Rebuilding the collection (copy live records into a new collection, drop the old
  one, rename) and then running ``chroma vacuum`` removed the text from every file.

So ``delete`` reports ``physically_removed=False`` and :meth:`ChromaVectorStore.compact`
performs the rebuild, plus the vacuum when the store is a local persistent
directory. For a remote server the vacuum has to be run by its operator, so keys
stay pending.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from forgetsafe.stores.base import DeleteResult, SearchHit, StoreCapabilities, Vector, unit

try:
    import chromadb
except ImportError as exc:  # pragma: no cover
    raise ImportError("install forgetsafe[chroma] to use ChromaVectorStore") from exc

_PAGE = 500


class ChromaVectorStore:
    """Cosine search backed by a Chroma collection."""

    name = "chroma"

    def __init__(
        self,
        collection: str = "forgetsafe",
        *,
        path: str | Path | None = None,
        client: Any | None = None,
        has_backups: bool = False,
    ) -> None:
        """Use a local persistent directory (``path``) or an existing ``client``."""
        if (path is None) == (client is None):
            raise ValueError("pass exactly one of path or client")
        self._path = Path(path) if path is not None else None
        self._client: Any = client if client is not None else chromadb.PersistentClient(str(path))
        self._name = collection
        self._has_backups = has_backups
        self._pending: set[str] = set()
        self._recover_interrupted_rebuild()
        self._col: Any = self._open()

    def _open(self) -> Any:
        return self._client.get_or_create_collection(
            self._name, configuration={"hnsw": {"space": "cosine"}}
        )

    def _recover_interrupted_rebuild(self) -> None:
        # A crash between dropping the old collection and renaming the new one
        # leaves the live data under the temporary name; adopt it.
        names = {c if isinstance(c, str) else c.name for c in self._client.list_collections()}
        tmp = self._name + "__rebuild"
        if tmp in names and self._name not in names:
            self._client.get_collection(tmp).modify(name=self._name)
        elif tmp in names:
            self._client.delete_collection(tmp)  # unfinished copy of a still-valid collection

    @property
    def capabilities(self) -> StoreCapabilities:
        """Soft delete; a rebuild is needed to remove bytes."""
        return StoreCapabilities(False, True, self._has_backups)

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Insert or replace ``key``."""
        if self.exists(key):
            # Replacing leaves the old document in the write-ahead log.
            self._col.delete(ids=[key])
            self._pending.add(key)
        self._col.add(
            ids=[key],
            embeddings=[unit(vector).tolist()],
            documents=None if text is None else [text],
        )

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored vector."""
        res = self._col.get(ids=[key], include=["embeddings"])
        if len(res["ids"]) == 0:
            return None
        return np.asarray(res["embeddings"][0], dtype=np.float32)

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is live."""
        return len(self._col.get(ids=[key], include=[])["ids"]) > 0

    def delete(self, key: str) -> DeleteResult:
        """Hide ``key``; bytes remain until :meth:`compact`."""
        self._col.delete(ids=[key])
        self._pending.add(key)
        return DeleteResult(
            False, "hidden from reads; document remains in the write-ahead log until compact()"
        )

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` nearest live keys."""
        count = self._col.count()
        if count == 0 or k <= 0:
            return []
        res = self._col.query(
            query_embeddings=[unit(vector).tolist()], n_results=min(k, count), include=["distances"]
        )
        return [
            SearchHit(key, 1.0 - float(dist))
            for key, dist in zip(res["ids"][0], res["distances"][0], strict=True)
        ]

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose document satisfies ``predicate``."""
        offset = 0
        while True:
            res = self._col.get(include=["documents"], limit=_PAGE, offset=offset)
            if not res["ids"]:
                return
            for key, doc in zip(res["ids"], res["documents"], strict=True):
                if doc is not None and predicate(doc):
                    yield str(key)
            offset += _PAGE

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted in this process that compaction has not yet finalized."""
        return frozenset(self._pending)

    def compact(self) -> int:
        """Rebuild the collection from live records, then vacuum a local directory.

        Always rebuilds (it is idempotent), because pending keys are only tracked in
        memory and a restart would otherwise forget that work is outstanding.
        """
        tmp = self._name + "__rebuild"
        existing = {c if isinstance(c, str) else c.name for c in self._client.list_collections()}
        if tmp in existing:
            self._client.delete_collection(tmp)
        new = self._client.create_collection(tmp, configuration={"hnsw": {"space": "cosine"}})
        offset = 0
        while True:
            res = self._col.get(include=["embeddings", "documents"], limit=_PAGE, offset=offset)
            if not res["ids"]:
                break
            docs = res["documents"]
            new.add(
                ids=res["ids"],
                embeddings=[list(map(float, e)) for e in res["embeddings"]],
                documents=docs if any(d is not None for d in docs) else None,
            )
            offset += _PAGE
        self._client.delete_collection(self._name)
        new.modify(name=self._name)
        self._col = self._client.get_collection(self._name)
        if self._path is None:
            return 0  # remote server: its operator must vacuum; keys stay pending
        self._vacuum()
        finalized = len(self._pending)
        self._pending.clear()
        return finalized

    def _vacuum(self) -> None:
        assert self._path is not None
        self._client.clear_system_cache()
        # Run in a child process: the CLI opens its own system on the directory.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from chromadb.cli.cli import app; app()",
                "vacuum",
                "--path",
                str(self._path),
                "--force",
            ],
            check=True,
            capture_output=True,
        )
        self._client = chromadb.PersistentClient(str(self._path))
        self._col = self._client.get_collection(self._name)

    def residual_risk(self) -> str:
        """Remote servers keep deleted records until their operator vacuums."""
        if self._path is None:
            return "remote Chroma server: run `chroma vacuum` on the server to purge its log"
        return ""
