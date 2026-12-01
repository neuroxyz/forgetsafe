"""Protocols every physical store implements.

Deletion is reported honestly: ``DeleteResult.physically_removed`` is only True
when the bytes are gone as far as the store's own API can tell. Stores that
delete lazily report False and list the key in ``pending_physical_delete`` until
``compact`` has run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Vector = Sequence[float] | NDArray[np.floating[Any]]


@dataclass(frozen=True)
class DeleteResult:
    """Outcome of deleting one key."""

    physically_removed: bool
    note: str = ""


@dataclass(frozen=True)
class StoreCapabilities:
    """What a store can and cannot guarantee about deletion."""

    supports_hard_delete: bool
    requires_compaction: bool
    has_backups: bool


@dataclass(frozen=True)
class SearchHit:
    """One nearest-neighbour result."""

    key: str
    score: float


@runtime_checkable
class Store(Protocol):
    """Behaviour shared by text and vector stores."""

    name: str

    @property
    def capabilities(self) -> StoreCapabilities:
        """Deletion guarantees of this store."""
        ...

    def delete(self, key: str) -> DeleteResult:
        """Delete ``key``; deleting a missing key is a successful no-op."""
        ...

    def exists(self, key: str) -> bool:
        """Return whether ``key`` is still retrievable through the store's API."""
        ...

    def scan_text(self, predicate: Callable[[str], bool]) -> Iterator[str]:
        """Yield keys whose stored text satisfies ``predicate`` (for verification)."""
        ...

    def pending_physical_delete(self) -> frozenset[str]:
        """Keys deleted logically whose bytes may still be on disk."""
        ...

    def residual_risk(self) -> str:
        """Known places inside the store where deleted bytes can linger; ``""`` if none.

        Filesystem-level remnants (freed disk blocks, snapshots) are out of scope for
        every store and are not repeated here.
        """
        ...


@runtime_checkable
class TextStore(Store, Protocol):
    """A store of text blobs (turns, facts, summaries, profiles)."""

    def put(self, key: str, text: str) -> None:
        """Insert or replace ``key``."""
        ...

    def get(self, key: str) -> str | None:
        """Return the text for ``key`` or ``None``."""
        ...


@runtime_checkable
class VectorStore(Store, Protocol):
    """A store of embedding vectors with optional source text."""

    def put(self, key: str, vector: Vector, text: str | None = None) -> None:
        """Insert or replace ``key``. ``text`` is kept only if the caller passes it."""
        ...

    def get(self, key: str) -> NDArray[np.float32] | None:
        """Return the stored vector for ``key`` or ``None``."""
        ...

    def search(self, vector: Vector, k: int = 5) -> list[SearchHit]:
        """Return up to ``k`` nearest live keys by cosine similarity, best first."""
        ...

    def compact(self) -> int:
        """Physically remove logically deleted data; return how many keys were finalized."""
        ...


def unit(vector: Vector | NDArray[np.floating]) -> NDArray[np.float32]:
    """Return ``vector`` as a float32 unit vector (zero vectors stay zero)."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr if norm == 0.0 else (arr / norm).astype(np.float32)
