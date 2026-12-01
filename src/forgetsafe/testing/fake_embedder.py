"""Deterministic embedder: hashed bag of words, no model and no network."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

_WORD = re.compile(r"\w+")


class FakeEmbedder:
    """Texts that share words get similar vectors, so retrieval tests behave sensibly."""

    model_id = "fake-embedder"

    def __init__(self, dim: int = 64) -> None:
        """Create an embedder producing ``dim``-dimensional unit vectors."""
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        """Return one unit vector per text."""
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in _WORD.findall(text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dim
            vec[slot] += 1.0 if digest[4] & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        return vec if norm == 0.0 else (vec / norm).astype(np.float32)
