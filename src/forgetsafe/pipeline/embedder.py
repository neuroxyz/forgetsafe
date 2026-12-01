"""Embedder protocol and a sentence-transformers implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class Embedder(Protocol):
    """Turns text into fixed-size vectors."""

    model_id: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        """Return one vector per text, in order."""
        ...


class SentenceTransformerEmbedder:
    """Local embeddings from the ``sentence-transformers`` package (``[st]`` extra)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Load ``model_name``."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("install forgetsafe[st] to use SentenceTransformerEmbedder") from exc
        self._model: Any = SentenceTransformer(model_name)
        self.model_id = model_name
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[NDArray[np.float32]]:
        """Embed ``texts`` with the loaded model."""
        arr = self._model.encode(list(texts), convert_to_numpy=True)
        return [np.asarray(row, dtype=np.float32) for row in arr]
