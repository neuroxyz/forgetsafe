"""Embedder protocol and a sentence-transformers implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from forgetsafe.lineage.capture import make_item
from forgetsafe.lineage.model import ItemKind, MemoryItem, Operator, Origin, new_ulid
from forgetsafe.pipeline.errors import PipelineError

if TYPE_CHECKING:
    from forgetsafe.pipeline.memory import MemoryGraph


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


def index_item(mg: MemoryGraph, item: MemoryItem) -> tuple[MemoryItem, MemoryItem]:
    """Embed ``item`` and add it to the vector index; return (embedding, index entry).

    Two items are recorded because they are removed differently in some stores: the
    embedding is the vector record, the index entry is its place in the search
    structure. Both point at the same store key, so deleting either removes the
    vector. The vector store never receives the item's text.
    """
    text = mg.read_text(item)
    if text is None:
        raise PipelineError(f"item {item.id} is missing or forgotten")
    vs = mg.vector_store
    emb_id = new_ulid()
    with mg.graph.derive(
        Operator.EMBED,
        inputs=[item],
        context=[item],  # the embedder reads the item's text
        model_id=mg.embedder.model_id,
        params={"dim": mg.embedder.dim},
    ) as d:
        vec = mg.embedder.embed([text])[0]
        emb = make_item(
            mg.graph,
            kind=ItemKind.EMBEDDING,
            tenant_id=item.tenant_id,
            user_id=item.user_id,
            session_id=item.session_id,
            content=vec.tobytes(),
            store=vs.name,
            store_key=emb_id,
            item_id=emb_id,
            origin=Origin.ASSISTANT,
        )
        d.output(emb)
        d.on_rollback(lambda: vs.delete(emb_id))
        vs.put(emb_id, vec)
    with mg.graph.derive(Operator.INDEX, inputs=[emb], params={"index": vs.name}) as d2:
        entry = make_item(
            mg.graph,
            kind=ItemKind.INDEX_ENTRY,
            tenant_id=item.tenant_id,
            user_id=item.user_id,
            session_id=item.session_id,
            content=emb_id,
            store=vs.name,
            store_key=emb_id,
            origin=Origin.ASSISTANT,
        )
        d2.output(entry)
    return emb, entry
