"""Ready-made objects for tests and examples; everything here runs offline."""

from __future__ import annotations

from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM


def make_memory_graph(*, tenant_id: str = "tenant-a", llm: FakeLLM | None = None) -> MemoryGraph:
    """Build an in-memory MemoryGraph backed by the deterministic fakes."""
    return MemoryGraph(
        SqliteTextStore(),
        NumpyVectorStore(),
        llm or FakeLLM(),
        FakeEmbedder(),
        tenant_id=tenant_id,
    )
