"""Server and CLI settings, read from the environment, and the factory that builds a MemoryGraph."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from forgetsafe.pipeline.embedder import Embedder
from forgetsafe.pipeline.llm import LLM, OpenAICompatibleLLM
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.base import VectorStore
from forgetsafe.stores.sqlite import SqliteTextStore

_TENANT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_tenant(tenant_id: str) -> str:
    """Return ``tenant_id`` if it is safe to embed in file names and collection names."""
    if not _TENANT.match(tenant_id):
        raise ValueError("tenant ids may only contain letters, digits, '_' and '-' (max 64)")
    return tenant_id


@dataclass
class Settings:
    """Everything needed to open a tenant's memory.

    Text and vector stores are per tenant, so one tenant's content verification can
    never scan, or report locations in, another tenant's data. The lineage database
    is shared and every row in it carries its tenant id.
    """

    home: Path = field(default_factory=lambda: Path.home() / ".forgetsafe")
    db_url: str | None = None
    vector: str = "numpy"  # numpy | faiss | qdrant | pgvector
    dim: int = 64
    qdrant_url: str | None = None
    pg_url: str | None = None
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedder: str = "fake"  # fake | st
    api_keys: dict[str, str] = field(default_factory=dict)  # api key -> tenant id
    rate_limit_per_minute: int = 120

    @classmethod
    def from_env(cls) -> Settings:
        """Read ``FORGETSAFE_*`` variables."""
        env = os.environ
        keys: dict[str, str] = {}
        for pair in filter(None, env.get("FORGETSAFE_API_KEYS", "").split(",")):
            tenant, _, key = pair.partition(":")
            if tenant and key:
                keys[key.strip()] = validate_tenant(tenant.strip())
        return cls(
            home=Path(env.get("FORGETSAFE_HOME", str(Path.home() / ".forgetsafe"))),
            db_url=env.get("FORGETSAFE_DB_URL"),
            vector=env.get("FORGETSAFE_VECTOR", "numpy"),
            dim=int(env.get("FORGETSAFE_DIM", "64")),
            qdrant_url=env.get("FORGETSAFE_QDRANT_URL"),
            pg_url=env.get("FORGETSAFE_PG_URL"),
            llm_base_url=env.get("FORGETSAFE_LLM_BASE_URL"),
            llm_model=env.get("FORGETSAFE_LLM_MODEL", "gpt-4o-mini"),
            embedder=env.get("FORGETSAFE_EMBEDDER", "fake"),
            api_keys=keys,
            rate_limit_per_minute=int(env.get("FORGETSAFE_RATE_LIMIT", "120")),
        )

    def graph_url(self) -> str:
        """URL of the lineage database (a SQLite file under ``home`` by default)."""
        if self.db_url:
            return self.db_url
        self.home.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{self.home / 'lineage.db'}"


def _llm(settings: Settings) -> LLM:
    if settings.llm_base_url:
        return OpenAICompatibleLLM(settings.llm_model, base_url=settings.llm_base_url)
    # No model configured: use the deterministic offline model so demos and tests run.
    # Real deployments set FORGETSAFE_LLM_BASE_URL.
    from forgetsafe.testing.fake_llm import FakeLLM

    return FakeLLM()


def _embedder(settings: Settings) -> Embedder:
    if settings.embedder == "st":
        from forgetsafe.pipeline.embedder import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder()
    from forgetsafe.testing.fake_embedder import FakeEmbedder

    return FakeEmbedder(settings.dim)


def _vector_store(settings: Settings, tenant_id: str, dim: int) -> VectorStore:
    base = settings.home / "tenants" / tenant_id
    base.mkdir(parents=True, exist_ok=True)
    if settings.vector == "numpy":
        from forgetsafe.stores.vector.numpy import NumpyVectorStore

        return NumpyVectorStore(base / "vectors.npz")
    if settings.vector == "faiss":
        from forgetsafe.stores.vector.faiss import FaissVectorStore

        return FaissVectorStore(dim, path=base / "faiss.npz")
    if settings.vector == "qdrant":
        from forgetsafe.stores.vector.qdrant import QdrantVectorStore

        return QdrantVectorStore(f"fs_{tenant_id}", dim, url=settings.qdrant_url)
    if settings.vector == "pgvector":
        from forgetsafe.stores.vector.pgvector import PgVectorStore

        if not settings.pg_url:
            raise ValueError("FORGETSAFE_PG_URL is required for the pgvector store")
        return PgVectorStore(settings.pg_url, dim, table=f"fs_{tenant_id.replace('-', '_')}")
    raise ValueError(f"unknown vector store {settings.vector!r}")


def build_memory_graph(settings: Settings, tenant_id: str) -> MemoryGraph:
    """Open (or create) one tenant's MemoryGraph from the settings."""
    validate_tenant(tenant_id)
    base = settings.home / "tenants" / tenant_id
    base.mkdir(parents=True, exist_ok=True)
    embedder = _embedder(settings)
    return MemoryGraph(
        SqliteTextStore(f"sqlite:///{base / 'text.db'}"),
        _vector_store(settings, tenant_id, embedder.dim),
        _llm(settings),
        embedder,
        settings.graph_url(),
        tenant_id=tenant_id,
    )
