"""One behavioural suite run against every store adapter that can run here."""

from __future__ import annotations

import importlib.util
import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from forgetsafe.stores.base import TextStore, VectorStore
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore

DIM = 8


def _vec(seed: int) -> NDArray[np.float32]:
    return np.random.default_rng(seed).normal(size=DIM).astype(np.float32)


def _numpy(tmp: Path) -> VectorStore:
    return NumpyVectorStore(tmp / "v.npz")


def _numpy_mem(tmp: Path) -> VectorStore:
    return NumpyVectorStore()


FACTORIES: dict[str, Callable[[Path], VectorStore]] = {"numpy": _numpy, "numpy-mem": _numpy_mem}
CLEANUPS: dict[str, Callable[[VectorStore], None]] = {}

if importlib.util.find_spec("faiss"):
    from forgetsafe.stores.vector.faiss import FaissVectorStore

    FACTORIES["faiss-flat"] = lambda tmp: FaissVectorStore(DIM, path=tmp / "f.npz")
    FACTORIES["faiss-hnsw"] = lambda tmp: FaissVectorStore(DIM, mode="hnsw", path=tmp / "h.npz")


if importlib.util.find_spec("chromadb"):
    from forgetsafe.stores.vector.chroma import ChromaVectorStore

    FACTORIES["chroma"] = lambda tmp: ChromaVectorStore(path=tmp / "chroma")

if importlib.util.find_spec("qdrant_client"):
    from forgetsafe.stores.vector.qdrant import QdrantVectorStore

    FACTORIES["qdrant-local"] = lambda tmp: QdrantVectorStore(f"c{uuid.uuid4().hex[:8]}", DIM)
    if os.environ.get("FORGETSAFE_QDRANT_URL"):
        FACTORIES["qdrant-server"] = lambda tmp: QdrantVectorStore(
            f"c{uuid.uuid4().hex[:8]}", DIM, url=os.environ["FORGETSAFE_QDRANT_URL"]
        )

if importlib.util.find_spec("pgvector") and os.environ.get("FORGETSAFE_PG_URL"):
    from forgetsafe.stores.vector.pgvector import PgVectorStore

    def _pg(tmp: Path) -> VectorStore:
        return PgVectorStore(
            os.environ["FORGETSAFE_PG_URL"], DIM, table=f"t{uuid.uuid4().hex[:10]}"
        )

    def _pg_drop(store: VectorStore) -> None:
        assert isinstance(store, PgVectorStore)
        store._conn.execute(f"DROP TABLE IF EXISTS {store._table_name}")
        store.close()

    FACTORIES["pgvector"] = _pg
    CLEANUPS["pgvector"] = _pg_drop


@pytest.fixture(params=sorted(FACTORIES))
def vstore(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[VectorStore]:
    store = FACTORIES[request.param](tmp_path)
    yield store
    if request.param in CLEANUPS:
        CLEANUPS[request.param](store)


def test_vector_roundtrip_and_search(vstore: VectorStore) -> None:
    for i in range(5):
        vstore.put(f"k{i}", _vec(i), text=f"text {i}")
    assert vstore.exists("k3") and not vstore.exists("nope")
    got = vstore.get("k3")
    assert got is not None and got.shape == (DIM,)
    hits = vstore.search(_vec(3), k=3)
    assert hits[0].key == "k3" and hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert len(hits) == 3 and hits == sorted(hits, key=lambda h: -h.score)
    assert vstore.search(_vec(3), k=0) == []
    assert list(vstore.scan_text(lambda t: t.endswith("2"))) == ["k2"]


def test_put_replaces_existing_key(vstore: VectorStore) -> None:
    vstore.put("a", _vec(1), text="old")
    vstore.put("a", _vec(2), text="new")
    assert [h.key for h in vstore.search(_vec(2), k=5)] == ["a"]
    assert list(vstore.scan_text(lambda t: t == "old")) == []
    vstore.put("a", _vec(2))  # no text this time
    assert list(vstore.scan_text(lambda t: True)) == []


def test_delete_hides_key_and_is_idempotent(vstore: VectorStore) -> None:
    for i in range(4):
        vstore.put(f"k{i}", _vec(i), text=f"t{i}")
    first = vstore.delete("k1")
    again = vstore.delete("k1")
    assert not vstore.exists("k1") and vstore.get("k1") is None
    assert "k1" not in [h.key for h in vstore.search(_vec(1), k=10)]
    assert list(vstore.scan_text(lambda t: t == "t1")) == []
    caps = vstore.capabilities
    if caps.requires_compaction:
        assert first.physically_removed is False and again.physically_removed is False
        assert vstore.pending_physical_delete() == {"k1"}
        assert vstore.compact() == 1
        assert vstore.pending_physical_delete() == frozenset()
    else:
        assert first.physically_removed and again.physically_removed
        assert vstore.pending_physical_delete() == frozenset()
        assert vstore.compact() == 0
    assert len(vstore.search(_vec(0), k=10)) == 3  # search still correct after compaction


def test_search_after_many_deletes_still_returns_k(vstore: VectorStore) -> None:
    for i in range(12):
        vstore.put(f"k{i}", _vec(i))
    for i in range(6):
        vstore.delete(f"k{i}")
    hits = vstore.search(_vec(0), k=4)
    assert len(hits) == 4 and all(int(h.key[1:]) >= 6 for h in hits)


def test_dimension_mismatch_rejected(vstore: VectorStore) -> None:
    vstore.put("a", _vec(1))
    with pytest.raises(Exception):  # noqa: B017 - each backend raises its own error type
        vstore.put("b", [1.0, 2.0])


def test_protocol_conformance(vstore: VectorStore) -> None:
    assert isinstance(vstore, VectorStore)


# ---- persistence: deleted content must not survive on disk ---------------------


@pytest.mark.parametrize(
    "name", [n for n in ("numpy", "faiss-flat", "faiss-hnsw") if n in FACTORIES]
)
def test_snapshot_never_contains_deleted_text(name: str, tmp_path: Path) -> None:
    store = FACTORIES[name](tmp_path)
    store.put("a", _vec(1), text="SECRET-MARKER-123")
    store.put("b", _vec(2), text="harmless")
    store.delete("a")
    for f in tmp_path.iterdir():
        assert b"SECRET-MARKER-123" not in f.read_bytes()
    store2 = FACTORIES[name](tmp_path)
    assert store2.exists("b") and not store2.exists("a")
    assert store2.search(_vec(2), k=2)[0].key == "b"


def test_numpy_atomic_write_cleans_temp_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = NumpyVectorStore(tmp_path / "v.npz")
    store.put("a", _vec(1))
    import os

    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.put("b", _vec(2))
    assert [p.name for p in tmp_path.iterdir()] == ["v.npz"]


# ---- text store ----------------------------------------------------------------


@pytest.fixture
def tstore(tmp_path: Path) -> TextStore:
    return SqliteTextStore(f"sqlite:///{tmp_path / 't.db'}")


def test_text_store_basics(tstore: TextStore) -> None:
    assert isinstance(tstore, TextStore)
    tstore.put("a", "hello world")
    tstore.put("a", "hello again")
    tstore.put("b", "other")
    assert tstore.get("a") == "hello again" and tstore.get("zzz") is None
    assert tstore.exists("a") and not tstore.exists("zzz")
    assert sorted(tstore.scan_text(lambda t: "hello" in t)) == ["a"]
    res = tstore.delete("a")
    assert res.physically_removed and not tstore.exists("a")
    assert tstore.delete("a").physically_removed  # idempotent
    assert tstore.pending_physical_delete() == frozenset()
    assert tstore.capabilities.supports_hard_delete and not tstore.capabilities.requires_compaction


def test_sqlite_secure_delete_leaves_no_bytes_in_file(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    store = SqliteTextStore(f"sqlite:///{db}", has_backups=True)
    store.put("a", "SECRET-MARKER-987 " * 50)
    store.put("b", "keep")
    assert b"SECRET-MARKER-987" in db.read_bytes()
    result = store.delete("a")
    assert b"SECRET-MARKER-987" not in db.read_bytes()
    assert "backups" in result.note and store.capabilities.has_backups


def test_sqlite_in_memory() -> None:
    s = SqliteTextStore()
    s.put("k", "v")
    assert s.get("k") == "v"


# ---- adapter-specific behaviour ---------------------------------------------------


def test_faiss_hnsw_remove_ids_unsupported_so_delete_is_pending() -> None:
    pytest.importorskip("faiss")
    store = FaissVectorStore(DIM, mode="hnsw")
    store.put("a", _vec(1))
    res = store.delete("a")
    assert res.physically_removed is False and "compact" in res.note
    assert store.capabilities.requires_compaction and not store.capabilities.supports_hard_delete
    with pytest.raises(ValueError):
        FaissVectorStore(DIM, mode="bogus")


@pytest.mark.skipif("chroma" not in FACTORIES, reason="chromadb not installed")
def test_chroma_text_survives_delete_until_compaction(tmp_path: Path) -> None:
    store = FACTORIES["chroma"](tmp_path)
    for i in range(30):
        store.put(f"k{i}", _vec(i), text=f"MARKER-{i:03d}-zzzz")

    def on_disk(marker: str) -> bool:
        return any(
            marker.encode() in f.read_bytes()
            for f in (tmp_path / "chroma").rglob("*")
            if f.is_file()
        )

    store.delete("k7")
    assert on_disk("MARKER-007")  # why the adapter must not claim a physical delete
    assert store.pending_physical_delete() == {"k7"}
    assert store.compact() == 1
    assert not on_disk("MARKER-007") and on_disk("MARKER-008")
    assert store.pending_physical_delete() == frozenset()
    assert store.exists("k8") and not store.exists("k7")


@pytest.mark.skipif("chroma" not in FACTORIES, reason="chromadb not installed")
def test_chroma_adopts_interrupted_rebuild_and_validates_args(tmp_path: Path) -> None:
    import chromadb

    path = tmp_path / "c"
    client = chromadb.PersistentClient(str(path))
    col = client.create_collection("forgetsafe__rebuild")  # crash after dropping the old one
    col.add(ids=["a"], embeddings=np.ones((1, DIM), dtype=np.float32))
    store = ChromaVectorStore(path=path)
    assert store.exists("a")
    with pytest.raises(ValueError):
        ChromaVectorStore()
    # an ephemeral (remote-like) client cannot be vacuumed: keys stay pending
    remote_like = ChromaVectorStore("remote-like", client=chromadb.EphemeralClient())
    remote_like.put("x", _vec(1), text="t")
    remote_like.delete("x")
    assert remote_like.compact() == 0
    assert remote_like.pending_physical_delete() == {"x"} and remote_like.residual_risk()


@pytest.mark.skipif("qdrant-local" not in FACTORIES, reason="qdrant-client not installed")
def test_qdrant_compact_swaps_collection_and_drops_old(tmp_path: Path) -> None:
    store = FACTORIES["qdrant-local"](tmp_path)
    assert isinstance(store, QdrantVectorStore)
    for i in range(5):
        store.put(f"k{i}", _vec(i), text=f"t{i}")
    old = store._current_target()
    store.delete("k2")
    store.put("k3", _vec(9), text="changed")  # overwrite also pends
    assert store.pending_physical_delete() == {"k2", "k3"}
    assert store.compact() == 2
    new = store._current_target()
    assert new != old
    names = {c.name for c in store._c.get_collections().collections}
    assert old not in names and new in names
    assert not store.exists("k2") and store.exists("k3")
    assert list(store.scan_text(lambda t: t == "changed")) == ["k3"]
    # a second store on the same client re-attaches to the alias instead of recreating
    again = QdrantVectorStore(store._alias, DIM, client=store._c)
    assert again.exists("k4")


@pytest.mark.skipif("pgvector" not in FACTORIES, reason="no PostgreSQL service")
def test_pgvector_pending_until_vacuum_full(tmp_path: Path) -> None:
    store = FACTORIES["pgvector"](tmp_path)
    try:
        store.put("a", _vec(1), text="t")
        res = store.delete("a")
        assert res.physically_removed is False
        assert "WAL" in store.residual_risk()
        assert store.compact() == 1
        with pytest.raises(ValueError):
            from forgetsafe.stores.vector.pgvector import PgVectorStore

            PgVectorStore(os.environ["FORGETSAFE_PG_URL"], DIM, table="bad name;")
    finally:
        CLEANUPS["pgvector"](store)
