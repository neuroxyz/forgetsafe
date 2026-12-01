"""ForgetSafe x LangGraph long-term memory, against the real ``langgraph`` stores."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langgraph.store.base")

from langgraph.store.base import BaseStore, Item, Op, Result  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402

from forgetsafe.forget.execute import forget, resume  # noqa: E402
from forgetsafe.forget.resolve import ForgetRequest, ItemScope  # noqa: E402
from forgetsafe.integrations.langgraph import (  # noqa: E402
    ITEM_STORE,
    VECTOR_STORE,
    ForgetSafeStore,
    InMemoryBackend,
    PostgresBackend,
    UntrackedItemError,
    default_user_of,
    item_ref,
    parse_item_ref,
    text_view,
)
from forgetsafe.lineage.graph import ForgottenInputError  # noqa: E402
from forgetsafe.lineage.model import ItemKind  # noqa: E402
from forgetsafe.testing.fake_embedder import FakeEmbedder  # noqa: E402
from forgetsafe.testing.fake_llm import FakeLLM  # noqa: E402
from forgetsafe.verify.certificate import CertificateStatus  # noqa: E402

SECRET = "Zebramark"
EP = ("memories", "user-1", "episodes")
FACTS = ("memories", "user-1", "facts")
SUMMARY = ("memories", "user-1", "summary")
PROFILE = ("memories", "user-1", "profile")
OTHER = ("memories", "user-2", "episodes")

_fe = FakeEmbedder()


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _fe.embed(texts)]


def index() -> dict[str, Any]:
    return {"embed": fake_embed, "dims": 64, "fields": ["text"]}


class FlakyStore(InMemoryStore):
    """InMemoryStore with switches to simulate a failing or vector-leaving delete."""

    fail = False
    keep_vectors = False

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        if self.fail:
            raise RuntimeError("store down")
        saved = {ns: {k: dict(v) for k, v in d.items()} for ns, d in self._vectors.items()}
        out = super().batch(ops)
        if self.keep_vectors:
            for ns, d in saved.items():
                for k, v in d.items():
                    self._vectors[ns][k] = v
        return out


def build(inner: BaseStore | None = None) -> tuple[ForgetSafeStore, BaseStore]:
    inner = inner if inner is not None else InMemoryStore(index=index())  # type: ignore[arg-type]
    return ForgetSafeStore(inner, tenant_id="tenant-a", llm=FakeLLM()), inner


def lineage_id(s: ForgetSafeStore, ns: tuple[str, ...], key: str) -> str:
    found = s.get(ns, key)
    assert found is not None
    item_id = s.lineage_id(found)
    assert item_id is not None
    return item_id


def plant(s: ForgetSafeStore) -> dict[str, str]:
    """Episodes, one fact per episode, a mixed summary and a profile built from it."""
    for key, text in (
        ("t_secret", f"I adore {SECRET} the pet."),
        ("t_tea", "I like green tea."),
        ("t_chess", "I play chess weekly."),
    ):
        s.put(EP, key, {"text": text})
    for key in ("t_secret", "t_tea", "t_chess"):
        ep = s.get(EP, key)
        assert ep is not None
        with s.track_context():
            s.get(EP, key)  # the agent re-reads the episode it is distilling
            s.put(FACTS, "f" + key[1:], {"text": "User: " + ep.value["text"]}, inputs=[ep])
    with s.track_context():
        hits = s.search(EP, query="what does the user like", limit=10)
        s.put(SUMMARY, "s1", {"text": " | ".join(h.value["text"] for h in hits)})
    with s.track_context():
        summ = s.get(SUMMARY, "s1")
        s.put(PROFILE, "p", {"text": f"profile from {summ.value['text'][:20]}" if summ else ""})
    s.put(OTHER, "z", {"text": "something about another user"})
    return {k: lineage_id(s, EP, k) for k in ("t_secret", "t_tea", "t_chess")}


def forget_ids(s: ForgetSafeStore, ids: list[str], user: str = "user-1") -> Any:
    req = ForgetRequest(
        tenant_id=s.tenant_id,
        user_id=user,
        scope=ItemScope(ids=ids),
        requested_by="tester",
        dry_run=False,
    )
    return forget(s.memory, req)


def inner_dump(inner: InMemoryStore) -> str:
    items = {"|".join(ns): {k: v.value for k, v in d.items()} for ns, d in inner._data.items()}
    vecs = {"|".join(ns): {k: list(p) for k, p in d.items()} for ns, d in inner._vectors.items()}
    return json.dumps([items, vecs, [list(n) for n in inner._data]])


def graph_dump(s: ForgetSafeStore) -> str:
    from sqlalchemy import select

    from forgetsafe.lineage.graph import metadata

    parts: list[str] = []
    with s.graph.engine.connect() as c:
        for table in metadata.sorted_tables:
            parts += [
                json.dumps({k: str(v) for k, v in r.items()})
                for r in c.execute(select(table)).mappings()
            ]
    return "\n".join(parts)


def assert_no_trace(s: ForgetSafeStore, inner: InMemoryStore) -> None:
    assert SECRET not in inner_dump(inner)
    assert SECRET not in graph_dump(s)
    assert list(s.items.scan_text(lambda t: SECRET in t)) == []
    for h in s.search(("memories",), query=f"{SECRET} pet", limit=20):
        assert SECRET not in json.dumps(h.value)


# ---------------------------------------------------------------- pure helpers


def test_text_view_ignores_keys_and_orders_deterministically() -> None:
    value = {"b": "two", "a": "one", "n": 3, "x": None, "l": ["p", {"q": "r"}]}
    assert text_view(value) == "one\ntwo\np\nr\n3"


def test_item_ref_roundtrip_and_garbage() -> None:
    ref = item_ref(("a", "b"), "k.é")
    assert parse_item_ref(ref) == (("a", "b"), "k.é")
    assert parse_item_ref(None) is None
    assert parse_item_ref("not json") is None
    assert parse_item_ref("[1, 2]") is None


def test_default_user_of() -> None:
    assert default_user_of(("memories", "u", "x")) == "u"
    assert default_user_of(("solo",)) == "solo"
    assert default_user_of(()) == "default"


# ---------------------------------------------------------------- lineage capture


def test_put_get_search_pass_through_and_record_lineage() -> None:
    s, inner = build()
    ids = plant(s)
    assert s.get(EP, "t_tea") is not None
    assert {i.key for i in s.search(EP, limit=10)} == {"t_secret", "t_tea", "t_chess"}
    assert s.search(EP, query="green tea", limit=1)[0].key == "t_tea"
    assert ("memories", "user-1", "facts") in s.list_namespaces(prefix=("memories",))
    # the vector index holds one vector per indexed item
    assert len(list(s.backend.vector_rows())) == 9
    item = s.graph.get_item(ids["t_secret"])
    assert item is not None and item.store == ITEM_STORE and item.user_id == "user-1"
    emb = s.graph.find_items(s.tenant_id, "user-1", kinds=[ItemKind.EMBEDDING])
    assert all(e.store == VECTOR_STORE for e in emb)


def test_declared_context_and_inputs_become_edges() -> None:
    s, _ = build()
    ids = plant(s)
    summary = lineage_id(s, SUMMARY, "s1")
    d = s.graph.derivation_for_output(summary)
    assert d is not None
    assert d.input_item_ids == []
    assert set(ids.values()) <= set(d.context_item_ids)
    fact = s.graph.derivation_for_output(lineage_id(s, FACTS, "f_tea"))
    assert fact is not None and fact.input_item_ids == [ids["t_tea"]]
    assert fact.context_item_ids == [ids["t_tea"]]


def test_explicit_context_option_without_scope() -> None:
    s, _ = build()
    s.put(EP, "a", {"text": "alpha"})
    a = s.get(EP, "a")
    assert a is not None
    s.put(FACTS, "fa", {"text": "about alpha"}, context=[a])
    d = s.graph.derivation_for_output(lineage_id(s, FACTS, "fa"))
    assert d is not None and d.context_item_ids == [lineage_id(s, EP, "a")]


def test_plain_puts_are_reported_as_lineage_gaps() -> None:
    s, _ = build()
    s.put(EP, "a", {"text": "alpha"})
    assert s.lineage_gaps().writes_without_lineage == 1
    inner_only = InMemoryStore()
    inner_only.put(EP, "x", {"text": "direct write"})
    s2, _ = build(inner_only)
    with s2.track_context() as scope:
        s2.get(EP, "x")
    assert scope.untracked == 1 and s2.lineage_gaps().untracked_reads == 1


def test_unknown_declared_item_is_refused_and_adopt_fixes_it() -> None:
    inner = InMemoryStore()
    inner.put(EP, "x", {"text": "direct write"})
    s, _ = build(inner)
    found = inner.get(EP, "x")
    assert isinstance(found, Item)
    with pytest.raises(UntrackedItemError):
        s.put(FACTS, "f", {"text": "derived"}, context=[found])
    with pytest.raises(UntrackedItemError):
        s.lineage_id("01ARZ3NDEKTSV4RRFFQ69G5FAV")
    assert len(s.adopt(EP)) == 1
    assert s.adopt(EP) == []  # idempotent
    s.put(FACTS, "f", {"text": "derived"}, context=[found])


def test_nested_scopes_share_reads_with_the_outer_scope() -> None:
    s, _ = build()
    s.put(EP, "a", {"text": "alpha"})
    with s.track_context() as outer:
        with s.track_context() as inner_scope:
            s.get(EP, "a")
        assert inner_scope.item_ids == outer.item_ids != []


def test_failed_write_leaves_no_live_lineage_row() -> None:
    inner = FlakyStore(index=index())  # type: ignore[arg-type]
    s, _ = build(inner)
    inner.fail = True
    with pytest.raises(RuntimeError):
        s.put(EP, "a", {"text": "alpha"})
    assert s.graph.find_items(s.tenant_id) == []


def test_overwrite_drops_vectors_of_fields_the_new_value_lacks() -> None:
    s, inner = build()
    s.put(EP, "a", {"text": f"{SECRET} old text"})
    s.put(EP, "a", {"other": "no indexed field now"})
    assert SECRET not in inner_dump(inner)  # type: ignore[arg-type]
    assert list(s.backend.vector_rows()) == []


# ---------------------------------------------------------------- forgetting


def test_forget_secret_episode_is_verified_and_leaves_no_trace() -> None:
    s, inner = build()
    ids = plant(s)
    assert SECRET in inner_dump(inner)  # type: ignore[arg-type]
    res = forget_ids(s, [ids["t_secret"]])
    assert res.status == "completed"
    assert res.certificate is not None
    assert res.certificate.status is CertificateStatus.VERIFIED, res.certificate.status_reasons
    assert_no_trace(s, inner)  # type: ignore[arg-type]
    # the other episodes, their facts and the other user survive; mixed items are deleted
    assert s.get(EP, "t_tea") is not None and s.get(FACTS, "f_chess") is not None
    assert s.get(OTHER, "z") is not None
    assert s.get(FACTS, "f_secret") is None
    assert s.get(SUMMARY, "s1") is None and s.get(PROFILE, "p") is None
    assert set(res.plan.counts()["delete"]) >= {"document", "embedding"}
    assert {i.store for i in res.plan.items} == {ITEM_STORE, VECTOR_STORE}


def test_forget_namespace_covers_every_user_under_the_prefix() -> None:
    s, inner = build()
    plant(s)
    results = s.forget_namespace(("memories",), requested_by="tester")
    assert set(results) == {"user-1", "user-2"}
    assert all(
        r.certificate is not None and r.certificate.status is CertificateStatus.VERIFIED
        for r in results.values()
    )
    assert s.search(("memories",), limit=50) == []
    assert inner._data == {} and inner._vectors == {}  # type: ignore[attr-defined]


def test_forget_namespace_dry_run_changes_nothing() -> None:
    s, _ = build()
    plant(s)
    res = s.forget_namespace(EP, requested_by="tester", dry_run=True)
    assert res["user-1"].status == "planned"
    assert s.get(EP, "t_secret") is not None


def test_forget_namespace_also_removes_untracked_values_and_items_the_agent_deleted() -> None:
    s, inner = build()
    s.put(EP, "gone", {"text": f"{SECRET} written then deleted by the agent"})
    with s.track_context():
        s.get(EP, "gone")
        s.put(FACTS, "derived", {"text": f"fact about {SECRET}"})
    s.delete(EP, "gone")
    inner.put(EP, "direct", {"text": f"{SECRET} written behind the wrapper's back"})
    res = s.forget_namespace(EP, requested_by="tester")
    cert = res["user-1"].certificate
    # the value the agent deleted earlier cannot be read for probing, and the certificate says so
    assert cert is not None and cert.status is CertificateStatus.INCOMPLETE
    assert any("probes were not available" in r for r in cert.status_reasons)
    assert SECRET not in inner_dump(inner)  # type: ignore[arg-type]
    assert s.get(FACTS, "derived") is None


def test_writes_after_a_forget_cannot_derive_from_forgotten_items() -> None:
    s, inner = build()
    plant(s)
    stale = s.get(EP, "t_secret")
    summary = s.get(SUMMARY, "s1")
    assert stale is not None and summary is not None
    forget_ids(s, [lineage_id(s, EP, "t_secret")])
    with pytest.raises(ForgottenInputError):
        s.put(FACTS, "new", {"text": "derived from the old read"}, context=[stale])
    with pytest.raises(ForgottenInputError):
        with s.track_context(summary):
            s.put(FACTS, "new2", {"text": "derived from the old summary"})
    assert s.get(FACTS, "new") is None and s.get(FACTS, "new2") is None
    # rebuilding from clean inputs works and carries no forgotten ancestor
    with s.track_context():
        hits = s.search(EP, query="user", limit=10)
        s.put(SUMMARY, "s1", {"text": " | ".join(h.value["text"] for h in hits)})
    new = lineage_id(s, SUMMARY, "s1")
    assert SECRET not in inner_dump(inner)  # type: ignore[arg-type]
    forgotten = {
        i.id
        for i in s.graph.find_items(s.tenant_id, include_tombstoned=True)
        if s.graph.is_tombstoned(i.id)
    }
    assert not (s.graph.ancestors([new]) & forgotten)


def test_overwritten_old_version_can_be_forgotten_without_deleting_its_successor() -> None:
    s, _ = build()
    s.put(EP, "a", {"text": "version one"})
    old = lineage_id(s, EP, "a")
    s.put(EP, "a", {"text": "version two"})
    res = forget_ids(s, [old])
    assert res.status in ("completed", "completed_pending")
    found = s.get(EP, "a")
    assert found is not None and found.value["text"] == "version two"


def test_crash_at_every_step_then_resume_ends_verified_without_trace() -> None:
    s0, _ = build()
    ids0 = plant(s0)
    total = len(forget_ids(s0, [ids0["t_secret"]]).plan.steps)

    class Crash(Exception):
        pass

    for idx in range(total):
        s, inner = build()
        ids = plant(s)
        req = ForgetRequest(
            tenant_id=s.tenant_id,
            user_id="user-1",
            scope=ItemScope(ids=[ids["t_secret"]]),
            requested_by="tester",
            dry_run=False,
        )

        def hook(point: str, step: Any, at: int = idx) -> None:
            if point == "effect" and step.idx == at:
                raise Crash

        with pytest.raises(Crash):
            forget(s.memory, req, fault=hook)
        res = resume(s.memory, req.request_id)
        assert res.status == "completed", idx
        assert SECRET not in inner_dump(inner), idx  # type: ignore[arg-type]
        assert SECRET not in graph_dump(s), idx


# ---------------------------------------------------------------- honest gaps


class OpaqueStore(BaseStore):
    """A BaseStore ForgetSafe cannot look inside (stands in for any third-party store)."""

    def __init__(self) -> None:
        self._inner = InMemoryStore(index=index())  # type: ignore[arg-type]

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        return self._inner.batch(ops)

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await self._inner.abatch(ops)


def test_store_type_that_cannot_be_inspected_is_never_verified() -> None:
    s, _ = build(OpaqueStore())
    ids = plant(s)
    res = forget_ids(s, [ids["t_secret"]])
    assert res.certificate is not None
    assert res.certificate.status is not CertificateStatus.VERIFIED
    assert any(
        "not physically removed" in r or "cannot" in r for r in res.certificate.status_reasons
    )
    assert s.get(EP, "t_secret") is None  # the library delete still happened


def test_vectors_that_survive_the_delete_fail_the_certificate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inner = FlakyStore(index=index())  # type: ignore[arg-type]
    s, _ = build(inner)
    ids = plant(s)
    # the inner delete leaves vectors behind (as SqliteStore does) and cleanup is broken
    monkeypatch.setattr(InMemoryBackend, "drop_vectors", lambda self, ns, key: 0)
    inner.keep_vectors = True
    res = forget_ids(s, [ids["t_secret"]])
    assert res.certificate is not None
    assert res.certificate.status is not CertificateStatus.VERIFIED


# ---------------------------------------------------------------- async


async def test_async_paths_record_lineage_and_forget() -> None:
    s, inner = build()
    await s.aput(EP, "t_secret", {"text": f"I adore {SECRET} the pet."})
    await s.aput(EP, "t_tea", {"text": "I like green tea."})
    ep = await s.aget(EP, "t_secret")
    assert ep is not None
    with s.track_context():
        hits = await s.asearch(EP, query="pet", limit=5)
        await s.aput(SUMMARY, "s", {"text": " ".join(h.value["text"] for h in hits)}, inputs=[ep])
    assert await s.alist_namespaces(prefix=("memories",))
    res = await s.aforget_namespace(EP, requested_by="tester")
    cert = res["user-1"].certificate
    assert cert is not None and cert.status is CertificateStatus.VERIFIED
    assert SECRET not in inner_dump(inner)  # type: ignore[arg-type]
    assert await s.aget(SUMMARY, "s") is None  # derived from the forgotten episode


# ---------------------------------------------------------------- SQLite


@pytest.fixture
def sqlite_store(tmp_path: Path) -> Any:
    pytest.importorskip("langgraph.store.sqlite")
    pytest.importorskip("sqlite_vec")
    from langgraph.store.sqlite import SqliteStore

    path = tmp_path / "mem.db"
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    inner = SqliteStore(conn, index=index())  # type: ignore[arg-type]
    inner.setup()
    return path, conn, inner


def test_sqlite_forget_is_verified_and_the_file_holds_no_secret(sqlite_store: Any) -> None:
    path, conn, inner = sqlite_store
    s, _ = build(inner)
    ids = plant(s)
    assert s.backend.kind == "sqlite"
    assert SECRET.encode() in path.read_bytes() + Path(f"{path}-wal").read_bytes()
    res = forget_ids(s, [ids["t_secret"]])
    assert res.certificate is not None
    assert res.certificate.status is CertificateStatus.VERIFIED, res.certificate.status_reasons
    blob = path.read_bytes() + Path(f"{path}-wal").read_bytes()
    assert SECRET.encode() not in blob
    assert conn.execute(
        "SELECT COUNT(*) FROM store_vectors v WHERE NOT EXISTS (SELECT 1 FROM store s WHERE s.prefix=v.prefix AND s.key=v.key)"
    ).fetchone() == (0,)
    assert s.get(EP, "t_tea") is not None


def test_sqlite_own_delete_orphans_vectors_and_the_wrapper_cleans_them(sqlite_store: Any) -> None:
    _, conn, inner = sqlite_store
    s, _ = build(inner)
    s.put(EP, "a", {"text": f"{SECRET} here"})
    s.put(EP, "b", {"text": "harmless"})
    inner.delete(EP, "a")  # the library's own delete: store_vectors rows stay behind
    assert s.backend.orphan_vector_count() == 1  # type: ignore[attr-defined]
    assert "orphaned vector row" in s.backend.residual_risk()
    s.delete(EP, "b")  # through the wrapper the vectors go with the item
    assert s.backend.orphan_vector_count() == 1  # type: ignore[attr-defined]
    assert s.backend.compact() is True
    assert s.backend.orphan_vector_count() == 0  # type: ignore[attr-defined]


def test_sqlite_orphan_vector_is_a_trace_until_escalated_or_compacted(sqlite_store: Any) -> None:
    _, _, inner = sqlite_store
    s, _ = build(inner)
    ids = plant(s)
    inner.delete(EP, "t_tea")  # leaves an orphaned vector of a harmless item
    hits = s.vectors.search(_fe.embed(["I like green tea."])[0], 3)
    assert any(h.key.startswith("orphan:") or h.score > 0.9 for h in hits)
    res = forget_ids(s, [ids["t_secret"]])
    assert res.certificate is not None


def test_sqlite_wal_deletes_are_pending_until_compaction(sqlite_store: Any) -> None:
    _, _, inner = sqlite_store
    s, _ = build(inner)
    s.put(EP, "a", {"text": "to be deleted"})
    item_id = lineage_id(s, EP, "a")
    assert s.items.capabilities.requires_compaction is True
    assert s.backend.delete_is_physical() is False
    res = s.items.delete(item_id)
    assert res.physically_removed is False
    assert item_id in s.items.pending_physical_delete()
    assert s.items.compact() == 1
    assert s.items.pending_physical_delete() == frozenset()


def test_sqlite_ttl_expired_rows_stay_readable_until_swept(sqlite_store: Any) -> None:
    _, conn, inner = sqlite_store
    s, _ = build(inner)
    s.put(EP, "a", {"text": "short lived"}, ttl=0.0001)
    conn.execute("UPDATE store SET expires_at = '2000-01-01 00:00:00'")
    assert s.get(EP, "a") is not None  # still returned: the store filters nothing on read
    assert "expired row" in s.backend.residual_risk()
    assert inner.sweep_ttl() == 1


# ---------------------------------------------------------------- PostgreSQL (no server)


class FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]], count: int) -> None:
        self._rows, self.rowcount = rows, count

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class FakeConn:
    def __init__(self) -> None:
        self.sql: list[tuple[str, Any]] = []
        self.fail_vacuum = False

    def execute(self, sql: str, params: Any = ()) -> FakeCursor:
        self.sql.append((sql, params))
        if sql.startswith("VACUUM") and self.fail_vacuum:
            raise RuntimeError("cannot vacuum inside a transaction block")
        if "embedding::text" in sql:
            return FakeCursor([("memories.user-1.episodes", "a", "text", "[0.5,0.5]")], 1)
        return FakeCursor([], 1)


def test_postgres_backend_never_claims_physical_delete_before_vacuum_full() -> None:
    inner = InMemoryStore(index=index())  # type: ignore[arg-type]
    conn = FakeConn()
    backend = PostgresBackend(inner, conn)
    s = ForgetSafeStore(inner, tenant_id="t", llm=FakeLLM())
    s.backend = backend
    s.items._backend = backend
    s.vectors._backend = backend
    s.put(EP, "a", {"text": "to be deleted"})
    res = s.items.delete(lineage_id(s, EP, "a"))
    assert res.physically_removed is False
    assert any(q.startswith("DELETE FROM store_vectors") and "%s" in q for q, _ in conn.sql)
    assert [(ns, k) for ns, k, _p, _v in backend.vector_rows()] == [(EP, "a")]
    conn.fail_vacuum = True
    assert backend.compact() is False and "RuntimeError" in backend.residual_risk()
    conn.fail_vacuum = False
    assert backend.compact() is True and backend.delete_is_physical() is True
    assert any(q == "VACUUM FULL store" for q, _ in conn.sql)
