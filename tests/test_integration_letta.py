"""Letta integration against the real Letta managers and ORM on a local PostgreSQL.

Needs ``letta`` (>=0.16, Python >=3.11) and the ``pgserver`` wheel (bundled PostgreSQL with
pgvector); otherwise everything here is skipped. No model and no network is used: the
agent loop's tool choice is scripted, the tools themselves are Letta's own.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("letta") is None
    or importlib.util.find_spec("pgserver") is None
    or sys.version_info < (3, 11),
    reason="letta (>=0.16, py>=3.11) and pgserver are required",
)

if importlib.util.find_spec("letta") is not None and importlib.util.find_spec("pgserver"):
    from forgetsafe.forget.resolve import ItemScope
    from forgetsafe.integrations import letta as L
    from forgetsafe.lineage.model import ItemKind
    from forgetsafe.verify.certificate import CertificateStatus

SECRET = "Zebramark"


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    local = L.LocalLetta(tmp_path_factory.mktemp("letta_pg"), embedding_dim=64)
    restore = local.use_embedder(FakeEmbedder())
    yield local
    restore()
    local.stop()


class Scenario:
    """One agent, scripted like the agent loop would drive it."""

    def __init__(self, env: Any, name: str) -> None:
        self.env = env
        self.fs = L.LettaForgetSafe(
            env.bridge, env.actor, embedder=FakeEmbedder(), llm=FakeLLM(), tenant_id=name
        ).install()
        self.agent = env.create_agent(
            name, {"human": "Name: unknown", "persona": "A helpful assistant"}
        )
        self.aid = self.agent.id
        self.fs.reconcile()  # the agent's own blocks and system prompt

    def turn(self, text: str, fact: str) -> str:
        """User message, then the memory edits the model would choose, then the persisted calls."""
        env = self.env
        user = env.add_message(self.aid, "user", text)
        env.run_tool(self.aid, "archival_memory_insert", content=fact, tags=["fact"])
        env.run_tool(self.aid, "core_memory_append", label="human", content=fact)
        call = {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "core_memory_append",
                "arguments": json.dumps({"label": "human", "content": fact}),
            },
        }
        tool_calls = [call]
        env.add_message(self.aid, "assistant", f"saving: {fact}", tool_calls=tool_calls)
        env.add_message(self.aid, "tool", fact, tool_call_id="call_1")
        return str(user.id)

    def close(self) -> None:
        self.fs.uninstall()
        # Scenarios share one database; start the next one from an empty memory.
        self.fs.db.exec(
            "truncate agents, block, messages, archival_passages, archives, provider_traces,"
            " conversations cascade"
        )


def _letta(mod: str) -> Any:
    import importlib

    return importlib.import_module(f"letta.{mod}")


def _all_text(fs: Any) -> list[str]:
    hits = []
    for store in (fs.facade, fs.sweep):
        hits += list(store.scan_text(lambda t: SECRET in t))
    return hits


@pytest.fixture
def sc(env: Any, request: pytest.FixtureRequest) -> Iterator[Scenario]:
    s = Scenario(env, f"t-{request.node.name}")
    yield s
    s.close()


def planted(sc: Scenario) -> dict[str, str]:
    ids = {
        "t_secret": sc.turn(f"I adore {SECRET} the pet.", f"user adores {SECRET} the pet"),
        "t_tea": sc.turn("I like green tea.", "user likes green tea"),
        "t_chess": sc.turn("I play chess weekly.", "user plays chess weekly"),
    }
    sc.fs.reconcile()
    return ids


def test_capture_records_messages_blocks_passages_and_embeddings(sc: Scenario) -> None:
    ids = planted(sc)
    g = sc.fs.mg.graph
    kinds = {i.kind for i in g.find_items(sc.fs.mg.tenant_id)}
    assert {
        ItemKind.RAW_TURN,
        ItemKind.TOOL_OUTPUT,
        ItemKind.PROFILE,
        ItemKind.FACT,
        ItemKind.EMBEDDING,
        ItemKind.CACHE_ENTRY,
    } <= kinds
    seed = sc.fs.item_for(ids["t_secret"])
    assert seed is not None
    desc = g.descendants([seed.id])
    texts = [sc.fs.mg.text_store.get(i.store_key) for i in g.get_items(desc).values()]
    assert any(t and SECRET in t for t in texts)
    # input-only lineage: the tea passage did not come from the secret turn
    tea = [
        i
        for i in g.find_items(sc.fs.mg.tenant_id, kinds=[ItemKind.FACT])
        if "tea" in (sc.fs.mg.text_store.get(i.store_key) or "")
    ]
    assert tea and tea[0].id not in desc


def test_forget_secret_is_verified_and_leaves_no_trace(sc: Scenario) -> None:
    ids = planted(sc)
    assert _all_text(sc.fs)
    out = sc.fs.forget_letta_ids(sc.aid, [ids["t_secret"]])
    cert = out.result.certificate
    # Everything the library's API can reach is gone, but PostgreSQL's write-ahead log may
    # still hold the rows (a raw byte scan of a real cluster found them), so this is
    # VERIFIED_WITH_PENDING and says why, never plain VERIFIED.
    assert cert is not None and cert.status == CertificateStatus.VERIFIED_WITH_PENDING, (
        cert and cert.status_reasons
    )
    assert any("WAL" in r for r in cert.status_reasons)
    assert _all_text(sc.fs) == []
    db = sc.fs.db
    for table in (
        "messages",
        "block",
        "block_history",
        "archival_passages",
        "passage_tags",
        "agents",
    ):
        rows = db.rows(f'select t::text as b from "{table}" t')  # noqa: S608
        assert not any(SECRET in r["b"] for r in rows), table
    # harmless passages survive and are still searchable by their own embedding
    left = [r["text"] for r in db.rows("select text from archival_passages")]
    assert any("green tea" in t for t in left) and any("chess" in t for t in left)
    # block is scrubbed, agent and its system message still exist and are clean
    agent = db.rows("select message_ids from agents where id = :a", a=sc.aid)[0]
    assert len(agent["message_ids"]) >= 1
    assert out.result.plan.seeds


def test_prompt_copies_are_purged_per_agent(sc: Scenario) -> None:
    ids = planted(sc)
    sc.fs.db.exec(
        "insert into provider_traces (id, organization_id, agent_id, request_json, response_json,"
        " created_at, updated_at, is_deleted) select 'provider_trace-x1', :o, :a,"
        " cast(:r as json), cast('{}' as json), now(), now(), false",
        o=sc.env.actor.organization_id,
        a=sc.aid,
        r=json.dumps({"prompt": f"{SECRET} here"}),
    )
    assert any(
        k.startswith("provider_traces:") for k in sc.fs.sweep.scan_text(lambda t: SECRET in t)
    )
    out = sc.fs.forget_letta_ids(sc.aid, [ids["t_secret"]])
    assert out.purged_prompt_rows["provider_traces"] == 1
    assert out.result.certificate.status == CertificateStatus.VERIFIED_WITH_PENDING


def test_unpurged_table_is_reported_not_hidden(sc: Scenario) -> None:
    ids = planted(sc)
    sc.fs.db.exec(
        "insert into conversations (id, agent_id, organization_id, summary, created_at, updated_at,"
        " is_deleted) values ('conv-x1', :a, :o, :s, now(), now(), false)",
        a=sc.aid,
        o=sc.env.actor.organization_id,
        s=f"talked about {SECRET}",
    )
    out = sc.fs.forget_letta_ids(sc.aid, [ids["t_secret"]])
    cert = out.result.certificate
    assert cert is not None and cert.status != CertificateStatus.VERIFIED
    assert any(t.store == L.SWEEP_STORE for t in cert.content.traces)
    sc.fs.db.exec("delete from conversations where id = 'conv-x1'")


def test_unregistered_store_is_never_verified(sc: Scenario) -> None:
    ids = planted(sc)
    sc.fs.mg._stores.pop(L.LETTA_STORE)  # a store the engine cannot reach
    out = sc.fs.forget_letta_ids(sc.aid, [ids["t_secret"]])
    assert out.result.certificate is not None
    assert out.result.certificate.status != CertificateStatus.VERIFIED


def test_crash_and_resume(sc: Scenario) -> None:
    ids = planted(sc)

    def boom(when: str, step: Any) -> None:
        if when == "effect" and step.phase.value == "delete" and step.idx > 3:
            raise RuntimeError("crash")

    seed = sc.fs.item_for(ids["t_secret"])
    assert seed is not None
    with pytest.raises(RuntimeError):
        sc.fs.forget(ItemScope(ids=[seed.id]), user_id=sc.aid, fault=boom)
    rid = (
        sc.fs.mg.graph.engine.connect()
        .exec_driver_sql("select request_id from forget_requests order by created_at desc limit 1")
        .scalar()
    )
    assert isinstance(rid, str)
    res = sc.fs.resume(rid).result
    assert res.certificate is not None
    assert _all_text(sc.fs) == []


def test_old_versions_are_vacuumed_and_pending_is_listed(sc: Scenario) -> None:
    ids = planted(sc)
    seed = sc.fs.item_for(ids["t_secret"])
    assert seed is not None
    key = next(iter(sc.fs.messages.scan_text(lambda t: SECRET in t)))
    res = sc.fs.messages.delete(key)
    assert res.physically_removed is False
    assert key in sc.fs.messages.pending_physical_delete()
    assert sc.fs.messages.compact() >= 1
    assert sc.fs.messages.pending_physical_delete() == frozenset()


def test_facade_routing_and_unsupported_writes(sc: Scenario) -> None:
    f = sc.fs.facade
    f.put("req-payload", "x")
    assert f.get("req-payload") == "x" and f.exists("req-payload")
    assert f.delete("req-payload").physically_removed
    with pytest.raises(L.LettaIntegrationError):
        f.put("message-1", "x")
    with pytest.raises(L.LettaIntegrationError):
        sc.fs.messages.put("message-1", "x")
    with pytest.raises(L.LettaIntegrationError):
        sc.fs.blocks.put("block-1", "x")
    assert L.split_key("a@3") == ("a", "3") and L.split_key("a") == ("a", None)
    # PostgreSQL's WAL is always a residual risk; nothing else is reported in this setup
    assert sc.fs.facade.residual_risk() == (
        "PostgreSQL WAL may retain deleted rows until segments are recycled or archived"
    )
    assert sc.fs.facade.capabilities.requires_compaction


def test_passage_vector_search_and_delete(sc: Scenario) -> None:
    planted(sc)
    q = FakeEmbedder().embed(["user adores Zebramark the pet"])[0]
    hits = sc.fs.passages.search(q, 3)
    assert hits and hits[0].score > 0.9
    vec = sc.fs.passages.get(hits[0].key)
    assert vec is not None and vec.shape[0] == L.EMBEDDING_DIM
    res = sc.fs.passages.delete(hits[0].key)
    assert not res.physically_removed and not sc.fs.passages.exists(hits[0].key)
    assert sc.fs.passages.delete(hits[0].key).physically_removed  # idempotent


def test_block_delete_mode_and_checkpoint(env: Any) -> None:
    s = Scenario(env, "t-blockdel")
    s.fs.blocks.ctx.block_delete = "delete"
    try:
        s.turn(f"I adore {SECRET}", f"likes {SECRET}")
        rows = s.fs.db.rows("select block_id from blocks_agents where agent_id = :a", a=s.aid)
        bid = rows[0]["block_id"]
        env.bridge.run(
            _letta("services.block_manager")
            .BlockManager()
            .checkpoint_block_async(bid, env.actor, agent_id=s.aid)
        )
        assert s.fs.db.rows("select 1 from block_history where block_id = :b", b=bid)
        for r in s.fs.db.rows(
            "select id from block where id in (select block_id from blocks_agents"
            " where agent_id = :a)",
            a=s.aid,
        ):
            for k in list(s.fs.blocks.scan_text(lambda t: True)):
                if k.startswith(r["id"]) or k.startswith("block_hist-"):
                    s.fs.blocks.delete(k)
        assert not s.fs.db.rows("select 1 from block_history where block_id = :b", b=bid)
    finally:
        s.close()


def test_context_modes_and_uninstall(env: Any) -> None:
    s = Scenario(env, "t-window")
    s.fs.context_mode = "window"
    first = s.turn("first", "fact one")
    # the real agent loop keeps recent messages in agents.message_ids
    s.fs.db.exec(
        "update agents set message_ids = cast(:m as json) where id = :a",
        m=json.dumps([s.agent.message_ids[0], first]),
        a=s.aid,
    )
    ids = [first, s.turn("second", "fact two")]
    second_fact = [
        i
        for i in s.fs.mg.graph.find_items("t-window", s.aid, kinds=[ItemKind.FACT])
        if "two" in (s.fs.mg.text_store.get(i.store_key) or "")
    ][0]
    d = s.fs.mg.graph.derivation_for_output(second_fact.id)
    assert d is not None
    first_item = s.fs.item_for(ids[0])
    assert first_item is not None and first_item.id in d.context_item_ids
    with s.fs.triggered_by(s.aid, [ids[0]]):
        pass
    s.close()
    core = _letta("services.tool_executor.core_tool_executor").LettaCoreToolExecutor
    assert not getattr(core.execute, "_forgetsafe", False)


def test_bridge_refuses_reentry_and_sweep_helpers(env: Any) -> None:
    b = L.LettaBridge()

    async def inner() -> None:
        with pytest.raises(L.LettaIntegrationError):
            b.run(inner2())

    async def inner2() -> None:
        return None

    b.run(inner())
    b.close()
    assert L.have_local_postgres()
    s = L.LettaSweepStore(
        L._Ctx(L._Db(env.bridge), env.actor), tables=["conversations", "bad name"]
    )
    assert s.capabilities.supports_hard_delete is False
    assert not s.delete("conversations:x").physically_removed
    assert not s.exists("nonsense")
    assert s.pending_physical_delete() == frozenset() and s.residual_risk() == ""
    assert s.compact() == 0


def test_checkpoint_history_is_forgotten_too(sc: Scenario) -> None:
    ids = planted(sc)
    bid = sc.fs.db.rows("select block_id from blocks_agents where agent_id = :a", a=sc.aid)[0][
        "block_id"
    ]
    sc.env.bridge.run(
        _letta("services.block_manager")
        .BlockManager()
        .checkpoint_block_async(bid, sc.env.actor, agent_id=sc.aid)
    )
    sc.fs.reconcile()
    hist = sc.fs.db.rows("select value from block_history")
    assert hist and any(SECRET in h["value"] for h in hist)
    out = sc.fs.forget_letta_ids(sc.aid, [ids["t_secret"]])
    assert out.result.certificate.status == CertificateStatus.VERIFIED_WITH_PENDING
    assert sc.fs.db.rows("select 1 from block_history") == []


def test_remote_vector_mirror_is_reported_unverified(sc: Scenario) -> None:
    ids = planted(sc)
    sc.fs.db.exec("update archives set vector_db_provider = 'TPUF'")
    assert "UNVERIFIED" in sc.fs.passages.residual_risk()
    out = sc.fs.forget_letta_ids(sc.aid, [ids["t_secret"]])
    cert = out.result.certificate
    assert cert is not None and cert.status != CertificateStatus.VERIFIED
    assert any("UNVERIFIED" in r for r in cert.status_reasons)
