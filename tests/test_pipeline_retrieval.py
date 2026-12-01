from __future__ import annotations

import json

import pytest
from sqlalchemy import select

from forgetsafe.lineage.graph import DescendantClass, items_t
from forgetsafe.lineage.model import ItemKind, Operator
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.pipeline.retrieval import EPHEMERAL_STORE
from forgetsafe.testing.fixtures import make_memory_graph

U = "u1"


def seeded() -> tuple[MemoryGraph, dict[str, str]]:
    mg = make_memory_graph()
    ids: dict[str, str] = {}
    for key, text in (
        ("dhaka", "I live in Dhaka near the river"),
        ("tea", "I drink green tea every morning"),
        ("chess", "I play chess on weekends"),
    ):
        t = mg.add_turn(U, "s1", "user", text)
        (f,) = mg.extract_facts([t.id])
        ids[key] = f.id
    return mg, ids


def test_retrieve_ranks_by_similarity_and_records_cache_lineage() -> None:
    mg, ids = seeded()
    res = mg.retrieve(U, "where do I live in Dhaka", k=2)
    assert [m.item_id for m in res][0] == ids["dhaka"] and len(res) == 2
    assert res[0].score >= res[1].score and res[0].kind is ItemKind.FACT
    caches = mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.CACHE_ENTRY])
    assert len(caches) == 1
    d = mg.graph.derivation_for_output(caches[0].id)
    assert d is not None and d.operator is Operator.CACHE
    assert set(d.input_item_ids) == {m.item_id for m in res}
    # forgetting any returned memory reaches the cache
    for m in res:
        assert caches[0].id in mg.graph.descendants([m.item_id])
    only = mg.graph.classify_descendants([res[0].item_id])
    assert only.items[caches[0].id].classification is DescendantClass.MIXED


def test_cache_hit_creates_no_new_derivation_until_index_changes() -> None:
    mg, ids = seeded()
    first = mg.retrieve(U, "Dhaka", k=2)
    n = len(mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.CACHE_ENTRY]))
    again = mg.retrieve(U, "Dhaka", k=2)
    assert again == first
    assert len(mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.CACHE_ENTRY])) == n
    t = mg.add_turn(U, "s2", "user", "I moved to Dhaka again")
    mg.extract_facts([t.id])
    after = mg.retrieve(U, "Dhaka", k=2)
    assert len(mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.CACHE_ENTRY])) == n + 1
    assert any("again" in m.text for m in after)


def test_query_text_is_never_stored() -> None:
    mg, _ = seeded()
    mg.retrieve(U, "SECRET-QUERY-TEXT", k=2)
    assert list(mg.text_store.scan_text(lambda t: "SECRET-QUERY-TEXT" in t)) == []
    with mg.graph.engine.connect() as c:
        rows = c.execute(select(items_t)).fetchall()
    assert "SECRET-QUERY-TEXT" not in json.dumps([str(r) for r in rows])


def test_forgotten_results_are_filtered_and_stale_cache_is_not_served() -> None:
    mg, ids = seeded()
    before = mg.retrieve(U, "Dhaka river", k=3)
    assert ids["dhaka"] in [m.item_id for m in before]
    mg.graph.tombstone([ids["dhaka"]], "r")
    after = mg.retrieve(U, "Dhaka river", k=3)
    assert ids["dhaka"] not in [m.item_id for m in after]
    assert all("Dhaka" not in m.text for m in after)


def test_embedding_tombstone_alone_hides_a_memory() -> None:
    mg, ids = seeded()
    emb = next(
        i
        for i in mg.graph.get_items(mg.graph.descendants([ids["tea"]])).values()
        if i.kind is ItemKind.EMBEDDING
    )
    mg.graph.tombstone([emb.id], "r")
    assert ids["tea"] not in [m.item_id for m in mg.retrieve(U, "green tea morning", k=5)]


def test_retrieval_is_isolated_per_user_even_when_search_is_shared() -> None:
    mg, ids = seeded()
    other = mg.add_turn("u2", "s9", "user", "I live in Dhaka too")
    (of,) = mg.extract_facts([other.id])
    got = [m.item_id for m in mg.retrieve("u2", "Dhaka", k=5)]
    assert got == [of.id]
    assert of.id not in [m.item_id for m in mg.retrieve(U, "Dhaka", k=5)]


def test_retrieve_with_nothing_indexed_returns_empty_and_still_caches() -> None:
    mg = make_memory_graph()
    assert mg.retrieve(U, "anything", k=3) == []
    caches = mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.CACHE_ENTRY])
    assert len(caches) == 1 and mg.graph.derivation_for_output(caches[0].id) is not None


def test_search_widens_past_hidden_hits() -> None:
    mg = make_memory_graph()
    for i in range(12):
        t = mg.add_turn(U, "s", "user", f"I like pizza number {i}")
        mg.extract_facts([t.id])
    # tombstone the 8 best matches' sources so the first fetch is crowded out
    best = mg.retrieve(U, "pizza number", k=8)
    mg.graph.tombstone([m.item_id for m in best], "r")
    rest = mg.retrieve(U, "pizza number", k=3)
    assert len(rest) == 3 and not {m.item_id for m in rest} & {m.item_id for m in best}


def test_answer_uses_memories_and_profile_and_records_audit_only() -> None:
    mg = make_memory_graph()
    t = mg.add_turn(U, "s1", "user", "I live in Dhaka")
    (f,) = mg.extract_facts([t.id])
    mg.update_profile(U, [f.id])
    ans = mg.answer(U, "Where do I live in Dhaka?", k=2)
    assert "Dhaka" in ans.text and f.id in ans.memory_ids
    # nothing about the reply is stored
    assert list(mg.text_store.scan_text(lambda x: x == ans.text)) == []
    audit = mg.graph.get_item(ans.audit_item_id)
    assert audit is not None and audit.kind is ItemKind.EXPORT and audit.store == EPHEMERAL_STORE
    d = mg.graph.derivation_for_output(audit.id)
    assert d is not None and d.params["step"] == "answer"
    profile_ids = {i.id for i in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.PROFILE])}
    assert f.id in d.input_item_ids and profile_ids <= set(d.context_item_ids)
    assert mg.read_text(audit) is None  # not a text-store item


def test_stored_assistant_reply_is_linked_to_the_memories_behind_it() -> None:
    mg = make_memory_graph()
    t = mg.add_turn(U, "s1", "user", "I live in Dhaka")
    (f,) = mg.extract_facts([t.id])
    ans = mg.answer(U, "Dhaka?", k=1)
    reply = mg.add_turn(U, "s1", "assistant", ans.text, derived_from=[ans.audit_item_id])
    assert reply.id in mg.graph.descendants([f.id])
    res = mg.graph.classify_descendants([f.id])
    assert res.items[ans.audit_item_id].classification in (
        DescendantClass.FULLY_TAINTED,
        DescendantClass.MIXED,
    )
    assert reply.id in res.items


def test_answer_without_memories() -> None:
    mg = make_memory_graph()
    ans = mg.answer(U, "who am I?")
    assert ans.text == "I don't have that information." and ans.memory_ids == ()


@pytest.mark.parametrize("k", [1, 3])
def test_retrieve_respects_k(k: int) -> None:
    mg, _ = seeded()
    assert len(mg.retrieve(U, "I", k=k)) <= k
