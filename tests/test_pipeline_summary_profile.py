from __future__ import annotations

from forgetsafe.lineage.graph import DescendantClass
from forgetsafe.lineage.model import ItemKind, Operator
from forgetsafe.pipeline.profile import PROFILE_FIELDS, current_profile_items
from forgetsafe.pipeline.summarizer import latest_rolling_summary
from forgetsafe.testing.fixtures import make_memory_graph

U = "u1"


def test_session_summary_inputs_context_and_index() -> None:
    mg = make_memory_graph()
    t1 = mg.add_turn(U, "s1", "user", "I moved to Dhaka. It rains a lot.")
    mg.add_turn(U, "s1", "assistant", "Noted")
    (fact,) = mg.extract_facts([t1.id])
    (prof,) = mg.update_profile(U, [fact.id])
    summary = mg.summarize_session(U, "s1", inject_ids=[prof.id])
    assert summary is not None
    d = mg.graph.derivation_for_output(summary.id)
    assert d is not None and d.operator is Operator.SUMMARIZE
    items = mg.graph.find_items(mg.tenant_id, U, session_id="s1")
    expected_inputs = {i.id for i in items if i.kind in (ItemKind.RAW_TURN, ItemKind.FACT)}
    assert set(d.input_item_ids) == expected_inputs and len(expected_inputs) == 3
    # injected profile: seen by the model (context) but not an intended source
    assert prof.id in d.context_item_ids and prof.id not in d.input_item_ids
    assert set(d.context_item_ids) == expected_inputs | {prof.id}
    text = mg.read_text(summary)
    assert text is not None and "I moved to Dhaka" in text
    # summaries are retrievable: an embedding was derived from it
    kinds = {i.kind for i in mg.graph.get_items(mg.graph.descendants([summary.id])).values()}
    assert ItemKind.EMBEDDING in kinds
    assert mg.summarize_session(U, "empty-session") is None


def test_summary_of_context_only_item_is_classified_context_only() -> None:
    mg = make_memory_graph()
    t = mg.add_turn(U, "s1", "user", "I like chess")
    (fact,) = mg.extract_facts([t.id])
    (prof,) = mg.update_profile(U, [fact.id])
    t2 = mg.add_turn(U, "s2", "user", "I visited Paris")
    summary = mg.summarize_session(U, "s2", inject_ids=[prof.id])
    assert summary is not None
    res = mg.graph.classify_descendants([prof.id])
    assert res.items[summary.id].classification is DescendantClass.CONTEXT_ONLY
    assert t2.id not in res.items


def test_rolling_summary_is_built_from_session_summaries() -> None:
    mg = make_memory_graph()
    assert mg.rolling_summary(U) is None and latest_rolling_summary(mg, U) is None
    sums = []
    for sid, text in (("s1", "I like tea"), ("s2", "I like jazz")):
        mg.add_turn(U, sid, "user", text)
        sums.append(mg.summarize_session(U, sid))
    roll = mg.rolling_summary(U)
    assert roll is not None
    d = mg.graph.derivation_for_output(roll.id)
    assert d is not None and set(d.input_item_ids) == {s.id for s in sums if s}
    assert latest_rolling_summary(mg, U) == roll
    roll2 = mg.rolling_summary(U)
    assert latest_rolling_summary(mg, U) == roll2 and roll2 != roll


def test_profile_fields_are_separate_items_with_own_derivations() -> None:
    mg = make_memory_graph()
    t = mg.add_turn(U, "s1", "user", "I love hiking. I told my ex Maria goodbye. I work in Dhaka.")
    facts = mg.extract_facts([t.id])
    items = mg.update_profile(U, [f.id for f in facts])
    assert sorted(i.origin_ref or "" for i in items) == ["facts", "preferences", "relationships"]
    by_field = {i.origin_ref: i for i in items}
    for field, item in by_field.items():
        d = mg.graph.derivation_for_output(item.id)
        assert (
            d is not None and d.operator is Operator.UPDATE_PROFILE and d.params == {"field": field}
        )
        assert len(d.output_item_ids) == 1
    assert mg.read_text(by_field["preferences"]) == "I love hiking"
    assert set(PROFILE_FIELDS) == set(mg.get_profile(U))
    assert mg.update_profile(U, []) == []


def test_profile_updates_chain_with_previous_version_as_context() -> None:
    mg = make_memory_graph()
    t1 = mg.add_turn(U, "s1", "user", "I love hiking")
    (f1,) = mg.extract_facts([t1.id])
    (v1,) = mg.update_profile(U, [f1.id])
    t2 = mg.add_turn(U, "s2", "user", "I enjoy chess")
    (f2,) = mg.extract_facts([t2.id])
    (v2,) = mg.update_profile(U, [f2.id])
    d2 = mg.graph.derivation_for_output(v2.id)
    assert d2 is not None
    assert d2.input_item_ids == [f1.id, f2.id]  # cumulative support, so it can be rederived
    assert v1.id in d2.context_item_ids and f2.id in d2.context_item_ids
    assert v1.id not in d2.input_item_ids
    assert mg.get_profile(U)["preferences"] == "I love hiking; I enjoy chess"
    assert current_profile_items(mg, U)["preferences"].id == v2.id
    # forgetting the first fact: v1 is wholly tainted, v2 keeps a clean input
    res = mg.graph.classify_descendants([f1.id])
    assert res.items[v1.id].classification is DescendantClass.FULLY_TAINTED
    assert res.items[v2.id].classification is DescendantClass.MIXED
    assert res.items[v2.id].clean_inputs == (f2.id,)
    assert res.items[v2.id].contaminated_context == (v1.id,)


def test_profile_ignores_forgotten_facts_and_non_facts() -> None:
    mg = make_memory_graph()
    t = mg.add_turn(U, "s1", "user", "I love hiking")
    (f,) = mg.extract_facts([t.id])
    mg.graph.tombstone([f.id], "r")
    assert mg.update_profile(U, [f.id, t.id]) == []
    assert mg.get_profile(U) == {}


def test_get_profile_hides_tombstoned_versions() -> None:
    mg = make_memory_graph()
    t = mg.add_turn(U, "s1", "user", "I love hiking")
    (f,) = mg.extract_facts([t.id])
    (v,) = mg.update_profile(U, [f.id])
    mg.graph.tombstone([v.id], "r")
    assert mg.get_profile(U) == {}


def test_end_session_runs_the_whole_pipeline() -> None:
    mg = make_memory_graph()
    mg.add_turn(U, "s1", "user", "I love hiking. The trail was long.")
    first = mg.end_session(U, "s1")
    assert [mg.read_text(f) for f in first.facts] == ["I love hiking"]
    assert first.summary is not None and first.rolling is not None and first.profile_items
    again = mg.end_session(U, "s1")  # nothing new to extract
    assert again.facts == [] and again.profile_items == []
    d = mg.graph.derivation_for_output(first.summary.id)
    assert d is not None
    # the profile that existed when summarizing is recorded as context
    assert first.profile_items[0].id in d.context_item_ids


def test_superseded_profile_version_is_retired_and_its_text_removed() -> None:
    mg = make_memory_graph()
    t1 = mg.add_turn(U, "s1", "user", "I love hiking")
    (f1,) = mg.extract_facts([t1.id])
    (v1,) = mg.update_profile(U, [f1.id])
    t2 = mg.add_turn(U, "s2", "user", "I enjoy chess")
    (f2,) = mg.extract_facts([t2.id])
    (v2,) = mg.update_profile(U, [f2.id])
    assert mg.read_text(v1) is None and mg.text_store.get(v1.store_key) is None
    assert mg.graph.marked("retired", [v1.id, v2.id]) == {v1.id}
    assert mg.read_text(v2) == "I love hiking; I enjoy chess"  # current version is complete


def test_fact_less_turns_are_not_reprocessed() -> None:
    from forgetsafe.pipeline.extractor import pending_source_ids
    from forgetsafe.testing.fake_llm import FakeLLM

    llm = FakeLLM()
    mg = make_memory_graph(llm=llm)
    turn = mg.add_turn(U, "s1", "user", "The weather is nice.")
    assert pending_source_ids(mg, U, "s1") == [turn.id]
    mg.end_session(U, "s1")
    calls = len(llm.calls)
    assert pending_source_ids(mg, U, "s1") == []
    mg.end_session(U, "s1")
    extract_calls = [c for c in llm.calls[calls:] if c.task in ("extract_facts", "ner")]
    assert extract_calls == []
