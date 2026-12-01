import time
from collections.abc import Iterable

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy.exc import IntegrityError

from forgetsafe.lineage.capture import make_item, make_subject, record_item, tracked
from forgetsafe.lineage.graph import (
    DescendantClass,
    LineageError,
    LineageGraph,
    derivations_t,
    inputs_t,
    items_t,
    outputs_t,
)
from forgetsafe.lineage.hashing import hash_params
from forgetsafe.lineage.model import ItemKind, ItemStatus, MemoryItem, Operator, new_ulid


def raw(g: LineageGraph, name: str = "x") -> MemoryItem:
    return record_item(
        g,
        kind=ItemKind.RAW_TURN,
        tenant_id="t",
        user_id="u",
        content=name,
        store="s",
        store_key=new_ulid(),
    )


def derived(
    g: LineageGraph,
    inputs: Iterable[MemoryItem],
    context: Iterable[MemoryItem] = (),
    kind: ItemKind = ItemKind.FACT,
    op: Operator = Operator.SUMMARIZE,
) -> MemoryItem:
    out = make_item(
        g, kind=kind, tenant_id="t", user_id="u", content="d", store="s", store_key=new_ulid()
    )
    with g.derive(op, inputs=inputs, context=context) as d:
        d.output(out)
    return out


@pytest.fixture
def g() -> LineageGraph:
    return LineageGraph()


def test_item_roundtrip_with_subjects(g: LineageGraph) -> None:
    tag = make_subject(g, "t", "person", " Alice ", display="Alice", confidence=0.7)
    item = record_item(
        g,
        kind="fact",
        tenant_id="t",
        user_id="u",
        content="c",
        store="s",
        store_key="k",
        subjects=[tag],
        origin="tool",
        origin_ref="web",
    )
    got = g.get_item(item.id)
    assert got is not None
    assert got.subjects[0].value_hash == g.hash_value("t", "alice")
    assert got.subjects[0].display is None  # display is never persisted
    assert got.origin_ref == "web" and got.created_at.tzinfo is not None
    assert g.get_item(new_ulid()) is None


def test_hashes_not_comparable_across_tenants(g: LineageGraph) -> None:
    assert g.hash_value("a", "same") != g.hash_value("b", "same")
    assert g.hash_value("a", "same") == g.hash_value("a", "same")
    # a second graph on the same engine reads the stored salt
    g2 = LineageGraph(engine=g.engine)
    assert g2.hash_value("a", "same") == g.hash_value("a", "same")


def test_env_salt_overrides_table(g: LineageGraph, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGETSAFE_SALT_envt", "fixed")
    from forgetsafe.lineage.hashing import salted_hash

    assert g.hash_value("envt", "v") == salted_hash(b"fixed", "v")


def test_diamond_and_chain_closure(g: LineageGraph) -> None:
    a = raw(g)
    b = derived(g, [a])
    c = derived(g, [a])
    d = derived(g, [b, c])
    e = derived(g, [d])
    other = raw(g)
    assert g.descendants([a.id]) == {b.id, c.id, d.id, e.id}
    assert g.descendants([b.id]) == {d.id, e.id}
    assert g.descendants([other.id]) == set()
    assert g.descendants([]) == set()
    assert g.ancestors([e.id]) == {a.id, b.id, c.id, d.id}
    assert g.ancestors([a.id]) == set()


def test_context_edges_followed_only_when_requested(g: LineageGraph) -> None:
    secret, clean = raw(g), raw(g)
    out = derived(g, [clean], context=[secret])
    assert g.descendants([secret.id]) == {out.id}
    assert g.descendants([secret.id], include_context=False) == set()
    assert g.ancestors([out.id]) == {secret.id, clean.id}
    assert g.ancestors([out.id], include_context=False) == {clean.id}


def test_closure_handles_more_seeds_than_chunk(g: LineageGraph) -> None:
    seeds = [raw(g) for _ in range(5)]
    child = derived(g, seeds)
    from forgetsafe.lineage import graph as gm

    old = gm._CHUNK
    gm._CHUNK = 2
    try:
        assert g.descendants([s.id for s in seeds]) == {child.id}
    finally:
        gm._CHUNK = old


def test_classification_diamond_mixed_and_fully_tainted(g: LineageGraph) -> None:
    bad, good1, good2 = raw(g), raw(g), raw(g)
    fact = derived(g, [bad], kind=ItemKind.FACT)  # only from bad -> fully tainted
    summary = derived(g, [bad, good1, good2], kind=ItemKind.SUMMARY)  # mixed
    profile = derived(g, [summary, fact])  # one recoverable, one tainted input
    res = g.classify_descendants([bad.id])
    assert res.items[fact.id].classification is DescendantClass.FULLY_TAINTED
    assert res.items[summary.id].classification is DescendantClass.MIXED
    assert res.items[summary.id].clean_inputs == tuple(sorted([good1.id, good2.id]))
    assert res.items[profile.id].classification is DescendantClass.MIXED
    assert res.by_class(DescendantClass.FULLY_TAINTED) == [fact.id]
    # sources come before the items derived from them
    assert res.order.index(summary.id) < res.order.index(profile.id)


def test_classification_context_only(g: LineageGraph) -> None:
    bad, good = raw(g), raw(g)
    out = derived(g, [good], context=[bad])
    downstream = derived(g, [out])
    res = g.classify_descendants([bad.id])
    assert res.items[out.id].classification is DescendantClass.CONTEXT_ONLY
    assert res.items[out.id].contaminated_context == (bad.id,)
    assert res.items[downstream.id].classification is DescendantClass.MIXED or (
        res.items[downstream.id].classification is DescendantClass.FULLY_TAINTED
    )


def test_fully_tainted_when_only_inputs_are_forgotten_even_with_clean_context(
    g: LineageGraph,
) -> None:
    bad, other = raw(g), raw(g)
    out = derived(g, [bad], context=[other])
    assert g.classify_descendants([bad.id]).items[out.id].classification is (
        DescendantClass.FULLY_TAINTED
    )


def test_classification_empty_and_multiple_seeds(g: LineageGraph) -> None:
    a = raw(g)
    res = g.classify_descendants([a.id])
    assert res.items == {} and res.order == ()
    b = raw(g)
    both = derived(g, [a, b])
    assert g.classify_descendants([a.id, b.id]).items[both.id].classification is (
        DescendantClass.FULLY_TAINTED
    )


def test_tombstone_is_idempotent(g: LineageGraph) -> None:
    a = raw(g)
    g.tombstone([a.id], "req1")
    g.tombstone([a.id], "req2")
    assert g.is_tombstoned(a.id)
    got = g.get_item(a.id)
    assert got is not None and got.status is ItemStatus.TOMBSTONED
    g.set_status([a.id], ItemStatus.REDERIVED)
    got = g.get_item(a.id)
    assert got is not None and got.status is ItemStatus.REDERIVED


def test_audit_roundtrip(g: LineageGraph) -> None:
    g.append_audit("r", {"count": 1})
    g.append_audit("r", {"count": 2})
    assert [r["count"] for r in g.audit_records("r")] == [1, 2]
    assert g.audit_records("none") == []


def test_derivation_roundtrip(g: LineageGraph) -> None:
    a, c = raw(g), raw(g)
    out = make_item(
        g, kind="summary", tenant_id="t", user_id="u", content="s", store="s", store_key="k"
    )
    with g.derive("summarize", inputs=[a], context=[c.id], model_id="m", params={"t": 0}) as d:
        d.output(out)
    got = g.derivation_for_output(out.id)
    assert got is not None and got.id == d.derivation.id  # type: ignore[union-attr]
    assert got.input_item_ids == [a.id] and got.context_item_ids == [c.id]
    assert got.params == {"t": 0} and got.params_hash == hash_params({"t": 0})
    assert g.derivation_for_output(a.id) is None
    assert g.get_derivation(new_ulid()) is None


def test_derive_rolls_back_on_exception_and_runs_cleanup(g: LineageGraph) -> None:
    a = raw(g)
    out = make_item(
        g, kind="fact", tenant_id="t", user_id="u", content="s", store="s", store_key="k"
    )
    cleaned: list[str] = []
    with pytest.raises(RuntimeError):
        with g.derive("extract_facts", inputs=[a]) as d:
            d.output(out)
            d.on_rollback(lambda: cleaned.append("store"))
            raise RuntimeError("boom")
    assert cleaned == ["store"]
    assert g.get_item(out.id) is None and g.descendants([a.id]) == set()


def test_derive_commit_failure_is_atomic(g: LineageGraph) -> None:
    a = raw(g)
    out = make_item(
        g, kind="fact", tenant_id="t", user_id="u", content="s", store="s", store_key="k"
    )
    cleaned: list[int] = []
    with pytest.raises(IntegrityError):
        with g.derive("custom", inputs=[a, new_ulid()]) as d:  # unknown input id
            d.output(out)
            d.on_rollback(lambda: cleaned.append(1))
    assert cleaned == [1]
    assert g.get_item(out.id) is None  # item insert rolled back with the derivation


def test_derive_requires_output(g: LineageGraph) -> None:
    with pytest.raises(LineageError):
        with g.derive("custom"):
            pass


def test_output_cannot_have_two_producers(g: LineageGraph) -> None:
    a = raw(g)
    out = derived(g, [a])
    with pytest.raises(IntegrityError):
        with g.derive("custom", inputs=[a]) as d:
            d.output(out)


def test_tracked_decorator(g: LineageGraph) -> None:
    a, b, ctx = raw(g), raw(g), raw(g)

    @tracked(operator="summarize", model_id="m", operator_version="2")
    def summarize(items: list[MemoryItem], *, extra: MemoryItem) -> MemoryItem:
        return make_item(
            g, kind="summary", tenant_id="t", user_id="u", content="s", store="s", store_key="k1"
        )

    (out,) = summarize([a], extra=b, graph=g, context=[ctx])
    d = g.derivation_for_output(out.id)
    assert d is not None
    assert set(d.input_item_ids) == {a.id, b.id} and d.context_item_ids == [ctx.id]
    assert d.operator_version == "2" and d.model_id == "m"
    with pytest.raises(TypeError, match="context"):
        summarize([a], extra=b, graph=g)
    with pytest.raises(TypeError, match="graph"):
        summarize([a], extra=b, context=[])


def test_tracked_rolls_back_and_requires_output(g: LineageGraph) -> None:
    a = raw(g)

    @tracked(operator="custom")
    def boom(item: MemoryItem) -> MemoryItem:
        raise ValueError("x")

    @tracked(operator="custom")
    def nothing(item: MemoryItem) -> None:
        return None

    with pytest.raises(ValueError):
        boom(a, graph=g, context=[])
    with pytest.raises(LineageError):
        nothing(a, graph=g, context=[])
    assert g.descendants([a.id]) == set()


def test_cycle_detection() -> None:
    with pytest.raises(LineageError):
        LineageGraph._toposort({"a": {"b"}, "b": {"a"}})


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=14),
    edges=st.lists(
        st.tuples(st.integers(0, 13), st.integers(0, 13), st.booleans()),
        max_size=30,
    ),
)
def test_descendants_contain_everything_reachable(
    n: int, edges: list[tuple[int, int, bool]]
) -> None:
    """Random DAGs (edges only point forward) vs. a plain reachability oracle."""
    g = LineageGraph()
    nodes = [raw(g) for _ in range(n)]
    # one derivation per target node, so each node has a single producer
    per_target: dict[int, tuple[set[int], set[int]]] = {}
    for a, b, is_ctx in edges:
        a, b = a % n, b % n
        if a >= b:
            continue
        ins, ctx = per_target.setdefault(b, (set(), set()))
        (ctx if is_ctx else ins).add(a)
    for target, (ins, ctx) in sorted(per_target.items()):  # ascending: sources first
        ctx -= ins
        # replace the pre-created raw node by a derived output with the same index
        out = make_item(
            g,
            kind="fact",
            tenant_id="t",
            user_id="u",
            content=str(target),
            store="s",
            store_key=new_ulid(),
        )
        with g.derive(
            "custom", inputs=[nodes[i] for i in ins], context=[nodes[i] for i in ctx]
        ) as d:
            d.output(out)
        nodes[target] = out
    # oracle
    children: dict[str, set[str]] = {x.id: set() for x in nodes}
    for target, (ins, ctx) in per_target.items():
        for s in ins | ctx:
            children[nodes[s].id].add(nodes[target].id)
    for seed in nodes:
        seen: set[str] = set()
        stack = list(children[seed.id])
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(children[cur])
        assert g.descendants([seed.id]) == seen
        anc = g.ancestors([seed.id])
        assert all(seed.id in g.descendants([a]) for a in anc)


def test_closure_of_100k_items_under_one_second(tmp_path: pytest.TempPathFactory) -> None:
    g = LineageGraph()
    n = 100_000
    ids = [new_ulid() for _ in range(n)]
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    h = "0" * 64
    dids = [new_ulid() for _ in range(n - 1)]
    with g.engine.begin() as conn:
        conn.execute(
            items_t.insert(),
            [
                dict(
                    id=i,
                    kind="fact",
                    tenant_id="t",
                    user_id="u",
                    session_id=None,
                    created_at=now,
                    store="s",
                    store_key=i,
                    content_hash=h,
                    origin="user",
                    origin_ref=None,
                    status="live",
                )
                for i in ids
            ],
        )
        conn.execute(
            derivations_t.insert(),
            [
                dict(
                    id=d,
                    operator="custom",
                    operator_version="1",
                    model_id=None,
                    params_hash=h,
                    params={},
                    created_at=now,
                )
                for d in dids
            ],
        )
        # node k (k>=1) derives from node (k-1)//2 (a binary tree) and from k-1 as context
        conn.execute(
            outputs_t.insert(),
            [dict(item_id=ids[k], derivation_id=dids[k - 1]) for k in range(1, n)],
        )
        conn.execute(
            inputs_t.insert(),
            [dict(derivation_id=dids[k - 1], item_id=ids[(k - 1) // 2]) for k in range(1, n)],
        )
    start = time.perf_counter()
    result = g.descendants([ids[0]])
    elapsed = time.perf_counter() - start
    assert len(result) == n - 1
    assert elapsed < 1.0, f"closure took {elapsed:.2f}s"


def test_find_items_filters_and_hides_tombstones(g: LineageGraph) -> None:
    a = raw(g)
    b = record_item(
        g,
        kind="document",
        tenant_id="t",
        user_id="u2",
        content="d",
        store="s",
        store_key="k",
        session_id="s1",
        origin="tool",
        origin_ref="web",
    )
    assert [i.id for i in g.find_items("t")] == [a.id, b.id]
    assert [i.id for i in g.find_items("t", "u2")] == [b.id]
    assert [i.id for i in g.find_items("t", kinds=[ItemKind.DOCUMENT])] == [b.id]
    assert [i.id for i in g.find_items("t", session_id="s1", origin_ref="web")] == [b.id]
    assert [i.id for i in g.find_items("t", content_hash=a.content_hash)] == [a.id]
    assert g.find_items("other") == []
    from forgetsafe.lineage.model import Origin

    assert [i.id for i in g.find_items("t", origin=Origin.TOOL)] == [b.id]
    g.tombstone([a.id], "r")
    assert [i.id for i in g.find_items("t")] == [b.id]
    assert [i.id for i in g.find_items("t", include_tombstoned=True)] == [a.id, b.id]


def test_add_subjects_is_idempotent(g: LineageGraph) -> None:
    a = raw(g)
    tag = make_subject(g, "t", "topic", "health")
    g.add_subjects(a.id, [tag])
    g.add_subjects(a.id, [tag, make_subject(g, "t", "person", "maria")])
    got = g.get_item(a.id)
    assert got is not None and len(got.subjects) == 2


def test_inputs_consumed_by_operator(g: LineageGraph) -> None:
    a, b = raw(g), raw(g)
    derived(g, [a], op=Operator.EXTRACT_FACTS)
    assert g.inputs_consumed(Operator.EXTRACT_FACTS, [a.id, b.id]) == {a.id}
    assert g.inputs_consumed(Operator.SUMMARIZE, [a.id]) == set()


def test_make_item_accepts_explicit_id(g: LineageGraph) -> None:
    iid = new_ulid()
    item = make_item(
        g,
        kind="fact",
        tenant_id="t",
        user_id="u",
        content="c",
        store="s",
        store_key=iid,
        item_id=iid,
    )
    assert item.id == iid


def test_derive_complete_records_prompt_items_as_context(g: LineageGraph) -> None:
    from forgetsafe.lineage.capture import current_derivation
    from forgetsafe.pipeline.llm import Completion, Message

    a, seen = raw(g), raw(g)

    class StubLLM:
        model_id = "stub"

        def complete(self, messages: object, **params: object) -> Completion:
            return Completion("ok", (seen.id, a.id), "stub")

    out = make_item(
        g, kind="summary", tenant_id="t", user_id="u", content="s", store="s", store_key="k"
    )
    assert current_derivation() is None
    with g.derive("summarize", inputs=[a]) as d:
        assert current_derivation() is d
        d.complete(StubLLM(), [Message("user", "x")])
        d.add_context([seen, a.id])  # ids already recorded are ignored
        d.output(out)
    assert current_derivation() is None
    got = g.derivation_for_output(out.id)
    assert got is not None and got.model_id == "stub"
    assert got.input_item_ids == [a.id] and set(got.context_item_ids) == {a.id, seen.id}
    # the context edge makes `seen` an ancestor even though it was never an input
    assert out.id in g.descendants([seen.id])


def test_marks_and_content_update_and_subject_replace(g: LineageGraph) -> None:
    from forgetsafe.lineage.model import SubjectType

    a = raw(g)
    assert g.marked("m", [a.id]) == set()
    g.mark(a.id, "m")
    g.mark(a.id, "m")  # idempotent
    assert g.marked("m", [a.id, new_ulid()]) == {a.id}
    g.set_item_content(a.id, "b" * 64, ItemStatus.REDERIVED)
    got = g.get_item(a.id)
    assert got is not None and got.content_hash == "b" * 64 and got.status is ItemStatus.REDERIVED
    t1, t2 = make_subject(g, "t", "topic", "x"), make_subject(g, "t", "person", "y")
    g.add_subjects(a.id, [t1])
    g.replace_subjects(a.id, [t2])
    got = g.get_item(a.id)
    assert got is not None and [s.value_hash for s in got.subjects] == [t2.value_hash]
    assert g.find_by_subject("t", "u", SubjectType.PERSON, t2.value_hash) == [a.id]
    assert g.find_by_subject("t", "u", SubjectType.TOPIC, t1.value_hash) == []
    g.tombstone([a.id], "r")
    assert g.find_by_subject("t", "u", SubjectType.PERSON, t2.value_hash) == []


def test_transient_derivation_writes_nothing_but_still_tracks_context(g: LineageGraph) -> None:
    from forgetsafe.pipeline.llm import Completion, Message

    a = raw(g)

    class Stub:
        model_id = "s"

        def complete(self, messages: object, **p: object) -> Completion:
            return Completion("x", (a.id,), "s")

    with g.derive("custom", transient=True) as d:
        out = d.complete(Stub(), [Message("user", "q")])
    assert out.text == "x" and d.derivation is None
    with pytest.raises(LineageError):
        with g.derive("custom", transient=True) as d2:
            d2.output(
                make_item(
                    g,
                    kind="fact",
                    tenant_id="t",
                    user_id="u",
                    content="c",
                    store="s",
                    store_key="k",
                )
            )


def test_commit_guard_rejects_forgotten_sources_and_running_forgets(g: LineageGraph) -> None:
    from sqlalchemy import insert

    from forgetsafe.lineage.graph import (
        ACTIVE_FORGET,
        ForgetInProgress,
        ForgottenInputError,
        forget_requests_t,
    )
    from forgetsafe.lineage.model import utcnow

    a = raw(g)
    g.tombstone([a.id], "r")
    out = make_item(
        g, kind="fact", tenant_id="t", user_id="u", content="c", store="s", store_key="k"
    )
    with pytest.raises(ForgottenInputError):
        with g.derive("custom", inputs=[a]) as d:
            d.output(out)
    assert g.get_item(out.id) is None
    with g.engine.begin() as c:
        c.execute(
            insert(forget_requests_t).values(
                request_id="R1",
                tenant_id="t",
                user_id="u",
                scope_kind="user",
                requested_by="x",
                reason="other",
                status="running",
                seeds=[],
                meta={},
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )
    with pytest.raises(ForgetInProgress):
        raw(g)
    token = ACTIVE_FORGET.set("R1")  # the running request itself may write
    try:
        assert raw(g) is not None
    finally:
        ACTIVE_FORGET.reset(token)
