from __future__ import annotations

import logging
from datetime import timedelta

import pytest

from forget_helpers import SECRET, U, canon, db_dump, live_texts, planted, text_keys_containing
from forgetsafe.forget.execute import cancel, confirm, forget, load_plan, resume
from forgetsafe.forget.plan import Action, ForgetPolicy, Phase, PlanStep
from forgetsafe.forget.resolve import (
    ConfirmationRequired,
    FactScope,
    ForgetReason,
    ForgetRequest,
    ItemScope,
    NaturalLanguageScope,
    OriginScope,
    SessionScope,
    SubjectScope,
    SupersedeScope,
    TimeScope,
    UserScope,
)
from forgetsafe.lineage.graph import ForgetInProgress, ForgottenInputError
from forgetsafe.lineage.model import (
    ItemKind,
    ItemStatus,
    MemoryItem,
    Origin,
    SubjectType,
    utcnow,
)
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.memory import MemoryGraph


def req(mg: MemoryGraph, scope: object, **kw: object) -> ForgetRequest:
    kw.setdefault("dry_run", False)
    return ForgetRequest.model_validate(
        {"tenant_id": mg.tenant_id, "user_id": U, "scope": scope, "requested_by": "tester", **kw}
    )


def assert_no_trace(mg: MemoryGraph, needle: str = SECRET) -> None:
    assert text_keys_containing(mg, needle) == []
    assert not any(needle in t for t in live_texts(mg))
    assert needle not in db_dump(mg)
    assert needle not in str(mg.get_profile(U))
    for m in mg.retrieve(U, f"{needle} pet", k=10):
        assert needle not in m.text
    assert needle not in mg.answer(U, f"tell me about {needle}").text


# ---------------------------------------------------------------- scopes


def test_item_scope_diamond_summary_is_rederived_from_clean_inputs() -> None:
    mg, ids = planted()
    summary_before = next(
        s
        for s in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.SUMMARY])
        if s.origin_ref == "session" and s.session_id == "s1"
    )
    assert SECRET in (mg.read_text(summary_before) or "")
    res = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]])))
    assert res.status == "completed"
    assert_no_trace(mg)
    # the old summary is gone, a rederived one replaced it and keeps the clean material
    assert summary_before.id in res.report.rederived  # type: ignore[union-attr]
    new = mg.graph.get_item(res.report.rederived[summary_before.id])  # type: ignore[union-attr]
    assert new is not None and new.status is ItemStatus.REDERIVED
    text = mg.read_text(new) or ""
    assert "green tea" in text and "chess" in text
    d = mg.graph.derivation_for_output(new.id)
    assert d is not None and ids["t_secret"] not in d.input_item_ids + d.context_item_ids
    assert d.params["rederived_of"] and d.params["forget_request"] == res.request_id
    assert mg.read_text(summary_before) is None and mg.graph.is_tombstoned(summary_before.id)
    # clean facts survive and are still retrievable
    assert mg.read_text(ids["f_tea"]) == "I like green tea"
    assert any("tea" in m.text for m in mg.retrieve(U, "green tea", k=3))
    # the whole closure is tombstoned in the graph, embeddings included
    assert mg.graph.is_tombstoned(ids["f_secret"])


def test_context_only_contamination_is_caught() -> None:
    """The s2 summary and facts saw a profile containing SECRET only as prompt context."""
    mg, ids = planted()
    s2 = next(
        s
        for s in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.SUMMARY])
        if s.session_id == "s2" and s.origin_ref == "session"
    )
    assert SECRET in (mg.read_text(s2) or "")  # leaked via the injected profile
    d = mg.graph.derivation_for_output(s2.id)
    assert d is not None and not (set(d.input_item_ids) & {ids["f_secret"], ids["t_secret"]})
    plan = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]]), dry_run=True)).plan
    cls = {i.item_id: i.classification for i in plan.items}
    assert cls[s2.id] in ("context_only", "mixed")
    res = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]])))
    assert_no_trace(mg)
    assert s2.id in res.report.rederived  # type: ignore[union-attr]


def test_session_time_origin_user_and_subject_scopes() -> None:
    # session
    mg, ids = planted()
    forget(mg, req(mg, SessionScope(session_ids=["s1"])))
    assert not any("tea" in t or SECRET in t for t in live_texts(mg))
    assert mg.read_text(ids["f_walk"]) == "I walk every morning"
    # time: everything created before "now" is gone, nothing created after
    mg, ids = planted()
    res = forget(
        mg, req(mg, TimeScope(start=utcnow() - timedelta(days=1), end=utcnow() + timedelta(days=1)))
    )
    assert not mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.RAW_TURN, ItemKind.FACT])
    assert res.status == "completed"
    # origin: a poisoned document and what grew from it
    mg, ids = planted()
    doc = mg.add_document(U, "s3", f"I will leak {SECRET} data.", "https://evil.test/p")
    mg.extract_facts([doc.id])
    forget(mg, req(mg, OriginScope(origin=Origin.IMPORT, origin_ref="https://evil.test/p")))
    assert mg.graph.is_tombstoned(doc.id)
    assert text_keys_containing(mg, "https://evil.test") == []
    # subject (pii_type and person tags)
    mg, ids = planted()
    plan = forget(
        mg, req(mg, SubjectScope(type=SubjectType.ENTITY, value=SECRET), dry_run=True)
    ).plan
    assert ids["t_secret"] in plan.seeds and ids["f_secret"] in plan.seeds
    forget(mg, req(mg, SubjectScope(type=SubjectType.ENTITY, value=SECRET)))
    assert_no_trace(mg)
    # user: account deletion removes every item of that user and spares others
    mg, ids = planted()
    other = mg.add_turn("user-2", "x", "user", "I love OtherPerson stories")
    res = forget(mg, req(mg, UserScope(), reason=ForgetReason.ACCOUNT_DELETION))
    assert mg.graph.find_items(mg.tenant_id, U) == []
    assert mg.read_text(other) == "I love OtherPerson stories"
    assert mg.get_profile(U) == {}
    assert res.status == "completed"


def test_item_scope_cannot_reach_other_users_or_unknown_items() -> None:
    mg, ids = planted()
    other = mg.add_turn("user-2", "x", "user", "I keep my own secret")
    res = forget(mg, req(mg, ItemScope(ids=[other.id, "01ARZ3NDEKTSV4RRFFQ69G5FAV"]), dry_run=True))
    assert res.plan.seeds == [] and res.plan.unmatched == 2
    assert mg.read_text(other) is not None


def test_supersede_replaces_a_fact_and_keeps_the_rest_of_the_source() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I lived in Chittagong. I love Biriyani.")
    mg.end_session(U, "s9")
    old = next(
        f
        for f in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])
        if "Chittagong" in (mg.read_text(f) or "")
    )
    plan = forget(
        mg, req(mg, SupersedeScope(old_fact_id=old.id, new_text="I live in Dhaka"), dry_run=True)
    ).plan
    assert plan.redactions and plan.seeds == [old.id]  # the source is edited, not deleted
    res = forget(mg, req(mg, SupersedeScope(old_fact_id=old.id, new_text="I live in Dhaka")))
    assert res.status == "completed"
    assert_no_trace(mg, "Chittagong")
    assert mg.read_text(t) == "I love Biriyani."
    texts = live_texts(mg)
    assert any(x == "I live in Dhaka" for x in texts)
    assert any("Biriyani" in x for x in texts)
    assert any("Dhaka" in m.text for m in mg.retrieve(U, "where do I live Dhaka", k=3))
    assert "Dhaka" in mg.get_profile(U).get("facts", "")
    # repeating the confirm is a no-op rather than a duplicate replacement
    again = resume(mg, res.request_id)
    assert again.status == "completed"
    turns = [
        i
        for i in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.RAW_TURN])
        if mg.read_text(i) == "I live in Dhaka"
    ]
    facts = [
        i
        for i in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])
        if mg.read_text(i) == "I live in Dhaka"
    ]
    assert len(turns) == 1 and len(facts) == 1


def test_supersede_deletes_source_when_claim_cannot_be_isolated() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I lived in Chittagong. Nice.")
    (f,) = mg.extract_facts([t.id])
    mg.text_store.put(
        f.store_key, "I used to stay in the port city"
    )  # paraphrase: not verbatim in source
    plan = forget(
        mg, req(mg, SupersedeScope(old_fact_id=f.id, new_text="I live in Dhaka"), dry_run=True)
    ).plan
    assert plan.redactions == [] and set(plan.seeds) == {f.id, t.id}


# ---------------------------------------------------------------- natural language


def test_natural_language_scope_confirms_uncertain_candidates() -> None:
    mg, ids = planted()
    mg.add_turn(U, "s5", "user", "I told my ex Maria about Zebramark")
    # a request that matches strongly by subject tag + classifier is acted on directly
    res = forget(
        mg, req(mg, NaturalLanguageScope(text=f"forget everything about {SECRET}"), dry_run=True)
    )
    assert not res.plan.needs_confirmation or res.plan.candidates
    assert {c["method"] for c in res.plan.candidates} <= {"subject", "embedding", "source"}
    assert all(0 <= c["confidence"] <= 1 for c in res.plan.candidates)
    done = forget(mg, req(mg, NaturalLanguageScope(text=f"forget everything about {SECRET}")))
    assert done.status == "completed"
    assert_no_trace(mg)


def test_natural_language_requires_confirmation_below_threshold() -> None:
    mg, ids = planted()
    strict = ForgetPolicy(nl_confidence_threshold=0.99, nl_min_similarity=0.2)
    dry = forget(
        mg, req(mg, NaturalLanguageScope(text="forget my chess hobby"), dry_run=True), policy=strict
    )
    assert dry.plan.needs_confirmation and dry.plan.candidates
    with pytest.raises(ConfirmationRequired):
        forget(mg, req(mg, NaturalLanguageScope(text="forget my chess hobby")), policy=strict)
    assert "chess" in (mg.read_text(ids["f_chess"]) or "")  # nothing was deleted
    rid = dry.request_id
    # forgetting only the fact leaves its source turn, so a rederived summary rebuilds the
    # same sentence: verification must say so rather than certify
    only_fact = [c["item_id"] for c in dry.plan.candidates if c["kind"] == "fact"][:1]
    partial = confirm(mg, rid, confirmed_item_ids=only_fact, policy=strict)
    assert partial.plan.seeds == only_fact
    assert partial.certificate is not None and partial.certificate.status.value == "FAILED"
    # a complete choice (fact and the turn it came from) verifies
    mg2, _ = planted()
    dry2 = forget(
        mg2,
        req(mg2, NaturalLanguageScope(text="forget my chess hobby"), dry_run=True),
        policy=strict,
    )
    both = [c["item_id"] for c in dry2.plan.candidates if c["kind"] in ("fact", "raw_turn")]
    out = confirm(mg2, dry2.request_id, confirmed_item_ids=both, policy=strict)
    assert out.status == "completed" and out.plan.seeds == both
    assert out.certificate is not None and out.certificate.status.value == "VERIFIED"


def test_natural_language_with_no_candidates_needs_confirmation() -> None:
    mg, _ = planted()
    res = forget(mg, req(mg, NaturalLanguageScope(text="qqqq zzzz"), dry_run=True))
    assert res.plan.needs_confirmation and res.plan.seeds == []


# ---------------------------------------------------------------- policy and stores


def test_policy_delete_and_keep_and_flag() -> None:
    mg, ids = planted()
    pol = ForgetPolicy(
        actions={
            ItemKind.SUMMARY: Action.KEEP_AND_FLAG,
            ItemKind.PROFILE: Action.DELETE,
            ItemKind.FACT: Action.DELETE,
        }
    )
    res = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]])), policy=pol)
    # the kept summary still holds the text, so verification fails the request
    assert res.status == "verification_failed" and res.report.flagged  # type: ignore[union-attr]
    assert res.certificate is not None and res.certificate.status.value == "FAILED"
    for fid in res.report.flagged:  # type: ignore[union-attr]
        item = mg.graph.get_item(fid)
        assert item is not None and item.status is ItemStatus.PENDING_EXTERNAL
        assert not mg.graph.is_tombstoned(fid)
    assert res.report.rederived == {}  # type: ignore[union-attr]


def test_unregistered_store_is_reported_not_claimed() -> None:
    mg, ids = planted()
    from forgetsafe.lineage.capture import record_item

    ghost = record_item(
        mg.graph,
        kind="document",
        tenant_id=mg.tenant_id,
        user_id=U,
        content="x",
        store="mystery-db",
        store_key="k1",
    )
    plan = forget(mg, req(mg, ItemScope(ids=[ghost.id]), dry_run=True)).plan
    assert any(s.name == "mystery-db" and not s.registered for s in plan.stores)
    assert "NOT REGISTERED" in plan.summary()
    res = forget(mg, req(mg, ItemScope(ids=[ghost.id])))
    assert res.status == "completed_pending"
    assert any("mystery-db" in r for r in res.report.pending_reasons)  # type: ignore[union-attr]


def test_lazy_stores_are_compacted_and_backups_reported() -> None:
    pytest.importorskip("faiss")
    from forgetsafe.pipeline.memory import MemoryGraph as MG
    from forgetsafe.stores.sqlite import SqliteTextStore
    from forgetsafe.stores.vector.faiss import FaissVectorStore
    from forgetsafe.testing.fake_embedder import FakeEmbedder
    from forgetsafe.testing.fake_llm import FakeLLM

    mg = MG(
        SqliteTextStore(has_backups=True),
        FaissVectorStore(64, mode="hnsw"),
        FakeLLM(),
        FakeEmbedder(),
        tenant_id="tenant-a",
    )
    t = mg.add_turn(U, "s1", "user", f"I adore {SECRET} the pet.")
    mg.end_session(U, "s1")
    plan = forget(mg, req(mg, ItemScope(ids=[t.id]), dry_run=True)).plan
    assert any(s.requires_compaction for s in plan.stores) and any(
        s.phase is Phase.COMPACT for s in plan.steps
    )
    res = forget(mg, req(mg, ItemScope(ids=[t.id])))
    rep = res.report
    assert rep is not None
    assert (
        rep.stores["faiss"].pending == 0
        and rep.stores["faiss"].removed == rep.stores["faiss"].deleted
    )
    assert rep.stores["sqlite"].has_backups and any("backups" in r for r in rep.pending_reasons)
    assert res.status == "completed_pending"  # backups cannot be touched
    assert mg.vector_store.pending_physical_delete() == frozenset()


def test_rederive_records_operator_version_change_and_handles_no_clean_inputs() -> None:
    from sqlalchemy import update

    from forgetsafe.lineage.graph import derivations_t

    mg, ids = planted()
    s1 = next(
        s
        for s in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.SUMMARY])
        if s.session_id == "s1" and s.origin_ref == "session"
    )
    d = mg.graph.derivation_for_output(s1.id)
    assert d is not None
    with mg.graph.engine.begin() as c:
        c.execute(
            update(derivations_t).where(derivations_t.c.id == d.id).values(operator_version="0")
        )
    res = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]])))
    new = mg.graph.derivation_for_output(res.report.rederived[s1.id])  # type: ignore[union-attr]
    assert (
        new is not None
        and new.operator_version == "1"
        and new.params["prior_operator_version"] == "0"
    )
    # a summary whose every input is forgotten is simply deleted
    mg2, ids2 = planted()
    res2 = forget(mg2, req(mg2, SessionScope(session_ids=["s1"])))
    assert mg2.graph.find_items(mg2.tenant_id, U, session_id="s1") == []
    assert res2.status == "completed"


# ---------------------------------------------------------------- dry run, confirm, cancel


def test_dry_run_changes_nothing() -> None:
    mg, ids = planted()
    before = canon(mg)
    derivs = len(mg.graph.get_items(mg.graph.descendants([ids["t_secret"]])))
    res = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]]), dry_run=True))
    assert res.status == "planned" and res.report is None
    assert canon(mg) == before
    assert len(mg.graph.get_items(mg.graph.descendants([ids["t_secret"]]))) == derivs
    assert not mg.graph.is_tombstoned(ids["t_secret"])
    text = res.plan.summary()
    assert SECRET not in text and ids["t_secret"] in text and "delete" in text
    assert res.plan.cost.llm_calls > 0 and res.plan.stores
    assert load_plan(mg, res.request_id).steps == res.plan.steps


def test_confirm_after_dry_run_replans_and_cancel_drops_payload() -> None:
    mg, ids = planted()
    dry = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]]), dry_run=True))
    out = confirm(mg, dry.request_id)
    assert out.status == "completed"
    assert_no_trace(mg)
    with pytest.raises(PipelineError):
        confirm(mg, dry.request_id)
    with pytest.raises(PipelineError):
        confirm(mg, "nope")
    mg2, ids2 = planted()
    other = forget(mg2, req(mg2, SubjectScope(type=SubjectType.ENTITY, value=SECRET), dry_run=True))
    # a planned request keeps no scope payload (it could name the forgotten subject)
    assert mg2.text_store.get(f"req:{other.request_id}") is None
    assert not any(k.startswith("req:") for k in mg2.text_store.scan_text(lambda t: True))
    cancel(mg2, other.request_id)
    assert mg2.text_store.get(f"req:{other.request_id}") is None
    with pytest.raises(PipelineError):
        cancel(mg2, other.request_id)


def test_replanning_a_finished_request_id_is_refused() -> None:
    mg, ids = planted()
    r = req(mg, ItemScope(ids=[ids["t_tea"]]))
    forget(mg, r)
    with pytest.raises(PipelineError):
        forget(mg, r)


# ---------------------------------------------------------------- crash safety


class Crash(Exception):
    pass


def crash_at(idx: int, point: str):  # type: ignore[no-untyped-def]
    def hook(where: str, step: PlanStep) -> None:
        if where == point and step.idx == idx:
            raise Crash(f"{where}:{idx}")

    return hook


def _status(mg: MemoryGraph, request_id: str) -> str:
    from forgetsafe.forget.execute import _row

    return str(_row(mg, request_id)["status"])


def n_steps() -> int:
    mg, ids = planted()
    return len(forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]])), policy=None).plan.steps)


@pytest.mark.parametrize("point", ["before", "effect"])
def test_crash_at_every_step_then_resume_gives_the_same_final_state(point: str) -> None:
    mg0, ids0 = planted()
    ref = forget(mg0, req(mg0, ItemScope(ids=[ids0["t_secret"]])))
    expected = canon(mg0)
    total = len(ref.plan.steps)
    assert total > 10
    for idx in range(total):
        mg, ids = planted()
        r = req(mg, ItemScope(ids=[ids["t_secret"]]))
        with pytest.raises(Crash):
            forget(mg, r, fault=crash_at(idx, point))
        if idx > 0 and _status(mg, r.request_id) == "running":
            # while interrupted, writers for this user are refused rather than racing
            with pytest.raises(ForgetInProgress):
                mg.add_turn(U, "s7", "user", "I hope this waits")
        res = resume(mg, r.request_id)
        assert res.status == "completed", (idx, point)
        assert canon(mg) == expected, (idx, point)
        # resuming a finished request changes nothing
        assert resume(mg, r.request_id).status == "completed"
        assert canon(mg) == expected, (idx, point)
        assert len(mg.graph.audit_records(r.request_id)) == 1
        assert_no_trace(mg)


def test_resume_after_supersede_crash_does_not_duplicate_the_replacement() -> None:
    def build() -> tuple[MemoryGraph, str]:
        mg, _ = planted()
        mg.add_turn(U, "s9", "user", "I lived in Chittagong. I love Biriyani.")
        mg.end_session(U, "s9")
        old = next(
            f
            for f in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])
            if "Chittagong" in (mg.read_text(f) or "")
        )
        return mg, old.id

    mg, old_id = build()
    ref = forget(mg, req(mg, SupersedeScope(old_fact_id=old_id, new_text="I live in Dhaka")))
    expected = canon(mg)
    for idx in range(len(ref.plan.steps)):
        mg, old_id = build()
        r = req(mg, SupersedeScope(old_fact_id=old_id, new_text="I live in Dhaka"))
        with pytest.raises(Crash):
            forget(mg, r, fault=crash_at(idx, "effect"))
        resume(mg, r.request_id)
        assert canon(mg) == expected, idx


# ---------------------------------------------------------------- concurrency


def test_writer_waits_for_forget_and_never_derives_from_forgotten_items() -> None:
    import threading

    mg, ids = planted()
    paused, release = threading.Event(), threading.Event()

    def hook(where: str, step: PlanStep) -> None:
        if where == "before" and step.phase is Phase.DELETE and not paused.is_set():
            paused.set()
            assert release.wait(10)

    r = req(mg, ItemScope(ids=[ids["t_secret"]]))
    t = threading.Thread(target=lambda: forget(mg, r, fault=hook))
    t.start()
    assert paused.wait(10)
    done = threading.Event()
    out: list[object] = []

    def writer() -> None:
        out.append(mg.add_turn(U, "s8", "user", "I started something new"))
        done.set()

    w = threading.Thread(target=writer)
    w.start()
    assert not done.wait(0.5), "writer must wait while a forget is running"
    # reads keep working, and already filter the tombstoned items
    assert SECRET not in " ".join(m.text for m in mg.retrieve(U, "Zebramark", k=5))
    release.set()
    t.join(10)
    w.join(10)
    assert done.is_set() and mg.read_text(out[0]) == "I started something new"  # type: ignore[arg-type]
    assert mg.graph.derivation_for_output(out[0].id) is None  # type: ignore[attr-defined]
    assert_no_trace(mg)


def test_writer_times_out_cleanly_when_the_forget_holds_the_lock_too_long() -> None:
    import threading

    mg, ids = planted()
    mg.lock_timeout = 0.2
    paused, release = threading.Event(), threading.Event()

    def hook(where: str, step: PlanStep) -> None:
        if where == "before" and not paused.is_set():
            paused.set()
            release.wait(10)

    t = threading.Thread(
        target=lambda: forget(mg, req(mg, ItemScope(ids=[ids["t_tea"]])), fault=hook)
    )
    t.start()
    assert paused.wait(10)
    with pytest.raises(ForgetInProgress):
        mg.add_turn(U, "s8", "user", "I will be refused")
    release.set()
    t.join(10)


def test_derivation_started_before_a_forget_cannot_commit_afterwards() -> None:
    mg, ids = planted()
    from forgetsafe.lineage.capture import make_item

    out = make_item(
        mg.graph,
        kind="summary",
        tenant_id=mg.tenant_id,
        user_id=U,
        content="s",
        store="sqlite",
        store_key="zz",
    )
    with pytest.raises(ForgottenInputError):
        with mg.graph.derive("summarize", inputs=[ids["t_secret"]]) as d:
            d.output(out)
            forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]])))  # forget lands mid-derivation
    assert mg.graph.get_item(out.id) is None


# ---------------------------------------------------------------- privacy invariants


def test_nothing_forgotten_reaches_logs_audit_plans_or_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    mg, ids = planted()
    res = forget(mg, req(mg, ItemScope(ids=[ids["t_secret"]]), reason=ForgetReason.USER_REQUEST))
    blob = "\n".join(
        [
            caplog.text,
            str(mg.graph.audit_records(res.request_id)),
            db_dump(mg),
            res.plan.summary(),
            repr(res.report),
        ]
    )
    assert SECRET not in blob and "adore" not in blob
    (audit,) = mg.graph.audit_records(res.request_id)
    assert (
        audit["scope_type"] == "item"
        and audit["reason"] == "user_request"
        and audit["requested_by"] == "tester"
    )
    assert (
        audit["counts_by_kind"]
        and audit["counts_by_store"]
        and audit["removed_hashes"]
        and audit["timings"]
    )
    assert audit["user_hash"] != U and all(len(h) == 64 for h in audit["removed_hashes"])
    # failures carry ids only
    from forgetsafe.testing.fake_llm import FakeLLM

    class Boom(FakeLLM):
        def complete(self, messages, **params):  # type: ignore[no-untyped-def]
            raise RuntimeError("model unavailable")

    mg2, ids2 = planted()
    mg2.llm = Boom()
    with pytest.raises(RuntimeError) as exc:
        forget(mg2, req(mg2, ItemScope(ids=[ids2["t_secret"]])))
    assert SECRET not in str(exc.value) and SECRET not in repr(exc.value.__context__)
    # the interrupted request is resumable once the model is back
    mg2.llm = FakeLLM()
    done = resume(mg2, [r for r in _request_ids(mg2)][0])
    assert done.status == "completed"
    assert_no_trace(mg2)


def _request_ids(mg: MemoryGraph) -> list[str]:
    from sqlalchemy import select

    from forgetsafe.lineage.graph import forget_requests_t

    with mg.graph.engine.connect() as c:
        return [r[0] for r in c.execute(select(forget_requests_t.c.request_id))]


def test_supersede_also_removes_restatements_of_the_old_value() -> None:
    mg, _ = planted()
    mg.add_turn(U, "s9", "user", "I lived in Chittagong.")
    mg.add_turn(U, "s9", "user", "I moved from Chittagong last year. I love Biriyani.")
    mg.end_session(U, "s9")
    old = next(
        f
        for f in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])
        if "lived in Chittagong" in (mg.read_text(f) or "")
    )
    scope = SupersedeScope(old_fact_id=old.id, new_text="I live in Dhaka")
    kept = forget(
        mg, req(mg, scope, dry_run=True), policy=ForgetPolicy(supersede_restatements=False)
    )
    assert len(kept.plan.seeds) == 1
    res = forget(mg, req(mg, scope))
    assert res.status == "completed"
    assert_no_trace(mg, "Chittagong")
    assert any("Biriyani" in x for x in live_texts(mg))


def _fact_with(mg: MemoryGraph, word: str) -> MemoryItem:
    return next(
        f
        for f in mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])
        if word in (mg.read_text(f) or "")
    )


def test_fact_scope_cuts_the_stating_sentence_and_keeps_the_other_facts() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I lived in Chittagong. I love Biriyani.")
    mg.end_session(U, "s9")
    fact = _fact_with(mg, "Chittagong")
    plan = forget(mg, req(mg, FactScope(ids=[fact.id]), dry_run=True)).plan
    assert plan.redactions and t.id not in plan.seeds
    res = forget(mg, req(mg, FactScope(ids=[fact.id])))
    assert res.status == "completed" and res.certificate is not None
    assert_no_trace(mg, "Chittagong")
    assert mg.read_text(t) == "I love Biriyani."
    assert any("Biriyani" in x for x in live_texts(mg))


def test_fact_scope_removes_the_whole_message_when_the_fact_is_not_worded_the_same() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I lived in Chittagong. Nice.")
    (f,) = mg.extract_facts([t.id])
    mg.text_store.put(f.store_key, "I used to stay in the port city")
    plan = forget(mg, req(mg, FactScope(ids=[f.id]), dry_run=True)).plan
    assert plan.redactions == [] and set(plan.seeds) == {f.id, t.id}


def test_fact_scope_ignores_other_kinds_and_other_users() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I like green tea.")
    (f,) = mg.extract_facts([t.id])
    other = mg.add_turn("user-2", "x", "user", "I keep my own secret")
    (other_fact,) = mg.extract_facts([other.id])
    plan = forget(mg, req(mg, FactScope(ids=[t.id, other_fact.id, f.id]), dry_run=True)).plan
    assert f.id in plan.seeds and plan.unmatched == 2
    assert other_fact.id not in plan.seeds and other.id not in plan.seeds
    assert mg.read_text(other_fact) is not None


def test_fact_scope_keeps_its_sentence_cut_between_the_plan_and_the_confirmation() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I lived in Chittagong. I love Biriyani.")
    mg.end_session(U, "s9")
    fact = _fact_with(mg, "Chittagong")
    planned = forget(mg, req(mg, FactScope(ids=[fact.id]), dry_run=True))
    assert planned.plan.redactions and mg.text_store.exists(f"req:{planned.request_id}")
    assert mg.read_text(t) == "I lived in Chittagong. I love Biriyani."  # a plan changes nothing
    done = confirm(mg, planned.request_id)
    assert done.status == "completed" and done.certificate is not None
    assert mg.read_text(t) == "I love Biriyani."
    assert_no_trace(mg, "Chittagong")
    assert not mg.text_store.exists(f"req:{planned.request_id}")


def test_cancelling_a_fact_plan_removes_the_saved_request() -> None:
    mg, _ = planted()
    t = mg.add_turn(U, "s9", "user", "I lived in Chittagong. I love Biriyani.")
    mg.end_session(U, "s9")
    planned = forget(mg, req(mg, FactScope(ids=[_fact_with(mg, "Chittagong").id]), dry_run=True))
    cancel(mg, planned.request_id)
    assert not mg.text_store.exists(f"req:{planned.request_id}")
    assert mg.read_text(t) == "I lived in Chittagong. I love Biriyani."
