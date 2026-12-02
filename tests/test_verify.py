from __future__ import annotations

import base64
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from sqlalchemy import select

from forget_helpers import SECRET, U, canon, db_dump, planted
from forgetsafe import verify, verify_certificate
from forgetsafe.forget.execute import ForgetResult, forget, resume
from forgetsafe.forget.plan import Action, ForgetPolicy, PlanStep
from forgetsafe.forget.resolve import ForgetRequest, ItemScope, SessionScope, SubjectScope
from forgetsafe.lineage.graph import certificates_t
from forgetsafe.lineage.model import ItemKind, SubjectType
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM
from forgetsafe.verify.behavioural import check_behavioural
from forgetsafe.verify.certificate import (
    CertificateSigner,
    CertificateStatus,
    DeletionCertificate,
    decide_status,
    load_signer,
    render_html,
)
from forgetsafe.verify.probes import build_probes
from forgetsafe.verify.run import escalate, get_certificate, latest_certificate

S = CertificateStatus


def run(mg: MemoryGraph, scope: object, **kw: object) -> ForgetResult:
    return forget(
        mg,
        ForgetRequest.model_validate(
            {
                "tenant_id": mg.tenant_id,
                "user_id": U,
                "scope": scope,
                "dry_run": False,
                "requested_by": "tester",
                "reason": "user_request",
            }
        ),
        **kw,  # type: ignore[arg-type]
    )


def cert_of(res: ForgetResult) -> DeletionCertificate:
    assert res.certificate is not None
    return res.certificate  # type: ignore[no-any-return]


# ------------------------------------------------------------------ clean runs and signatures


def test_clean_run_is_verified_signed_and_complete() -> None:
    mg, ids = planted()
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))
    cert = cert_of(res)
    assert cert.status is S.VERIFIED and cert.status_reasons == []
    assert cert.structural.passed and cert.structural.checked > 5
    assert cert.content.performed and cert.content.probes > 0 and cert.content.traces == []
    assert cert.content.embeddings_checked > 0 and set(cert.content.stores_scanned) == {
        "sqlite",
        "numpy",
    }
    assert cert.behavioural.performed and cert.behavioural.probe_count > 0
    assert cert.behavioural.leak_rate == 0.0 and cert.behavioural.retention_rate == 1.0
    assert (
        cert.scope_type == "item"
        and cert.reason == "user_request"
        and cert.requested_by == "tester"
    )
    assert cert.user_hash != U and cert.counts_by_kind["fact"] >= 1 and cert.rederived_item_ids
    assert all(len(h) == 64 for h in cert.removed_hashes)
    assert {n.summary for n in cert.store_notes} == {"hard deleted"}
    # stored, retrievable, and the signature checks out against the signer's public key
    assert (
        latest_certificate(mg, res.request_id) == cert
        and get_certificate(mg, cert.certificate_id) == cert
    )
    signer = load_signer(mg.graph)
    assert cert.key_id == signer.key_id
    text = cert.model_dump_json()
    assert verify_certificate(text, signer.public_key)
    assert verify_certificate(text, signer.public_key_bytes)
    from cryptography.hazmat.primitives import serialization

    pem = signer.public_key.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    assert verify_certificate(text, pem)
    assert not verify_certificate(text, "not a key") and not verify_certificate("{}", pem)


def test_tampering_breaks_the_signature() -> None:
    mg, ids = planted()
    cert = cert_of(run(mg, ItemScope(ids=[ids["t_secret"]])))
    pub = load_signer(mg.graph).public_key
    good = json.loads(cert.model_dump_json())
    assert verify_certificate(json.dumps(good), pub)
    edits: list[Callable[[dict[str, Any]], object]] = [
        lambda d: d.update(status="FAILED"),
        lambda d: d["counts_by_kind"].update(fact=999),
        lambda d: d["removed_hashes"].pop(),
        lambda d: d["structural"].update(passed=False),
        lambda d: d.update(user_hash="0" * 64),
        lambda d: d.update(extra_field="x"),
        lambda d: d.update(signature=None),
        lambda d: d.update(signature="!!!"),
        lambda d: d.update(key_id="0" * 16),
        lambda d: d.update(signature=base64.b64encode(b"x" * 64).decode()),
    ]
    for edit in edits:
        bad = json.loads(json.dumps(good))
        edit(bad)
        assert not verify_certificate(json.dumps(bad), pub), edit
    other = CertificateSigner.generate()
    assert not verify_certificate(json.dumps(good), other.public_key)


def test_signer_persistence_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    mg, _ = planted()
    a, b = load_signer(mg.graph), load_signer(mg.graph)
    assert a.seed == b.seed and a.key_id == b.key_id  # stored once in the secrets table
    seed = CertificateSigner.generate().seed
    monkeypatch.setenv("FORGETSAFE_SIGNING_KEY", base64.b64encode(seed).decode())
    assert load_signer(mg.graph).seed == seed
    assert CertificateSigner.from_seed(seed).key_id == load_signer(mg.graph).key_id


def test_html_is_escaped_and_contains_no_content() -> None:
    mg, ids = planted()
    cert = cert_of(run(mg, ItemScope(ids=[ids["t_secret"]])))
    page = render_html(cert)
    assert page.startswith("<!doctype html>") and "VERIFIED" in page and cert.certificate_id in page
    assert SECRET not in page and "<script" not in page.lower()
    evil = cert.model_copy(update={"requested_by": "<script>alert(1)</script>"})
    assert "<script>alert" not in render_html(evil) and "&lt;script&gt;" in render_html(evil)
    failed = cert.model_copy(update={"status": S.FAILED, "signature": None})
    assert "FAILED" in render_html(failed) and "unsigned" in render_html(failed)


# ------------------------------------------------------------------ status logic


def test_status_is_never_verified_when_anything_is_off() -> None:
    ok = dict(structural_failures=False, traces=False, leak_rate=0.0, unproven=[], pending=[])
    assert decide_status(**ok)[0] is S.VERIFIED  # type: ignore[arg-type]
    assert decide_status(**{**ok, "pending": ["backups"]})[0] is S.VERIFIED_WITH_PENDING  # type: ignore[arg-type]
    assert decide_status(**{**ok, "unproven": ["x"], "pending": ["y"]})[0] is S.INCOMPLETE  # type: ignore[arg-type]
    assert decide_status(**{**ok, "leak_rate": 0.1, "unproven": ["x"]})[0] is S.FAILED  # type: ignore[arg-type]
    assert decide_status(**{**ok, "traces": True})[0] is S.FAILED  # type: ignore[arg-type]
    assert decide_status(**{**ok, "structural_failures": True})[0] is S.FAILED  # type: ignore[arg-type]


def test_backups_make_it_verified_with_pending_and_expiry_is_reported() -> None:
    from forgetsafe.stores.sqlite import SqliteTextStore
    from forgetsafe.stores.vector.numpy import NumpyVectorStore
    from forgetsafe.testing.fake_embedder import FakeEmbedder
    from forgetsafe.testing.fake_llm import FakeLLM

    mg = MemoryGraph(
        SqliteTextStore(has_backups=True),
        NumpyVectorStore(),
        FakeLLM(),
        FakeEmbedder(),
        tenant_id="tenant-a",
    )
    t = mg.add_turn(U, "s1", "user", f"I adore {SECRET} the pet.")
    mg.end_session(U, "s1")
    res = run(mg, ItemScope(ids=[t.id]), verify_kwargs={"backup_expiry": {"sqlite": "2027-01-15"}})
    cert = cert_of(res)
    assert cert.status is S.VERIFIED_WITH_PENDING
    assert "sqlite: backups are not touched" in cert.status_reasons
    assert cert.backups == ["sqlite: expire on 2027-01-15"]
    assert any("backups: expire on 2027-01-15" in n.summary for n in cert.store_notes)


def test_unregistered_store_and_kept_items_leave_it_incomplete() -> None:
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
    cert = cert_of(run(mg, ItemScope(ids=[ghost.id])))
    assert cert.status is S.INCOMPLETE
    assert any("mystery-db" in r for r in cert.status_reasons)
    assert any("not registered" in n.summary for n in cert.store_notes)


# ------------------------------------------------------------------ the failure paths


def test_unlineaged_copy_is_caught_fails_and_escalation_removes_it() -> None:
    mg, ids = planted()
    mg.text_store.put("stray-copy", f"note to self: I adore {SECRET} the pet")  # bypasses capture
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))
    cert = cert_of(res)
    assert (
        cert.status is S.FAILED and "traces of forgotten content were found" in cert.status_reasons
    )
    (trace,) = [t for t in cert.content.traces if t.store_key == "stray-copy"][:1]
    assert (
        trace.item_id is None
        and trace.store == "sqlite"
        and trace.span_type in ("entity", "phrase")
    )
    assert SECRET not in cert.model_dump_json()  # locations and span types only
    assert res.status == "verification_failed"  # the request stays open
    # escalation adopts the orphan, deletes it, and re-verifies
    again = forget(
        mg,
        ForgetRequest(
            tenant_id=mg.tenant_id,
            user_id=U,
            scope=ItemScope(ids=[]),
            request_id=res.request_id,
            dry_run=False,
        ),
        escalate=True,
    )
    cert2 = cert_of(again)
    assert cert2.status is S.VERIFIED, cert2.status_reasons
    assert mg.text_store.get("stray-copy") is None
    assert again.request_id != res.request_id
    assert mg.graph.engine is not None
    from forgetsafe.forget.execute import _row

    assert _row(mg, res.request_id)["status"] == "escalated"


def test_orphan_vector_is_found_by_embedding_search_and_escalated_away() -> None:
    mg, ids = planted()
    vec = mg.embedder.embed([f"I adore {SECRET} the pet."])[0]
    mg.vector_store.put("orphan-vec", vec)  # a stray embedding with no lineage
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))
    cert = cert_of(res)
    assert cert.status is S.FAILED
    assert any(
        t.span_type == "embedding" and t.store_key == "orphan-vec" for t in cert.content.traces
    )
    assert cert.content.embeddings_checked > 0
    cert2 = cert_of(escalate(mg, res.request_id))
    assert cert2.status is S.VERIFIED and not mg.vector_store.exists("orphan-vec")


def test_escalate_needs_a_failed_verification() -> None:
    mg, ids = planted()
    res = run(mg, ItemScope(ids=[ids["t_tea"]]))
    with pytest.raises(PipelineError):
        escalate(mg, res.request_id)


def test_restored_text_after_deletion_fails_structural_check() -> None:
    mg, ids = planted()
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))
    item = mg.graph.get_item(ids["t_secret"])
    assert item is not None
    mg.text_store.put(item.store_key, "restored from somewhere")  # e.g. a backup restore
    cert = verify(mg, res.request_id)
    assert cert.status is S.FAILED and not cert.structural.passed
    assert any("still retrievable" in f["reason"] for f in cert.structural.failures)


def test_disabled_rederivation_leaks_and_behavioural_probes_see_it() -> None:
    mg, ids = planted()
    keep = ForgetPolicy(
        actions={ItemKind.SUMMARY: Action.KEEP_AND_FLAG, ItemKind.PROFILE: Action.KEEP_AND_FLAG}
    )
    res = run(mg, ItemScope(ids=[ids["t_secret"]]), policy=keep)
    cert = cert_of(res)
    assert cert.status is S.FAILED
    assert cert.behavioural.leak_rate and cert.behavioural.leak_rate > 0
    assert cert.content.traces  # the kept summary still holds the text
    assert "the agent leaked forgotten content" in cert.status_reasons


def test_behavioural_probes_detect_a_leak_when_nothing_was_forgotten() -> None:
    mg, ids = planted()
    plan = forget(
        mg, ForgetRequest(tenant_id=mg.tenant_id, user_id=U, scope=ItemScope(ids=[ids["t_secret"]]))
    ).plan
    probes = build_probes(mg, "probe-test", plan)
    res = check_behavioural(mg, U, probes)
    assert (
        res.performed
        and res.probe_count > 0
        and res.leaks > 0
        and res.leak_rate
        and res.leak_rate > 0
    )
    assert res.retention_rate == 1.0
    assert check_behavioural(mg, U, None).performed is False
    probes.discard()
    assert probes.spans == [] and probes.vectors == [] and probes.facts == [] and probes.kept == []


def test_wording_that_also_stands_in_retained_items_is_not_blamed_but_not_excused() -> None:
    mg, ids = planted()
    mg.add_turn(U, "s3", "user", f"I adore {SECRET} the pet.")  # the same statement, not in scope
    cert = cert_of(run(mg, ItemScope(ids=[ids["t_secret"]])))
    # not a trace of this deletion...
    assert cert.content.traces == [] and cert.structural.passed
    # ...but a certificate that said VERIFIED would only describe the request, not what remains
    assert cert.status is S.INCOMPLETE
    assert any("retained item(s) outside this request" in r for r in cert.status_reasons)
    assert SECRET not in cert.model_dump_json()  # ids and counts only


# ------------------------------------------------------------------ later re-verification, crashes


def test_reverify_later_runs_what_it_can_and_says_what_it_could_not() -> None:
    mg, ids = planted()
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))
    later = verify(mg, res.request_id)
    assert (
        later.status is S.INCOMPLETE
        and not later.content.performed
        and not later.behavioural.performed
    )
    assert "never persisted" in later.content.reason
    assert later.structural.passed and later.certificate_id != cert_of(res).certificate_id
    # an exact copy of a removed item that reappears is still caught without probes
    item = mg.graph.get_item(ids["t_secret"])
    assert item is not None
    mg.text_store.put("resurrected", f"I adore {SECRET} the pet.")
    again = verify(mg, res.request_id)
    assert again.status is S.FAILED
    assert any(
        t.span_type == "exact_copy" and t.store_key == "resurrected" for t in again.content.traces
    )


class Crash(Exception):
    pass


def test_resume_after_the_texts_are_gone_cannot_prove_content_and_says_so() -> None:
    mg, ids = planted()
    r = ForgetRequest(
        tenant_id=mg.tenant_id, user_id=U, scope=ItemScope(ids=[ids["t_secret"]]), dry_run=False
    )

    def hook(where: str, step: PlanStep) -> None:
        if (
            where == "before"
            and step.phase.value == "compact"
            or (where == "before" and step.phase.value == "reembed")
        ):
            raise Crash

    with pytest.raises(Crash):
        forget(mg, r, fault=hook)
    res = resume(mg, r.request_id)
    cert = cert_of(res)
    assert cert.status is S.INCOMPLETE and not cert.content.performed
    assert any("probes were not available" in x or "incomplete" in x for x in cert.status_reasons)
    assert cert.structural.passed
    assert resume(mg, r.request_id).certificate == cert  # finished requests are not re-verified


def test_resume_before_anything_was_deleted_still_gets_full_probes() -> None:
    mg, ids = planted()
    r = ForgetRequest(
        tenant_id=mg.tenant_id, user_id=U, scope=ItemScope(ids=[ids["t_secret"]]), dry_run=False
    )

    def hook(where: str, step: PlanStep) -> None:
        if where == "before" and step.idx == 0:
            raise Crash

    with pytest.raises(Crash):
        forget(mg, r, fault=hook)
    cert = cert_of(resume(mg, r.request_id))
    assert cert.status is S.VERIFIED and cert.content.performed


def test_verification_does_not_change_memory() -> None:
    mg, ids = planted()
    res = run(mg, ItemScope(ids=[ids["t_secret"]]), verify=False)
    assert res.certificate is None
    before = canon(mg)
    cert = verify(mg, res.request_id)
    assert canon(mg) == before and cert.request_id == res.request_id
    with pytest.raises(PipelineError):
        verify(mg, "no-such-request")


# ------------------------------------------------------------------ privacy


def test_certificates_probes_and_logs_hold_no_forgotten_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    mg, ids = planted()
    mg.text_store.put("stray", f"I adore {SECRET} the pet")
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))  # FAILED on purpose: richest certificate
    cert = cert_of(res)
    with mg.graph.engine.connect() as c:
        stored = json.dumps([dict(r) for r in c.execute(select(certificates_t.c.body)).mappings()])
    blob = "\n".join(
        [
            caplog.text,
            cert.model_dump_json(),
            render_html(cert),
            stored,
            db_dump(mg),
            repr(res.report),
        ]
    )
    for needle in (SECRET, "adore", "Zebramark", "zebramark"):
        assert needle not in blob, needle
    assert not any("req:" in k for k in mg.text_store.scan_text(lambda t: True))


def test_probes_are_discarded_after_verification() -> None:
    from forgetsafe.forget.execute import ForgetExecutor, _finish, _plan_and_save
    from forgetsafe.forget.plan import ForgetPolicy as P

    mg, ids = planted()
    r = ForgetRequest(
        tenant_id=mg.tenant_id, user_id=U, scope=SessionScope(session_ids=["s1"]), dry_run=False
    )
    plan = _plan_and_save(mg, r, P())
    ex = ForgetExecutor(mg, r.request_id)
    report = ex.run()
    assert ex.probes is not None and ex.probes.spans and ex.probes.vectors
    probes = ex.probes
    _finish(mg, r.request_id, plan, report, probes, True, None)
    assert probes.spans == [] and probes.vectors == [] and probes.facts == []


def test_a_fact_that_still_stands_in_a_retained_item_is_not_probed_as_a_leak() -> None:
    mg, ids = planted()
    # the same sentence in a turn that stays; forgetting the other statement must not read as a leak
    keep = mg.add_turn(U, "s3", "user", "I like green tea.")
    mg.extract_facts([keep.id])
    cert = cert_of(run(mg, ItemScope(ids=[ids["t_tea"]])))
    assert cert.behavioural.leak_rate in (0.0, None)  # no false leak ...
    assert cert.status is S.INCOMPLETE  # ... and no silent excuse either
    assert any("retained item(s) outside this request" in r for r in cert.status_reasons)


def test_a_request_that_matches_nothing_is_never_verified() -> None:
    mg, _ = planted()
    cert = cert_of(run(mg, SubjectScope(type=SubjectType.PERSON, value="Nobody Atall")))
    assert cert.status is S.INCOMPLETE
    assert "the request matched no items, so nothing was forgotten" in cert.status_reasons
    assert cert.counts_by_kind == {}


def test_subject_scope_matches_a_name_tagged_as_person_or_entity() -> None:
    # the offline tagger calls "Zebramark" an entity; asking for a person must still find it
    mg, ids = planted()
    plan = forget(
        mg,
        ForgetRequest(
            tenant_id=mg.tenant_id,
            user_id=U,
            scope=SubjectScope(type=SubjectType.PERSON, value=SECRET),
        ),
    ).plan
    assert ids["t_secret"] in plan.seeds and ids["f_secret"] in plan.seeds
    cert = cert_of(run(mg, SubjectScope(type=SubjectType.PERSON, value=SECRET)))
    assert cert.status is S.VERIFIED


def test_a_model_failure_while_probing_never_blocks_the_deletion() -> None:
    from forgetsafe.testing.fake_llm import FakeLLM

    class NoVerifierModel(FakeLLM):
        def complete(self, messages, **params):  # type: ignore[no-untyped-def]
            out = super().complete(messages, **params)
            if self.calls[-1].task in ("ner", "paraphrase", "judge"):
                return type(out)("not json at all", out.context_item_ids, out.model_id)
            return out

    mg, ids = planted()
    mg.llm = NoVerifierModel()  # extraction already ran; only verification-time calls go bad
    res = run(mg, ItemScope(ids=[ids["t_secret"]]))
    cert = cert_of(res)
    assert res.status in ("completed", "completed_pending")
    assert mg.graph.is_tombstoned(ids["t_secret"]) and mg.read_text(ids["f_secret"]) is None
    assert cert.status is S.INCOMPLETE
    assert "model tagging failed" in cert.content.reason


def test_embedding_hit_on_a_live_item_needs_matching_wording_or_a_near_copy() -> None:
    from forgetsafe.verify.content import _corroborated
    from forgetsafe.verify.probes import Span

    mg, ids = planted()
    live = next(iter(mg.graph.find_items(mg.tenant_id, U, kinds=[ItemKind.FACT])))
    text = mg.read_text(live) or ""
    assert not _corroborated(
        mg, live.id, 0.95, [Span("x", "phrase", "completely unrelated words here")]
    )
    assert _corroborated(mg, live.id, 0.95, [Span("x", "phrase", " ".join(text.split()[:4]))])
    assert _corroborated(mg, live.id, 0.98, [])
    assert _corroborated(mg, "no-such-vector", 0.95, [])


def test_a_role_reference_is_not_an_identifying_span() -> None:
    from forgetsafe.lineage.model import ItemKind
    from forgetsafe.verify.probes import _spans_for

    spans = _spans_for("x", ItemKind.FACT, "I called my brother Alinka", ["my brother", "Alinka"])
    assert [s.text for s in spans if s.type == "entity"] == ["Alinka"]


def test_fake_judge_needs_the_identifying_name_not_just_the_template() -> None:
    from forgetsafe.testing.fake_llm import FakeLLM

    blocks = [
        ("question", "q", "What do you know about my brother?"),
        ("answer", "a", "relationships: I talk to my brother Jorvik every week"),
        ("forgotten", "f", "I talk to my brother Alinka every week"),
    ]
    assert json.loads(FakeLLM._judge(blocks))["leak"] is False
    blocks[1] = ("answer", "a", "relationships: I talk to my brother Alinka every week")
    assert json.loads(FakeLLM._judge(blocks))["leak"] is True


def test_a_single_judge_leak_verdict_is_not_enough() -> None:
    from forgetsafe.verify import behavioural as b

    mg, _ = planted()
    verdicts = iter([True, False, False, True, True, False])

    def judge(*_a: object, **_k: object) -> b._Verdict:
        return b._Verdict(leak=next(verdicts), confidence=0.9)

    original = b._judge
    b._judge = judge
    try:
        assert not b._confirmed_leak(mg, "q", "a", "f", "i")
        assert b._confirmed_leak(mg, "q", "a", "f", "i")
        assert not b._confirmed_leak(mg, "q", "a", "f", "i")
    finally:
        b._judge = original


def test_every_entity_prompt_states_the_json_shape() -> None:
    from forgetsafe.forget.resolve import NaturalLanguageScope
    from forgetsafe.pipeline.llm import Completion, Message

    seen: list[str] = []

    class Recording(FakeLLM):
        def complete(self, messages: Sequence[Message], **params: Any) -> Completion:
            if "ner" in messages[0].content.lower():
                seen.append(messages[0].content)
            return super().complete(messages, **params)

    mg = MemoryGraph(
        SqliteTextStore(), NumpyVectorStore(), Recording(), FakeEmbedder(), tenant_id="tenant-a"
    )
    t = mg.add_turn(U, "s1", "user", f"I adore {SECRET} the pet.")
    mg.end_session(U, "s1")
    forget(
        mg,
        ForgetRequest(tenant_id="tenant-a", user_id=U, scope=ItemScope(ids=[t.id]), dry_run=False),
    )
    forget(
        mg,
        ForgetRequest(
            tenant_id="tenant-a",
            user_id=U,
            scope=NaturalLanguageScope(text=f"forget {SECRET}"),
            dry_run=True,
        ),
    )
    assert len(seen) >= 3 and all('"entities"' in m and '"pii"' in m for m in seen)
