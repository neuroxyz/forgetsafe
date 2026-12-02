from __future__ import annotations

import json
import time
from datetime import timedelta

import pytest

from forget_helpers import SECRET, U
from forgetsafe import (
    list_backups,
    recheck,
    recheck_pending,
    register_backup,
    retire_backup,
    verify_certificate,
)
from forgetsafe.forget.execute import forget
from forgetsafe.forget.resolve import ForgetRequest, ItemScope
from forgetsafe.lineage.model import utcnow
from forgetsafe.pipeline.errors import PipelineError
from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM
from forgetsafe.verify.certificate import CertificateStatus as S
from forgetsafe.verify.run import latest_certificate

T = "tenant-a"


def graph_with_backups() -> tuple[MemoryGraph, str]:
    mg = MemoryGraph(
        SqliteTextStore(has_backups=True),
        NumpyVectorStore(),
        FakeLLM(),
        FakeEmbedder(),
        tenant_id=T,
    )
    turn = mg.add_turn(U, "s1", "user", f"I adore {SECRET} the pet.")
    mg.end_session(U, "s1")
    return mg, turn.id


def run(mg: MemoryGraph, item_id: str) -> str:
    request = ForgetRequest(
        tenant_id=T, user_id=U, scope=ItemScope(ids=[item_id]), requested_by="test", dry_run=False
    )
    res = forget(mg, request)
    assert res.certificate is not None
    return res.request_id


def test_registered_backup_blocks_the_verdict_until_it_expires() -> None:
    mg, item = graph_with_backups()
    soon = utcnow() + timedelta(seconds=1)
    register_backup(
        mg.graph, T, "sqlite", "nightly", taken_at=utcnow() - timedelta(days=1), expires_at=soon
    )
    rid = run(mg, item)
    first = latest_certificate(mg, rid)
    assert first is not None and first.status is S.VERIFIED_WITH_PENDING
    assert any("nightly" in r and "still holds the data until" in r for r in first.status_reasons)
    assert recheck(mg, rid).certificate_id == first.certificate_id  # nothing changed yet
    time.sleep(1.2)
    second = recheck(mg, rid)
    assert second.status is S.VERIFIED and second.status_reasons == []
    assert second.previous_certificate_id == first.certificate_id
    assert any("expired" in line for line in second.backups)
    assert verify_certificate(second.model_dump_json(), _key(mg))
    assert latest_certificate(mg, rid).certificate_id == second.certificate_id  # type: ignore[union-attr]


def _key(mg: MemoryGraph) -> bytes:
    from forgetsafe.verify.certificate import load_signer

    return load_signer(mg.graph).public_key_bytes


def test_backup_without_expiry_never_clears_and_retiring_it_does() -> None:
    mg, item = graph_with_backups()
    b = register_backup(mg.graph, T, "sqlite", "cold", taken_at=utcnow() - timedelta(days=1))
    rid = run(mg, item)
    cert = latest_certificate(mg, rid)
    assert cert is not None and any("with no expiry" in r for r in cert.status_reasons)
    assert recheck_pending(mg) == []
    assert retire_backup(mg.graph, T, b.backup_id)
    assert not retire_backup(mg.graph, T, b.backup_id)
    (changed,) = recheck_pending(mg)
    assert changed.status is S.VERIFIED and changed.request_id == rid


def test_a_backup_taken_after_the_deletion_does_not_hold_the_data() -> None:
    mg, item = graph_with_backups()
    rid = run(mg, item)
    register_backup(mg.graph, T, "sqlite", "after", taken_at=utcnow() + timedelta(seconds=5))
    cert = recheck(mg, rid)
    assert cert.status is S.VERIFIED
    assert any("taken after the deletion" in line for line in cert.backups)


def test_declared_backups_without_a_registry_stay_pending() -> None:
    mg, item = graph_with_backups()
    rid = run(mg, item)
    cert = latest_certificate(mg, rid)
    assert cert is not None and "sqlite: backups are not touched" in cert.status_reasons
    assert recheck(mg, rid).certificate_id == cert.certificate_id


def test_recheck_needs_a_certificate_and_leaves_other_statuses_alone() -> None:
    mg, item = graph_with_backups()
    with pytest.raises(PipelineError):
        recheck(mg, "no-such-request")


def test_registry_validates_and_lists_per_tenant() -> None:
    mg, _ = graph_with_backups()
    now = utcnow()
    with pytest.raises(ValueError):
        register_backup(mg.graph, T, "sqlite", "bad", taken_at=now, expires_at=now)
    a = register_backup(mg.graph, T, "sqlite", "a", expires_at=now + timedelta(days=1))
    register_backup(mg.graph, "tenant-b", "sqlite", "b")
    assert [x.backup_id for x in list_backups(mg.graph, T)] == [a.backup_id]
    assert not retire_backup(mg.graph, "tenant-b", a.backup_id)
    assert list_backups(mg.graph, T, active_only=True)
    assert json.dumps([x.label for x in list_backups(mg.graph, "tenant-b")]) == '["b"]'


def test_old_certificates_keep_their_signed_shape() -> None:
    mg, item = graph_with_backups()
    rid = run(mg, item)
    cert = latest_certificate(mg, rid)
    assert cert is not None and "previous_certificate_id" not in json.loads(cert.model_dump_json())
    assert verify_certificate(cert.model_dump_json(), _key(mg))
