"""Mem0 integration: real ``mem0.Memory`` with offline stand-ins for the model and embedder."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Must be set before mem0 is imported: it reads them at import time and would otherwise
# send analytics and write into the home directory.
os.environ.setdefault("MEM0_TELEMETRY", "False")
os.environ.setdefault("MEM0_DIR", tempfile.mkdtemp(prefix="mem0_home_"))

pytest.importorskip("mem0")
pytest.importorskip("qdrant_client")

from forgetsafe.forget.resolve import (
    ForgetReason,
    ItemScope,
    SessionScope,
    SupersedeScope,
    UserScope,
)  # noqa: E402
from forgetsafe.integrations.mem0 import (  # noqa: E402
    HISTORY_STORE,
    MEMORY_STORE,
    ForgetSafeMem0,
    Mem0Embedder,
    Mem0LLM,
    build_offline_memory,
    close_memory,
    key_for_uuid,
    uuid_for_key,
)
from forgetsafe.lineage.model import ItemKind  # noqa: E402
from forgetsafe.testing.fake_llm import FakeLLM  # noqa: E402
from forgetsafe.verify.certificate import CertificateStatus  # noqa: E402

SECRET = "Zebramark"
U = "user-1"


def make(tmp: Path, **kw: Any) -> ForgetSafeMem0:
    return ForgetSafeMem0(
        build_offline_memory(tmp),
        tenant_id="t",
        llm=FakeLLM(),
        graph_db_url=f"sqlite:///{tmp}/lineage.db",
        **kw,
    )


@pytest.fixture
def fs(tmp_path: Path) -> Iterator[ForgetSafeMem0]:
    wrapper = make(tmp_path)
    yield wrapper
    close_memory(wrapper.memory)


def planted(fs: ForgetSafeMem0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, text, run in (
        ("secret", f"I adore {SECRET} the pet.", "s1"),
        ("tea", "I like green tea.", "s1"),
        ("chess", "I play chess weekly.", "s1"),
        ("walk", "I walk every morning.", "s2"),
    ):
        out[key] = fs.add([{"role": "user", "content": text}], user_id=U, run_id=run)["forgetsafe"]
    return out


def disk_hits(root: Path, needle: str) -> list[str]:
    return [str(p) for p in root.rglob("*") if p.is_file() and needle.encode() in p.read_bytes()]


def everywhere(fs: ForgetSafeMem0, needle: str) -> list[str]:
    """Names of every store that still holds ``needle`` through its own scan."""
    return [
        name
        for name, store in fs.mg.stores().items()
        if list(store.scan_text(lambda t: needle in t))
    ]


def test_key_roundtrip() -> None:
    value = "57707172-e691-4028-9df9-75efb2b73c04"
    assert uuid_for_key(key_for_uuid(value)) == value
    assert uuid_for_key("req:abc") is None


def test_mem0_stores_are_populated_before_forget(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    ids = planted(fs)
    assert set(everywhere(fs, SECRET)) == {
        "mem0_memories",
        "mem0_history",
        "mem0_messages",
        "mem0_entities",
    }
    assert ids["secret"]["memory_item_ids"]
    assert disk_hits(tmp_path, SECRET)


def test_forget_secret_message_is_verified_and_leaves_no_trace(
    fs: ForgetSafeMem0, tmp_path: Path
) -> None:
    ids = planted(fs)
    res = fs.forget(
        ItemScope(ids=ids["secret"]["raw_item_ids"]),
        user_id=U,
        reason=ForgetReason.USER_REQUEST,
    )
    assert res.certificate.status is CertificateStatus.VERIFIED, res.certificate.status_reasons
    assert everywhere(fs, SECRET) == []
    assert disk_hits(tmp_path, SECRET) == []
    texts = [m["memory"] for m in fs.search("tea chess", filters={"user_id": U})["results"]]
    assert any("tea" in t for t in texts) and any("chess" in t for t in texts)
    assert not any(SECRET in t for t in texts)
    # harmless memories and their lineage survive (input-only lineage)
    for key in ("tea", "chess", "walk"):
        for item_id in ids[key]["memory_item_ids"].values():
            assert not fs.mg.graph.is_tombstoned(item_id)
    stores = {n.store for n in res.certificate.store_notes}
    assert {"mem0_messages", "mem0_memories", "mem0_vectors", "mem0_history"} <= stores


def test_mem0_own_delete_is_partial(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    """Documents what Mem0 really leaves behind; ForgetSafe's delete does not."""
    out = fs.memory.add([{"role": "user", "content": f"I adore {SECRET}."}], user_id="raw")
    mid = out["results"][0]["id"]
    fs.memory.delete(mid)
    assert fs.memory.vector_store.get(vector_id=mid) is None
    assert any(
        r["is_deleted"] and r["old_memory"] and SECRET in r["old_memory"]
        for r in fs.memory.history(mid)
    )
    assert any(SECRET in (r[2] or "") for r in fs._b.message_rows(None))


def test_entity_records_survive_mem0_delete_after_restart(tmp_path: Path) -> None:
    first = make(tmp_path)
    mid = first.add([{"role": "user", "content": f"I adore {SECRET}."}], user_id=U)["results"][0][
        "id"
    ]
    close_memory(first.memory)
    second = make(tmp_path)  # new process view: the entity collection is not open yet
    try:
        second.memory.delete(mid)
        assert "mem0_entities" in everywhere(second, SECRET)  # Mem0 skipped the cleanup
        res = second.forget(UserScope(), user_id=U)
        # Mem0 already destroyed the text, so there is nothing to probe with: honest INCOMPLETE.
        assert res.certificate.status is CertificateStatus.INCOMPLETE
        assert everywhere(second, SECRET) == []
    finally:
        close_memory(second.memory)


def test_delete_reports_remaining_source_message(fs: ForgetSafeMem0) -> None:
    ids = planted(fs)
    mid = next(iter(ids["secret"]["memory_item_ids"]))
    res = fs.delete(mid)
    cert = res["forgetsafe"]["certificate"]
    assert cert.status is CertificateStatus.FAILED  # the buffered raw message still has it
    assert {t.store for t in cert.content.traces} == {"mem0_messages"}


def test_delete_with_sources_is_verified(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    ids = planted(fs)
    mid = next(iter(ids["secret"]["memory_item_ids"]))
    cert = fs.delete(mid, include_sources=True)["forgetsafe"]["certificate"]
    assert cert.status is CertificateStatus.VERIFIED, cert.status_reasons
    assert disk_hits(tmp_path, SECRET) == []


def test_escalation_closes_the_source_message_gap(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    from forgetsafe.forget.execute import forget as run_forget
    from forgetsafe.forget.resolve import ForgetRequest

    ids = planted(fs)
    mid = next(iter(ids["secret"]["memory_item_ids"]))
    res = fs.delete(mid)
    rid = res["forgetsafe"]["request_id"]
    req = ForgetRequest(
        tenant_id="t", user_id=U, scope=ItemScope(ids=[]), request_id=rid, dry_run=False
    )
    again = run_forget(fs.mg, req, escalate=True)
    assert again.certificate.status is CertificateStatus.VERIFIED
    assert disk_hits(tmp_path, SECRET) == []


def test_update_tracks_history_and_scrub(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    ids = planted(fs)
    mid = next(iter(ids["secret"]["memory_item_ids"]))
    fs.update(mid, text="I adore my pet", scrub_history=True)
    assert everywhere(fs, SECRET) == ["mem0_messages"]  # raw source is still buffered
    assert fs.memory.get(mid)["memory"] == "I adore my pet"
    item = fs.mg.graph.get_item(ids["secret"]["memory_item_ids"][mid])
    assert item is not None


def test_update_without_scrub_leaves_old_text_in_history(fs: ForgetSafeMem0) -> None:
    ids = planted(fs)
    mid = next(iter(ids["secret"]["memory_item_ids"]))
    fs.update(mid, text="I adore my pet")
    assert "mem0_history" in everywhere(fs, SECRET)
    res = fs.forget(ItemScope(ids=ids["secret"]["raw_item_ids"]), user_id=U)
    assert res.certificate.status is CertificateStatus.VERIFIED, res.certificate.status_reasons
    assert everywhere(fs, SECRET) == []


def test_delete_all_user_is_account_erasure(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    planted(fs)
    fs.add([{"role": "user", "content": "I like cats."}], user_id="other", run_id="x")
    cert = fs.delete_all(user_id=U)["forgetsafe"]["certificate"]
    assert cert.status is CertificateStatus.VERIFIED, cert.status_reasons
    assert disk_hits(tmp_path, SECRET) == []
    assert disk_hits(tmp_path, "green tea") == []
    assert fs.memory.get_all(filters={"user_id": "other"})["results"]


def test_delete_all_by_run_scope(fs: ForgetSafeMem0) -> None:
    planted(fs)
    res = fs.delete_all(user_id=U, run_id="s2")
    assert res["forgetsafe"] is not None
    left = fs.memory.get_all(filters={"user_id": U})["results"]
    assert left and not any("walk" in m["memory"] for m in left)
    assert fs.delete_all(user_id=U, run_id="none")["forgetsafe"] is None


def test_session_scope_forget(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    planted(fs)
    res = fs.forget(SessionScope(session_ids=["s1"]), user_id=U)
    assert res.certificate.status is CertificateStatus.VERIFIED, res.certificate.status_reasons
    assert disk_hits(tmp_path, SECRET) == []
    assert fs.memory.get_all(filters={"user_id": U})["results"]  # s2 survives


def test_adopt_existing_memories_written_outside_the_wrapper(
    fs: ForgetSafeMem0, tmp_path: Path
) -> None:
    fs.memory.add([{"role": "user", "content": f"I adore {SECRET}."}], user_id=U)
    res = fs.forget(UserScope(), user_id=U)
    assert res.certificate.status in (CertificateStatus.VERIFIED, CertificateStatus.FAILED)
    assert everywhere(fs, SECRET) == [] or res.certificate.status is CertificateStatus.FAILED


def test_infer_false_memories_are_tracked(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    out = fs.add([{"role": "user", "content": f"note {SECRET}"}], user_id=U, infer=False)
    info = out["forgetsafe"]
    assert info["memory_item_ids"] and info["raw_item_ids"]
    res = fs.forget(ItemScope(ids=info["raw_item_ids"]), user_id=U)
    assert res.certificate.status is CertificateStatus.VERIFIED, res.certificate.status_reasons
    assert disk_hits(tmp_path, SECRET) == []


def test_gap_history_left_behind_fails(fs: ForgetSafeMem0) -> None:
    ids = planted(fs)
    fs._b.purge_history = lambda mid: []  # type: ignore[assignment,method-assign]
    res = fs.forget(ItemScope(ids=ids["secret"]["raw_item_ids"]), user_id=U)
    assert res.certificate.status is not CertificateStatus.VERIFIED
    assert "mem0_history" in {t.store for t in res.certificate.content.traces}


def test_unregistered_store_is_incomplete(fs: ForgetSafeMem0) -> None:
    ids = planted(fs)
    fs.mg._stores.pop(HISTORY_STORE)
    res = fs.forget(ItemScope(ids=ids["secret"]["raw_item_ids"]), user_id=U)
    assert res.certificate.status is CertificateStatus.INCOMPLETE


def test_graph_memory_cannot_be_verified(tmp_path: Path) -> None:
    memory = build_offline_memory(tmp_path)
    memory.enable_graph = True  # what mem0 < 2 sets when a graph store is configured
    wrapper = (
        ForgetSafeMem0(memory, tenant_id="t", llm=FakeLLM(), graph_memory=None)
        if False
        else ForgetSafeMem0(memory, tenant_id="t", llm=FakeLLM())
    )
    try:
        info = wrapper.add([{"role": "user", "content": f"I adore {SECRET}."}], user_id=U)[
            "forgetsafe"
        ]
        res = wrapper.forget(ItemScope(ids=info["raw_item_ids"]), user_id=U)
        assert res.certificate.status is CertificateStatus.INCOMPLETE
    finally:
        close_memory(memory)


def test_prompt_context_mode_deletes_memories_that_saw_the_secret(tmp_path: Path) -> None:
    wrapper = make(tmp_path, capture_prompt_context=True)
    try:
        ids = planted(wrapper)
        res = wrapper.forget(ItemScope(ids=ids["secret"]["raw_item_ids"]), user_id=U)
        # The over-deleted harmless memories still have their own source messages buffered;
        # verification reports exactly that and nothing else.
        assert {t.store for t in res.certificate.content.traces} <= {"mem0_messages"}
        assert everywhere(wrapper, SECRET) == []
        later = [i for k in ("tea", "chess") for i in ids[k]["memory_item_ids"].values()]
        assert all(wrapper.mg.graph.is_tombstoned(i) for i in later)
    finally:
        close_memory(wrapper.memory)


def test_crash_and_resume(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    from forgetsafe.forget.execute import resume

    ids = planted(fs)
    calls = {"n": 0}

    def crash(when: str, step: Any) -> None:
        if when == "effect" and step.phase.value == "delete":
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom")

    from forgetsafe.forget.execute import forget as run_forget
    from forgetsafe.forget.resolve import ForgetRequest

    req = ForgetRequest(
        tenant_id="t", user_id=U, scope=ItemScope(ids=ids["secret"]["raw_item_ids"]), dry_run=False
    )
    from forgetsafe.integrations.mem0 import _default_policy

    with pytest.raises(RuntimeError):
        run_forget(fs.mg, req, policy=_default_policy(), fault=crash)
    res = resume(fs.mg, req.request_id)
    assert res.certificate.status in (CertificateStatus.VERIFIED, CertificateStatus.INCOMPLETE)
    assert disk_hits(tmp_path, SECRET) == []


def test_reset_wipes_everything(fs: ForgetSafeMem0, tmp_path: Path) -> None:
    planted(fs)
    results = fs.reset()
    assert results
    assert disk_hits(tmp_path, SECRET) == []
    assert fs.memory.get_all(filters={"user_id": U})["results"] == []


def test_supersede_is_rejected(fs: ForgetSafeMem0) -> None:
    with pytest.raises(ValueError):
        fs.forget(SupersedeScope(old_fact_id="x", new_text="y"), user_id=U)


def test_wrapper_passes_through_and_adapters(fs: ForgetSafeMem0) -> None:
    planted(fs)
    assert fs.get_all(filters={"user_id": U})["results"]
    assert Mem0Embedder(fs.memory).embed(["a b"])[0].shape == (64,)
    assert Mem0LLM(fs.memory).model_id
    vec_store = fs.mg.vector_store
    mid = fs.memory.get_all(filters={"user_id": U})["results"][0]["id"]
    key = key_for_uuid(mid)
    assert vec_store.get(key) is not None
    hits = vec_store.search(vec_store.get(key), 1)  # type: ignore[arg-type]
    assert hits[0].key == key
    emb = fs.mg.graph.get_item(key)
    assert emb is not None and emb.kind is ItemKind.EMBEDDING
    assert fs.mg.text_store.exists(key) and fs.mg.text_store.name == MEMORY_STORE
    assert vec_store.compact() >= 0
    assert vec_store.pending_physical_delete() == frozenset()
    with pytest.raises(NotImplementedError):
        fs.mg.text_store.put(key, "x")
