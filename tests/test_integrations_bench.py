"""The integration comparison harness: probes, rendering and, where installed, real arms."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest
from benchmarks import integrations_bench as ib

AVAILABLE = [lib for lib, why in ib.availability().items() if why is None]
pytestmark_any = pytest.mark.skipif(not AVAILABLE, reason="no integration library is importable")


def test_scan_bytes_and_text_distinguish_exact_from_casefold() -> None:
    assert ib.scan_bytes(b"x Zebramark y") == (True, True)
    assert ib.scan_bytes(b"x ZEBRAMARK y") == (False, True)
    assert ib.scan_bytes(b"nothing") == (False, False)
    assert ib.scan_text("a zebramark b") == (False, True)
    assert ib.scan_text("a Zebramark b") == (True, True)


def test_scan_files_and_sqlite_rows_find_planted_secret(tmp_path: Path) -> None:
    (tmp_path / "clean.bin").write_bytes(b"harmless")
    (tmp_path / "dirty.bin").write_bytes(b"..zebramark..")
    db = tmp_path / "x.db"
    conn = sqlite3.connect(db)
    conn.execute("create table t (v blob)")
    conn.execute("insert into t values (?)", (f"the {ib.SECRET} row".encode(),))
    conn.commit()
    conn.close()
    files = {h["where"]: h for h in ib.scan_files(tmp_path)}
    assert files["file:dirty.bin"]["exact"] is False and files["file:dirty.bin"]["casefold"]
    assert "file:clean.bin" not in files
    rows = ib.scan_sqlite_rows(tmp_path)
    assert [h["where"] for h in rows] == ["rows:x.db:t"] and rows[0]["exact"]
    assert list(ib.sqlite_rows_text(db))[0][0] == "t"


def test_summaries() -> None:
    assert ib.trace_summary([]) == {"exact": False, "casefold": False, "locations": []}
    t = ib.trace_summary([{"where": "w", "exact": False, "casefold": True}])
    assert t["casefold"] and not t["exact"]
    assert ib.retention_summary({"a": True, "b": False})["rate"] == 0.5
    assert ib.retention_summary({})["rate"] is None


def test_availability_and_versions() -> None:
    avail = ib.availability()
    assert set(avail) == {"mem0", "langgraph", "letta"}
    for lib in avail:
        assert ib.variants_for(lib)
        assert ib.library_version(lib) is None or isinstance(ib.library_version(lib), str)
    if sys.version_info < (3, 11):
        assert avail["letta"] is not None


def test_arm_name_is_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ib.run_arm("mem0", "qdrant-sqlite", "both", tmp_path)
    with pytest.raises(ValueError):
        ib.run_arm("nope", "x", "native", tmp_path)


def test_markdown_lists_errors_and_skipped_libraries() -> None:
    ok = {
        "leak": False,
        "trace": {"exact": True, "casefold": True, "locations": [{"where": "f"}]},
        "retention": {"rate": 1.0},
        "certificate": {"status": "VERIFIED"},
    }
    doc = {
        "library": "x",
        "library_version": "1",
        "variants": {"v": {"native": {"error": "boom"}, "wrapped": ok}},
    }
    text = ib.markdown([doc], {"y": "not installed"})
    assert "error: boom" in text and "VERIFIED" in text and "- y: not installed" in text
    assert "every library ran" in ib.markdown([], {}) or "Not run" in ib.markdown([], {})


def test_child_reports_failure_without_raising(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    assert ib.main(["--child", "nope:x:native", str(tmp_path / "w"), str(out)]) == 0
    assert "error" in json.loads(out.read_text())


@pytestmark_any
def test_langgraph_or_mem0_arms_remove_secret_from_retrieval(tmp_path: Path) -> None:
    lib = AVAILABLE[0] if AVAILABLE[0] != "letta" else None
    if lib is None:
        pytest.skip("only letta is installed; its arms need a database server")
    variant = ib.variants_for(lib)[-1]
    results = {arm: ib.run_arm(lib, variant, arm, tmp_path / arm) for arm in ib.ARMS}
    for r in results.values():
        assert r["trace_before"] is True and r["leak"] is False
        assert r["retention"]["rate"] is not None
    assert results["native"]["certificate"] is None
    assert results["wrapped"]["certificate"]["status"] in {"VERIFIED", "INCOMPLETE", "UNVERIFIED"}


@pytestmark_any
def test_run_library_and_main_write_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = next((x for x in AVAILABLE if x != "letta"), None)
    if lib is None:
        pytest.skip("only letta is installed")
    monkeypatch.setattr(ib, "availability", lambda: {lib: None, "other": "absent"})
    monkeypatch.setattr(
        ib,
        "_run_isolated",
        lambda library, variant, arm: ib.run_arm(library, variant, arm, tmp_path / variant / arm),
    )
    assert ib.main(["--out", str(tmp_path / "res")]) == 0
    doc = json.loads((tmp_path / "res" / f"integrations-{lib}.json").read_text())
    assert doc["library"] == lib and doc["variants"]
    assert "- other: absent" in (tmp_path / "res" / "integrations.md").read_text()
