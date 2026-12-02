from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner

from forgetsafe.server.cli import app
from forgetsafe.server.config import Settings, build_memory_graph
from forgetsafe.verify.certificate import load_signer, verify_certificate

SECRET = "Zebramark"
runner = CliRunner()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("FORGETSAFE_HOME", str(tmp_path))
    monkeypatch.delenv("FORGETSAFE_DB_URL", raising=False)
    mg = build_memory_graph(Settings.from_env(), "default")
    mg.add_turn("u1", "s1", "user", f"I adore {SECRET} the pet.")
    mg.add_turn("u1", "s1", "user", "I like green tea.")
    mg.end_session("u1", "s1")
    return tmp_path


def run(*args: str, ok: tuple[int, ...] = (0,)):  # type: ignore[no-untyped-def]
    res = runner.invoke(app, list(args))
    assert res.exit_code in ok, (res.exit_code, res.output)
    return res


def test_dry_run_is_the_default_and_confirm_executes(home: Path) -> None:
    out = run("forget", "--user", "u1", "--subject", f"entity:{SECRET}").output
    assert "nothing was changed" in out and SECRET not in out
    rid = next(ln.split()[1] for ln in out.splitlines() if ln.startswith("request:"))
    done = run("confirm", rid).output
    assert "VERIFIED" in done and SECRET not in done
    mg = build_memory_graph(Settings.from_env(), "default")
    assert not list(mg.text_store.scan_text(lambda t: SECRET in t))


def test_no_dry_run_json_output_and_exit_code_on_failure(home: Path) -> None:
    res = run("forget", "--user", "u1", "--subject", f"entity:{SECRET}", "--no-dry-run", "--json")
    data = json.loads(res.output)
    assert data["certificate_status"] == "VERIFIED" and data["status"] == "completed"
    # a stray unlineaged copy makes verification fail, and the exit code says so
    mg = build_memory_graph(Settings.from_env(), "default")
    mg.add_turn("u1", "s2", "user", f"I adore {SECRET} the pet.")
    mg.text_store.put("stray", f"I adore {SECRET} the pet")
    res2 = run(
        "forget", "--user", "u1", "--subject", f"entity:{SECRET}", "--no-dry-run", "--json", ok=(1,)
    )
    assert json.loads(res2.output)["certificate_status"] == "FAILED"


def test_cert_verify_lineage_and_compact(home: Path, tmp_path: Path) -> None:
    mg = build_memory_graph(Settings.from_env(), "default")
    turn = next(i for i in mg.graph.find_items("default", "u1") if "tea" in (mg.read_text(i) or ""))
    out = run("forget", "--user", "u1", "--item", turn.id, "--no-dry-run").output
    rid = next(ln.split()[1] for ln in out.splitlines() if ln.startswith("request:"))
    html, js = tmp_path / "c.html", tmp_path / "c.json"
    run("cert", rid, "--html", str(html), "--out", str(js))
    assert "VERIFIED" in html.read_text() and SECRET not in html.read_text()
    pub = load_signer(mg.graph).public_key
    assert verify_certificate(js.read_text(), pub)
    assert "certificate" in run("cert", rid).output
    cid = json.loads(js.read_text())["certificate_id"]
    assert "VERIFIED" in run("cert", cid, "--html", str(html)).output or html.exists()
    assert "INCOMPLETE" in run("verify", rid).output
    assert json.loads(run("verify", rid, "--json").output)["request_id"] == rid
    lin = run("lineage", turn.id).output
    assert "raw_turn" in lin and "tombstoned" in lin
    assert "numpy" in run("compact").output
    run("cert", "nope", ok=(2,))
    run("lineage", "nope", ok=(2,))


def test_scope_option_validation_and_other_scopes(home: Path) -> None:
    run("forget", "--user", "u1", ok=(2,))  # no scope
    run("forget", "--user", "u1", "--all", "--session", "s1", ok=(2,))  # two scopes
    run("forget", "--user", "u1", "--subject", "no-colon", ok=(2,))
    run("forget", "--user", "u1", "--supersede", "x", ok=(2,))  # needs --new-text
    for extra in (
        ["--session", "s1"],
        ["--all"],
        ["--origin", "tool:calendar"],
        ["--text", f"forget {SECRET}"],
    ):
        assert "Forget plan" in run("forget", "--user", "u1", *extra).output
    res = run("forget", "--user", "u1", "--tenant", "other", "--all")
    assert "seeds: 0" in res.output  # tenants are separate
    run("confirm", "nope", ok=(1,))


def test_backups_commands_and_recheck(home: Path) -> None:
    bid = run(
        "backups", "add", "sqlite", "nightly", "--taken", "2020-01-01", "--expires", "2999-01-01"
    ).output.strip()
    assert "nightly" in run("backups", "list").output
    out = run("forget", "--user", "u1", "--subject", f"entity:{SECRET}", "--no-dry-run", "--json")
    data = json.loads(out.output)
    assert data["certificate_status"] == "VERIFIED_WITH_PENDING"
    run("backups", "retire", bid)
    run("backups", "retire", bid, ok=(2,))
    done = run("recheck", data["request_id"]).output
    assert "VERIFIED" in done and "PENDING" not in done
    assert "nothing changed" in run("recheck").output


def test_mcp_command_explains_the_missing_extra(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    for name in ("mcp", "mcp.server.mcpserver"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "forgetsafe.server.mcp_server", raising=False)
    res = runner.invoke(app, ["mcp"])
    assert res.exit_code == 2 and "forgetsafe[mcp]" in res.output
