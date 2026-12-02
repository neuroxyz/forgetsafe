from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from forgetsafe.server.api import create_app, create_app_from_env
from forgetsafe.server.config import Settings, build_memory_graph, validate_tenant
from forgetsafe.verify.certificate import load_signer, verify_certificate

SECRET = "Zebramark"
KEYS = {"key-a": "tenant-a", "key-b": "tenant-b"}
A = {"X-API-Key": "key-a"}
B = {"X-API-Key": "key-b"}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(home=tmp_path / "home", db_url=f"sqlite:///{tmp_path / 'g.db'}")


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(
        create_app(lambda t: build_memory_graph(settings, t), KEYS), raise_server_exceptions=False
    )


def seed(client: TestClient, headers: dict[str, str] = A) -> dict[str, str]:
    ids: dict[str, str] = {}
    for key, text in (("secret", f"I adore {SECRET} the pet."), ("tea", "I like green tea.")):
        r = client.post(
            "/v1/turns",
            headers=headers,
            json={"user_id": "u1", "session_id": "s1", "role": "user", "text": text},
        )
        assert r.status_code == 200, r.text
        ids[key] = r.json()["item_id"]
    r = client.post("/v1/consolidate", headers=headers, json={"user_id": "u1", "session_id": "s1"})
    assert r.status_code == 200 and r.json()["facts"] == 2
    return ids


def test_health_docs_and_openapi_need_no_key(client: TestClient) -> None:
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in (
        "/v1/turns",
        "/v1/forget",
        "/v1/forget/{request_id}/confirm",
        "/v1/forget/{request_id}",
        "/v1/certificates/{certificate_id}",
        "/v1/verify/{request_id}",
        "/v1/lineage/{item_id}",
    ):
        assert p in paths


def test_api_key_auth_per_tenant(client: TestClient) -> None:
    body = {"user_id": "u", "session_id": "s", "role": "user", "text": "hi"}
    assert client.post("/v1/turns", json=body).status_code == 401
    assert client.post("/v1/turns", json=body, headers={"X-API-Key": "nope"}).status_code == 401
    assert (
        client.post("/v1/turns", json=body, headers={"Authorization": "Bearer key-a"}).status_code
        == 200
    )
    assert (
        client.post("/v1/turns", json=body, headers={"Authorization": "Basic key-a"}).status_code
        == 401
    )
    assert client.post("/v1/turns", json=body, headers=A).status_code == 200


def test_rate_limit_returns_429_with_retry_after(settings: Settings) -> None:
    c = TestClient(
        create_app(lambda t: build_memory_graph(settings, t), KEYS, rate_limit_per_minute=3)
    )
    codes = [c.get("/v1/lineage/x", headers=A).status_code for _ in range(5)]
    assert codes[:3] == [404, 404, 404] and codes[3] == 429
    r = c.get("/v1/lineage/x", headers=A)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert c.get("/v1/lineage/x", headers=B).status_code == 404  # buckets are per key


def test_dry_run_default_then_confirm_then_certificate(
    client: TestClient, settings: Settings
) -> None:
    ids = seed(client)
    r = client.post(
        "/v1/forget",
        headers=A,
        json={"user_id": "u1", "scope": {"kind": "item", "ids": [ids["secret"]]}},
    )
    assert r.status_code == 200
    plan = r.json()
    assert (
        plan["status"] == "planned" and plan["certificate_id"] is None
    )  # dry_run defaults to true
    assert ids["secret"] in plan["plan_text"] and SECRET not in r.text
    assert plan["counts"]["delete"]["raw_turn"] == 1 and plan["cost"]["llm_calls"] >= 0
    assert client.get(f"/v1/lineage/{ids['secret']}", headers=A).status_code == 200  # untouched
    rid = plan["request_id"]
    assert client.get(f"/v1/forget/{rid}", headers=A).json()["status"] == "planned"

    done = client.post(f"/v1/forget/{rid}/confirm", headers=A)
    assert done.status_code == 200, done.text
    view = done.json()
    assert view["status"] == "completed" and view["certificate_status"] == "VERIFIED"
    assert view["deleted_by_kind"]["raw_turn"] == 1 and SECRET not in done.text

    cert = client.get(f"/v1/certificates/{view['certificate_id']}", headers=A)
    assert cert.headers["content-type"].startswith("application/json")
    pub = load_signer(build_memory_graph(settings, "tenant-a").graph).public_key
    assert verify_certificate(cert.text, pub)  # exactly the signed bytes
    assert SECRET not in cert.text
    page = client.get(f"/v1/certificates/{view['certificate_id']}?format=html", headers=A)
    assert page.headers["content-type"].startswith("text/html") and "VERIFIED" in page.text
    page2 = client.get(
        f"/v1/certificates/{view['certificate_id']}", headers={**A, "Accept": "text/html"}
    )
    assert "<!doctype html>" in page2.text
    assert (
        client.get(f"/v1/certificates/{view['certificate_id']}?format=xml", headers=A).status_code
        == 422
    )
    assert client.get(f"/v1/forget/{rid}", headers=A).json()["certificate_status"] == "VERIFIED"

    again = client.post(f"/v1/verify/{rid}", headers=A)
    assert (
        again.status_code == 200 and again.json()["status"] == "INCOMPLETE"
    )  # probes are not persisted
    assert (
        client.post(f"/v1/forget/{rid}/confirm", headers=A).status_code == 400
    )  # already executed


def test_direct_execution_and_lineage_view(client: TestClient) -> None:
    ids = seed(client)
    lin = client.get(f"/v1/lineage/{ids['tea']}", headers=A).json()
    assert lin["kind"] == "raw_turn" and {d["kind"] for d in lin["descendants"]} >= {
        "fact",
        "embedding",
    }
    assert all(set(x) == {"id", "kind"} for x in lin["descendants"])  # ids and kinds only
    r = client.post(
        "/v1/forget",
        headers=A,
        json={
            "user_id": "u1",
            "scope": {"kind": "item", "ids": [ids["secret"]]},
            "dry_run": False,
            "reason": "consent_withdrawn",
        },
    )
    assert r.status_code == 200 and r.json()["certificate_status"] == "VERIFIED"
    assert client.get(f"/v1/lineage/{ids['secret']}", headers=A).json()["status"] == "tombstoned"


def test_tenants_cannot_see_each_others_requests_certificates_or_items(client: TestClient) -> None:
    ids = seed(client)
    r = client.post(
        "/v1/forget",
        headers=A,
        json={"user_id": "u1", "scope": {"kind": "item", "ids": [ids["secret"]]}, "dry_run": False},
    )
    rid, cid = r.json()["request_id"], r.json()["certificate_id"]
    for url in (f"/v1/forget/{rid}", f"/v1/certificates/{cid}", f"/v1/lineage/{ids['tea']}"):
        assert client.get(url, headers=B).status_code == 404, url
    assert client.post(f"/v1/forget/{rid}/confirm", headers=B).status_code == 404
    assert client.post(f"/v1/verify/{rid}", headers=B).status_code == 404
    # a body cannot name another tenant: the tenant always comes from the key
    assert (
        client.post(
            "/v1/forget",
            headers=B,
            json={"user_id": "u1", "tenant_id": "tenant-a", "scope": {"kind": "user"}},
        ).status_code
        == 422
    )


def test_validation_and_conflict_responses(client: TestClient) -> None:
    assert (
        client.post(
            "/v1/turns",
            headers=A,
            json={"user_id": "u", "session_id": "s", "role": "robot", "text": "x"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/forget", headers=A, json={"user_id": "u", "scope": {"kind": "bogus"}}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/turns",
            headers=A,
            json={"user_id": "u", "session_id": "s", "role": "user", "text": "x", "extra": 1},
        ).status_code
        == 422
    )
    assert client.get("/v1/forget/nope", headers=A).status_code == 404
    assert client.get("/v1/certificates/nope", headers=A).status_code == 404
    seed(client)
    r = client.post(
        "/v1/forget",
        headers=A,
        json={
            "user_id": "u1",
            "scope": {"kind": "natural_language", "text": "qqqq zzzz"},
            "dry_run": False,
        },
    )
    assert r.status_code == 409 and r.json()["needs_confirmation"] is True


def test_unhandled_errors_are_generic_and_logged_without_text(
    client: TestClient,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from forgetsafe.pipeline.memory import MemoryGraph

    def boom(self: MemoryGraph, *a: Any, **k: Any) -> None:
        raise RuntimeError(f"failed while handling {SECRET}")

    monkeypatch.setattr(MemoryGraph, "add_turn", boom)
    caplog.set_level(logging.DEBUG)
    r = client.post(
        "/v1/turns",
        headers=A,
        json={"user_id": "u", "session_id": "s", "role": "user", "text": f"I love {SECRET}"},
    )
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}
    assert SECRET not in r.text and SECRET not in caplog.text


def test_settings_and_factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("FORGETSAFE_API_KEYS",):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError):
        create_app_from_env()
    monkeypatch.setenv("FORGETSAFE_API_KEYS", "t1:k1, t2:k2")
    monkeypatch.setenv("FORGETSAFE_HOME", str(tmp_path))
    s = Settings.from_env()
    assert s.api_keys == {"k1": "t1", "k2": "t2"} and s.vector == "numpy"
    app = create_app_from_env()
    c = TestClient(app)
    assert (
        c.post(
            "/v1/turns",
            headers={"X-API-Key": "k1"},
            json={"user_id": "u", "session_id": "s", "role": "user", "text": "hi"},
        ).status_code
        == 200
    )
    with pytest.raises(ValueError):
        validate_tenant("../etc")
    monkeypatch.setenv("FORGETSAFE_API_KEYS", "bad/tenant:k")
    with pytest.raises(ValueError):
        Settings.from_env()
    with pytest.raises(ValueError):
        build_memory_graph(Settings(home=tmp_path, vector="nope"), "t")
    with pytest.raises(ValueError):
        build_memory_graph(Settings(home=tmp_path, vector="pgvector"), "t")


def test_backups_block_then_clear_a_certificate(client: TestClient) -> None:
    ids = seed(client)
    r = client.post(
        "/v1/backups",
        headers=A,
        json={"store": "sqlite", "label": "nightly", "taken_at": "2020-01-01T00:00:00Z"},
    )
    assert r.status_code == 200
    backup_id = r.json()["backup_id"]
    assert client.get("/v1/backups", headers=B).json() == []
    assert [b["label"] for b in client.get("/v1/backups", headers=A).json()] == ["nightly"]
    bad = client.post(
        "/v1/backups",
        headers=A,
        json={
            "store": "sqlite",
            "label": "x",
            "taken_at": "2021-01-01T00:00:00Z",
            "expires_at": "2020-01-01T00:00:00Z",
        },
    )
    assert bad.status_code == 422
    body = {"user_id": "u1", "scope": {"kind": "item", "ids": [ids["secret"]]}, "dry_run": False}
    done = client.post("/v1/forget", headers=A, json=body).json()
    assert done["certificate_status"] == "VERIFIED_WITH_PENDING"
    assert client.delete(f"/v1/backups/{backup_id}", headers=B).status_code == 404
    assert client.delete(f"/v1/backups/{backup_id}", headers=A).json() == {"retired": True}
    assert client.delete(f"/v1/backups/{backup_id}", headers=A).status_code == 404
    cert = client.post(f"/v1/forget/{done['request_id']}/recheck", headers=A).json()
    assert cert["status"] == "VERIFIED"
    assert client.post("/v1/recheck", headers=A).json() == {"changed": []}
