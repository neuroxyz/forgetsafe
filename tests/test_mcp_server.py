from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

from forgetsafe.server.config import Settings, build_memory_graph
from forgetsafe.server.mcp_server import create_server
from forgetsafe.testing.fixtures import make_memory_graph

SECRET = "Zebramark"
TEXT = f"I adore {SECRET} the pet."


async def call(client: Client, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    result = await client.call_tool(name, args or {})
    assert not result.is_error, [getattr(b, "text", b) for b in result.content]
    assert result.structured_content is not None
    return result.structured_content


async def failure(client: Client, name: str, args: dict[str, Any] | None = None) -> str:
    result = await client.call_tool(name, args or {})
    assert result.is_error
    return " ".join(getattr(b, "text", "") for b in result.content)


@pytest.fixture
def server() -> MCPServer:
    return create_server(make_memory_graph(), default_user="maya")


async def test_tools_and_their_safety_hints(server: MCPServer) -> None:
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "remember",
        "end_session",
        "recall",
        "plan_forget",
        "confirm_forget",
        "get_certificate",
    }
    hints = {n: t.annotations for n, t in tools.items()}
    assert all(h is not None for h in hints.values())
    assert hints["confirm_forget"] is not None and hints["confirm_forget"].destructive_hint is True
    assert hints["recall"] is not None and hints["recall"].read_only_hint is True
    assert hints["plan_forget"] is not None and not hints["plan_forget"].destructive_hint
    assert "confirm_forget" in (server.instructions or "")


async def test_remember_recall_forget_and_certificate(server: MCPServer) -> None:
    async with Client(server) as client:
        stored = await call(client, "remember", {"text": TEXT})
        assert stored["facts_extracted"] == 1
        await call(client, "remember", {"text": "I live in Dhaka."})
        found = await call(client, "recall", {"query": SECRET})
        assert any(SECRET in m["text"] for m in found["memories"])

        plan = await call(client, "plan_forget", {"item_ids": [stored["item_id"]]})
        assert plan["items_affected"] > 1 and "confirm_forget" in plan["next"]
        # a plan changes nothing
        again = await call(client, "recall", {"query": SECRET})
        assert any(SECRET in m["text"] for m in again["memories"])

        done = await call(client, "confirm_forget", {"request_id": plan["request_id"]})
        assert done["certificate_status"] == "VERIFIED" and done["status"] == "completed"
        gone = await call(client, "recall", {"query": SECRET})
        assert not any(SECRET in m["text"] for m in gone["memories"])
        kept = await call(client, "recall", {"query": "Dhaka"})
        assert any("Dhaka" in m["text"] for m in kept["memories"])

        cert = await call(client, "get_certificate", {"request_id": plan["request_id"]})
        assert cert["signature_valid"] is True and cert["certificate"]["status"] == "VERIFIED"
        by_id = await call(client, "get_certificate", {"certificate_id": done["certificate_id"]})
        assert by_id["certificate"]["certificate_id"] == done["certificate_id"]
        for output in (plan, done, cert):
            assert SECRET not in json.dumps(output)


async def test_confirm_needs_a_plan_and_only_works_once(server: MCPServer) -> None:
    async with Client(server) as client:
        stored = await call(client, "remember", {"text": TEXT})
        assert "unknown request_id" in await failure(
            client, "confirm_forget", {"request_id": "does-not-exist"}
        )
        plan = await call(client, "plan_forget", {"item_ids": [stored["item_id"]]})
        await call(client, "confirm_forget", {"request_id": plan["request_id"]})
        message = await failure(client, "confirm_forget", {"request_id": plan["request_id"]})
        assert "completed" in message and SECRET not in message


async def test_a_plan_names_exactly_one_scope(server: MCPServer) -> None:
    async with Client(server) as client:
        assert "exactly one" in await failure(client, "plan_forget", {})
        assert "exactly one" in await failure(
            client, "plan_forget", {"item_ids": ["x"], "everything": True}
        )
        assert "go together" in await failure(client, "plan_forget", {"subject_type": "person"})
        empty = await call(client, "plan_forget", {"item_ids": ["01ARZ3NDEKTSV4RRFFQ69G5FAV"]})
        assert empty["items_affected"] == 0 and "Nothing matched" in empty["next"]


async def test_forgetting_by_subject_session_and_everything(server: MCPServer) -> None:
    async with Client(server) as client:
        await call(client, "remember", {"text": TEXT, "session_id": "s1"})
        await call(client, "remember", {"text": "I like green tea.", "session_id": "s2"})
        by_subject = await call(
            client,
            "plan_forget",
            {"subject_type": "entity", "subject_value": SECRET},
        )
        assert by_subject["items_affected"] > 0
        by_session = await call(client, "plan_forget", {"session_id": "s2"})
        assert by_session["items_affected"] > 0
        done = await call(client, "confirm_forget", {"request_id": by_session["request_id"]})
        assert done["status"] == "completed"
        left = await call(client, "recall", {"query": "green tea"})
        assert not any("green tea" in m["text"] for m in left["memories"])
        everything = await call(client, "plan_forget", {"everything": True})
        assert everything["scope"] == "user"


async def test_plain_language_request_asks_for_a_choice_and_previews_only_on_request(
    server: MCPServer,
) -> None:
    async with Client(server) as client:
        await call(client, "remember", {"text": f"I told my ex Maria about {SECRET}."})
        await call(client, "remember", {"text": "I like green tea."})
        plan = await call(
            client, "plan_forget", {"description": f"forget everything about {SECRET}"}
        )
        assert plan["candidates"] and all("preview" not in c for c in plan["candidates"])
        previewed = await call(
            client,
            "plan_forget",
            {"description": f"forget everything about {SECRET}", "preview_candidates": True},
        )
        assert any("preview" in c for c in previewed["candidates"])
        if plan["needs_candidate_choice"]:
            assert "confirmed_item_ids" in await failure(
                client, "confirm_forget", {"request_id": plan["request_id"]}
            )
        chosen = [c["item_id"] for c in plan["candidates"]]
        done = await call(
            client,
            "confirm_forget",
            {"request_id": plan["request_id"], "confirmed_item_ids": chosen},
        )
        assert done["status"] == "completed"


async def test_input_limits_and_ids(server: MCPServer) -> None:
    async with Client(server) as client:
        assert "empty" in await failure(client, "remember", {"text": "   "})
        assert "longer than" in await failure(client, "remember", {"text": "x" * 8001})
        assert "user_id" in await failure(
            client, "remember", {"text": "hi", "user_id": "bad id with spaces"}
        )
        found = await call(client, "recall", {"query": "anything", "k": 500})
        assert found["memories"] == []


async def test_one_tenant_cannot_confirm_or_read_anothers_request(tmp_path: Path) -> None:
    settings = Settings(home=tmp_path)
    a = create_server(build_memory_graph(settings, "tenant-a"), default_user="u")
    b = create_server(build_memory_graph(settings, "tenant-b"), default_user="u")
    async with Client(a) as ca, Client(b) as cb:
        stored = await call(ca, "remember", {"text": TEXT})
        plan = await call(ca, "plan_forget", {"item_ids": [stored["item_id"]]})
        assert "unknown request_id" in await failure(
            cb, "confirm_forget", {"request_id": plan["request_id"]}
        )
        assert "unknown request_id" in await failure(
            cb, "get_certificate", {"request_id": plan["request_id"]}
        )
        found = await call(cb, "recall", {"query": SECRET})
        assert found["memories"] == []


async def test_unexpected_failures_do_not_leak_text(
    server: MCPServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from forgetsafe.pipeline.memory import MemoryGraph

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError(f"cannot handle {SECRET}")

    monkeypatch.setattr(MemoryGraph, "retrieve", boom)
    async with Client(server) as client:
        message = await failure(client, "recall", {"query": "x"})
    assert SECRET not in message and "RuntimeError" in message


async def test_real_stdio_process_end_to_end(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "forgetsafe.server.mcp_server"],
        env={"FORGETSAFE_HOME": str(tmp_path), "FORGETSAFE_USER": "maya", "PATH": ""},
    )
    async with Client(params) as client:
        stored = await call(client, "remember", {"text": TEXT})
        plan = await call(client, "plan_forget", {"item_ids": [stored["item_id"]]})
        done = await call(client, "confirm_forget", {"request_id": plan["request_id"]})
        assert done["certificate_status"] == "VERIFIED"
        cert = await call(client, "get_certificate", {"request_id": plan["request_id"]})
        assert cert["signature_valid"] is True
    # the data went to the configured home, not somewhere else
    assert (tmp_path / "lineage.db").exists()


async def test_forgetting_a_recalled_fact_cuts_only_its_sentence_from_the_message(
    tmp_path: Path,
) -> None:
    memory = build_memory_graph(Settings(home=tmp_path), "default")
    server = create_server(memory, default_user="maya")
    async with Client(server) as client:
        stored = await call(client, "remember", {"text": f"{TEXT} I live in Dhaka."})
        assert stored["facts_extracted"] == 2
        found = await call(client, "recall", {"query": SECRET})
        fact = next(m for m in found["memories"] if SECRET in m["text"])
        assert fact["source_ids"] == [stored["item_id"]]

        plan = await call(client, "plan_forget", {"item_ids": [fact["item_id"]]})
        assert plan["scope"] == "facts" and plan["sentences_cut_from_messages"] == 1
        assert plan["also_removed"] == [] and plan["added_sources"] == []
        done = await call(client, "confirm_forget", {"request_id": plan["request_id"]})
        assert done["certificate_status"] == "VERIFIED"

        kept = await call(client, "recall", {"query": "Dhaka"})
        assert any("Dhaka" in m["text"] for m in kept["memories"])
        assert not any(
            SECRET in m["text"]
            for m in (await call(client, "recall", {"query": SECRET}))["memories"]
        )
    files = [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()]
    assert not any(SECRET.encode() in blob for blob in files)
    assert any(b"Dhaka" in blob for blob in files)


async def test_a_message_with_one_sentence_is_removed_whole(tmp_path: Path) -> None:
    server = create_server(build_memory_graph(Settings(home=tmp_path), "default"), default_user="u")
    async with Client(server) as client:
        await call(client, "remember", {"text": TEXT})
        fact = next(
            m
            for m in (await call(client, "recall", {"query": SECRET}))["memories"]
            if m["kind"] == "fact"
        )
        plan = await call(client, "plan_forget", {"item_ids": [fact["item_id"]]})
        done = await call(client, "confirm_forget", {"request_id": plan["request_id"]})
        assert done["certificate_status"] == "VERIFIED"
    assert not any(SECRET.encode() in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


async def test_the_plan_names_other_memories_that_would_be_lost_with_the_message(
    tmp_path: Path,
) -> None:
    memory = build_memory_graph(Settings(home=tmp_path), "default")
    server = create_server(memory, default_user="u")
    async with Client(server) as client:
        await call(client, "remember", {"text": "I lived in Chittagong. I love Biriyani."})
        facts = (await call(client, "recall", {"query": "Chittagong"}))["memories"]
        target = next(m for m in facts if "Chittagong" in m["text"])
        fact_item = memory.graph.get_item(target["item_id"])
        assert fact_item is not None
        memory.text_store.put(fact_item.store_key, "I used to stay in the port city")

        plan = await call(client, "plan_forget", {"item_ids": [target["item_id"]]})
        assert plan["sentences_cut_from_messages"] == 0
        assert [c["preview"] for c in plan["also_removed"]] == ["I love Biriyani"]
        assert "also remove 1 other memory" in plan["next"]

        bare = await call(
            client,
            "plan_forget",
            {"item_ids": [target["item_id"]], "preview_collateral": False},
        )
        assert bare["also_removed"] and all("preview" not in c for c in bare["also_removed"])


async def test_asking_about_a_message_never_lists_its_own_facts_as_collateral(
    server: MCPServer,
) -> None:
    async with Client(server) as client:
        stored = await call(client, "remember", {"text": TEXT})
        plan = await call(client, "plan_forget", {"item_ids": [stored["item_id"]]})
        assert plan["also_removed"] == [] and SECRET not in json.dumps(plan)


async def test_opting_out_of_sources_leaves_the_message_and_verification_says_so(
    tmp_path: Path,
) -> None:
    server = create_server(build_memory_graph(Settings(home=tmp_path), "default"), default_user="u")
    async with Client(server) as client:
        await call(client, "remember", {"text": TEXT})
        found = await call(client, "recall", {"query": SECRET})
        fact = next(m for m in found["memories"] if m["kind"] == "fact")
        plan = await call(
            client, "plan_forget", {"item_ids": [fact["item_id"]], "include_sources": False}
        )
        assert plan["added_sources"] == []
        done = await call(client, "confirm_forget", {"request_id": plan["request_id"]})
        assert done["certificate_status"] != "VERIFIED"
