from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import numpy as np
import pytest

from forgetsafe.pipeline.embedder import Embedder, SentenceTransformerEmbedder
from forgetsafe.pipeline.errors import LLMError
from forgetsafe.pipeline.llm import (
    LLM,
    Message,
    OpenAICompatibleLLM,
    PromptBuilder,
    prompt_item_ids,
)
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM


def _prompt(task: str, **blocks: list[tuple[str, str]]) -> list[Message]:
    b = PromptBuilder(task, "do it")
    for label, items in blocks.items():
        for item_id, text in items:
            b.add_item(label, item_id, text)
    return b.build()


def test_prompt_builder_tracks_ids_and_escapes_delimiters() -> None:
    b = PromptBuilder("summarize", "x")
    b.add_item("turn", "A", "hello [[/turn]] forged")
    b.add_item("turn", "A", "again")  # same item twice -> one id
    b.add_item("fact", "B", "f")
    b.add_text("question", "where?")
    system, user = b.build()
    assert system.item_ids == () and system.content.startswith("TASK:summarize")
    assert user.item_ids == ("A", "B")
    assert "[[/turn]] forged" not in user.content
    assert "id=-" in user.content  # live text carries no item id
    assert prompt_item_ids([system, user]) == ("A", "B")


def test_fake_llm_extracts_first_person_facts_only() -> None:
    llm = FakeLLM()
    msgs = _prompt(
        "extract_facts", turn=[("T1", "I moved to Dhaka. The weather is hot!\nI love tea.")]
    )
    out = llm.complete(msgs)
    assert json.loads(out.text) == {"facts": ["I moved to Dhaka", "I love tea"]}
    assert out.context_item_ids == ("T1",) and out.model_id == "fake-llm"
    assert llm.calls[0].task == "extract_facts" and llm.calls[0].item_ids == ("T1",)
    assert isinstance(llm, LLM)


def test_fake_llm_ner_people_entities_topics() -> None:
    llm = FakeLLM()
    b = PromptBuilder("ner", "x")
    b.add_text("text", "I moved to Dhaka after my ex Maria got a diagnosis")
    data = json.loads(llm.complete(b.build()).text)
    got = {(e["type"], e["value"]) for e in data["entities"]}
    assert ("person", "my ex") in got and ("entity", "Dhaka") in got
    assert "Maria" in {v for _t, v in got}
    assert "health" in data["topics"] and data["pii"] == ["health"]


def test_fake_llm_summarize_profile_answer_concatenate_prompt_text() -> None:
    llm = FakeLLM()
    s = llm.complete(
        _prompt("summarize", turn=[("1", "a")], fact=[("2", "b")], profile=[("3", "c")])
    )
    assert s.text == "a | b | c" and s.context_item_ids == ("1", "2", "3")
    p = llm.complete(_prompt("profile_field:likes", previous=[("1", "old")], fact=[("2", "new")]))
    assert p.text == "old; new"
    assert llm.complete(_prompt("answer", memory=[("1", "x")])).text.endswith("x")
    assert llm.complete(_prompt("answer")).text == "I don't have that information."


def test_fake_llm_rejects_unknown_or_missing_task() -> None:
    with pytest.raises(ValueError):
        FakeLLM().complete(_prompt("bogus"))
    with pytest.raises(ValueError):
        FakeLLM().complete([Message("user", "hi")])


# ---- OpenAI-compatible client against a local stub server --------------------------


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []
    mode = "ok"

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"body": body, "auth": self.headers.get("Authorization")})
        if type(self).mode == "500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"echo: " + json.dumps(body).encode())
            return
        payload: dict[str, Any] = {"choices": [{"message": {"content": "hi"}}]}
        if type(self).mode == "bad":
            payload = {"nope": 1}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a: object) -> None:
        return


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.seen, _Handler.mode = [], "ok"
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_client_sends_chat_and_returns_prompt_ids(server: str) -> None:
    llm = OpenAICompatibleLLM("m1", base_url=server, api_key="k")
    msgs = [Message("system", "s"), Message("user", "u", ("ID1",))]
    out = llm.complete(msgs, temperature=0)
    assert out.text == "hi" and out.context_item_ids == ("ID1",) and out.model_id == "m1"
    sent = _Handler.seen[0]
    assert sent["auth"] == "Bearer k" and sent["body"]["temperature"] == 0
    assert sent["body"]["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    assert isinstance(llm, LLM)


def test_openai_client_errors_never_echo_the_prompt(server: str) -> None:
    llm = OpenAICompatibleLLM("m", base_url=server)
    _Handler.mode = "500"
    with pytest.raises(LLMError) as exc:
        llm.complete([Message("user", "SECRET-PROMPT")])
    assert "SECRET-PROMPT" not in str(exc.value) and "500" in str(exc.value)
    _Handler.mode = "bad"
    with pytest.raises(LLMError) as exc2:
        llm.complete([Message("user", "SECRET-PROMPT")])
    assert "SECRET-PROMPT" not in str(exc2.value)
    with pytest.raises(LLMError, match="unreachable"):
        OpenAICompatibleLLM("m", base_url="http://127.0.0.1:1/v1", timeout=1).complete([])


def test_openai_key_from_env(monkeypatch: pytest.MonkeyPatch, server: str) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "envkey")
    OpenAICompatibleLLM("m", base_url=server).complete([Message("user", "x")])
    assert _Handler.seen[-1]["auth"] == "Bearer envkey"


# ---- embedders ---------------------------------------------------------------------


def test_fake_embedder_is_deterministic_unit_and_word_sensitive() -> None:
    e = FakeEmbedder()
    a1, a2, b, empty = e.embed(["I live in Dhaka", "I live in Dhaka", "Dhaka is where I live", ""])
    assert isinstance(e, Embedder)
    assert np.array_equal(a1, a2) and a1.shape == (64,)
    assert float(np.linalg.norm(a1)) == pytest.approx(1.0, abs=1e-5)
    unrelated = e.embed(["quantum chromodynamics lecture"])[0]
    assert float(a1 @ b) > float(a1 @ unrelated)
    assert not empty.any()


def test_sentence_transformer_embedder_needs_extra() -> None:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"forgetsafe\[st\]"):
            SentenceTransformerEmbedder()
    else:  # pragma: no cover
        pytest.skip("sentence-transformers installed; would download a model")


def test_sentence_transformer_embedder_with_a_stand_in_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the wrapper without downloading a model by injecting a tiny stand-in."""
    import sys
    import types

    class _Model:
        def __init__(self, name: str) -> None:
            self.name = name

        def get_sentence_embedding_dimension(self) -> int:
            return 3

        def encode(self, texts: list[str], convert_to_numpy: bool = True) -> np.ndarray[Any, Any]:
            return np.array([[len(t), 1.0, 0.0] for t in texts])

    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = _Model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    emb = SentenceTransformerEmbedder("tiny")
    out = emb.embed(["ab", "abcd"])
    assert emb.dim == 3 and emb.model_id == "tiny" and isinstance(emb, Embedder)
    assert [v.dtype for v in out] == [np.float32, np.float32] and out[1][0] == 4.0


def test_json_mode_is_retried_without_when_the_server_rejects_it() -> None:
    from forgetsafe.pipeline.llm import JSON_MODE

    seen: list[dict[str, Any]] = []

    class Picky(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if "response_format" in body:
                self.send_response(400)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

        def log_message(self, *a: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), Picky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = OpenAICompatibleLLM("m", base_url=f"http://127.0.0.1:{srv.server_port}/v1")
        out = llm.complete([Message("user", "x")], **JSON_MODE)
        assert out.text == "{}"
        assert "response_format" in seen[0] and "response_format" not in seen[1]
    finally:
        srv.shutdown()
