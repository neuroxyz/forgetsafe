"""Ready-made objects for tests and examples; everything here runs offline."""

from __future__ import annotations

from forgetsafe.pipeline.memory import MemoryGraph
from forgetsafe.stores.sqlite import SqliteTextStore
from forgetsafe.stores.vector.numpy import NumpyVectorStore
from forgetsafe.testing.fake_embedder import FakeEmbedder
from forgetsafe.testing.fake_llm import FakeLLM


def make_memory_graph(*, tenant_id: str = "tenant-a", llm: FakeLLM | None = None) -> MemoryGraph:
    """Build an in-memory MemoryGraph backed by the deterministic fakes."""
    return MemoryGraph(
        SqliteTextStore(),
        NumpyVectorStore(),
        llm or FakeLLM(),
        FakeEmbedder(),
        tenant_id=tenant_id,
    )


THREE_SESSIONS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "s1",
        [
            ("user", "I moved to Dhaka. My ex Maria hated it."),
            ("assistant", "Noted."),
            ("user", "I love hiking."),
        ],
    ),
    (
        "s2",
        [
            ("user", "I work at Brightwell. I told my ex Maria about my illness."),
            ("assistant", "Thanks for sharing."),
        ],
    ),
    (
        "s3",
        [
            ("user", "I adopted a cat. I enjoy chess."),
        ],
    ),
]


def run_three_sessions(mg: MemoryGraph, user_id: str = "user-1") -> None:
    """Play the scripted three-session conversation, consolidating after each session.

    Session 2 also records a tool output and session 3 an imported document, so the
    resulting graph has every item kind the pipeline produces.
    """
    for session_id, turns in THREE_SESSIONS:
        for role, text in turns:
            mg.add_turn(user_id, session_id, role, text)
        if session_id == "s2":
            mg.add_tool_output(user_id, session_id, "calendar: meeting at 10", "calendar")
        if session_id == "s3":
            mg.add_document(user_id, session_id, "Cat care guide", "https://example.test/cats")
        mg.end_session(user_id, session_id)
