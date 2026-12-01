# Integrations

ForgetSafe can sit on top of memory systems people already run. Each integration wraps the library's own add, update and
delete calls to record lineage, exposes every physical store the library really uses as an honest store adapter, and
provides a `forget` path that deletes through the library's API **and** through the underlying stores where the library's own
delete is soft or partial. Anything that remains shows up in the certificate.

| Integration | Tested with | Context lineage | Where the library's own delete falls short |
|---|---|---|---|
| [Mem0](mem0.md) | mem0ai 2.2.1, local Qdrant, SQLite history | input-only by default (prompt built internally) | history rows keep the deleted text; raw message buffer is untouched; entity collection after a restart |
| [Letta](letta.md) | letta 0.16.8 (PostgreSQL, Python 3.11+) | memory-tool edits, with the triggering message (or window) as context | block history, compiled system prompts, `agents.message_ids`, `provider_traces`, PostgreSQL WAL |
| [LangGraph](langgraph.md) | langgraph 1.2.24 (`InMemoryStore`, `SqliteStore`) | only what the caller declares with `track_context()` or `context=` | SQLite WAL, orphaned vector rows, TTL rows until swept |

Where a library builds its prompts internally, context lineage cannot be captured. Those integrations fall back to input-only
lineage plus stronger content verification, and delete rather than rebuild items they cannot rebuild faithfully. Each page says
exactly what was verified and what was only read from source.

`benchmarks/integrations_bench.py` compares each library's native delete against the wrapped delete; see the
[benchmark](../benchmarks.md) page.
