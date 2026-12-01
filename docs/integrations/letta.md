# Letta integration

Module: `forgetsafe.integrations.letta`. Tested with `letta==0.16.8` (Python server package, needs Python >= 3.11) on
PostgreSQL 16.2 + pgvector (from the `pgserver` wheel), no network, no model.

Packaging note: the newest `letta` on PyPI (0.34.x) is a different product ("Letta Code", a terminal binary with no Python
package). The server library is `letta>=0.16,<0.17`. Its default install lacks `asyncpg`, `pgvector` and `pg8000`
(the `postgres` extra); the `psycopg2` extra needs a C build, so the tests install `asyncpg pgvector pg8000 psycopg2-binary`.

## What Letta stores (read in 0.16.8, queried in tests)

Letta 0.16 is PostgreSQL only (SQLite support is gone from `letta.server.db`). All of it is reached through
`letta.server.db.db_registry`.

| Data | Table | Notes |
| --- | --- | --- |
| messages (user, assistant, tool, compiled system prompt) | `messages` | `content`, `tool_calls`, `tool_returns`, `approvals` JSON. An assistant message that called `core_memory_append` holds the memory text in its arguments; the tool message holds the whole new block value. |
| in-context message list | `agents.message_ids` (JSON) | Pointer list; also `agents.system`. |
| core memory blocks | `block` (+ `blocks_agents`, `blocks_tags`) | Updated in place (`BlockManager.update_block_async`). |
| block history | `block_history` | Written only by `checkpoint_block_async`; **not** cleaned when a block is updated, only (FK cascade) when the block row is deleted. |
| compiled core memory | first `messages` row of the agent (system role) | `AgentManager.rebuild_system_prompt_async` rewrites it in place after every block change, so it holds a copy of every block value. |
| archival passages | `archival_passages` | text, `tags` JSON, `metadata_`, pgvector `embedding` (zero padded to 4096) in the same row; `passage_tags` is a second copy of the tags. File passages: `source_passages`. |
| archive vector mirror | Turbopuffer / Pinecone when `archives.vector_db_provider` is not `native` | Dual write; delete failures are swallowed unless `strict_mode=True`. |
| prompt copies | `provider_traces` (`request_json`, `response_json`), `provider_trace_metadata` | Full model request per call. |
| other free text | `runs`, `jobs`, `steps`, `conversations.summary`, `files_agents`, `file_contents`, `llm_batch_items`, ... | Not graph items. |

Memory tools (all in `LettaCoreToolExecutor.execute`, `services/tool_executor/core_tool_executor.py`):
`core_memory_append`, `core_memory_replace`, `archival_memory_insert`, `memory`, `memory_replace`, `memory_insert`,
`memory_rethink`, `memory_apply_patch`, `memory_str_replace`, `memory_str_insert`.

## What Letta's delete really does

* `PassageManager.delete_agent_passage_by_id_async` / `delete_agent_passages_async`: SQL `hard_delete` of the passage row
  (embedding goes with it). `passage_tags` rows are only removed by ORM cascade. Remote vector copy: deleted best effort,
  errors logged and **ignored** unless `strict_mode=True`.
* `BlockManager.delete_block_async`: deletes `blocks_agents`, `blocks_tags`, the block (history cascades). It does **not**
  rebuild the agents' compiled system prompt, which keeps the old block text.
* `BlockManager.update_block_async`: in place; leaves every `block_history` checkpoint holding the old value.
* `MessageManager.delete_messages_by_ids_async` / `delete_message_by_id_async`: SQL delete of the row. It leaves the id in
  `agents.message_ids` and the Turbopuffer copy when message embedding is on.
* No Letta API deletes `provider_traces` or the free-text tables above.
* PostgreSQL: any UPDATE/DELETE leaves the old row version until `VACUUM`; WAL, replicas and backups are out of reach.
  There is no `secure_delete` equivalent.

## How the integration works

Layer tested: Letta's real ORM, `MessageManager`, `BlockManager`, `PassageManager`, `AgentManager` and
`LettaCoreToolExecutor` against a real local PostgreSQL. Layer only read, not run: the agent loop (`letta_agent_v*`, needs
an LLM), the REST server, Turbopuffer/Pinecone, `memory_*` tools other than `core_memory_append`,
`archival_memory_insert` (executed in tests) and `core_memory_replace` (code read only).
`LocalLetta` creates the schema with `Base.metadata.create_all` (Letta's Alembic migrations are not shipped in the wheel)
and adds the `message_seq_id` default the migrations normally create.

`LettaForgetSafe.install()` wraps (and `uninstall()` restores): `LettaCoreToolExecutor.execute` (records which messages
triggered a memory tool), `MessageManager.create_many_messages_async` / `update_message_by_id_async`,
`BlockManager.update_block_async` / `create_or_update_block_async` / `batch_create_blocks_async` /
`checkpoint_block_async`, `PassageManager.create_agent_passage_async` / `create_agent_passages_async` /
`create_many_archival_passages_async` / `update_agent_passage_by_id_async`. Not wrapped: `bulk_update_block_values_async`,
source-file passage creation, direct SQL, other processes. `reconcile()` records such rows with **no lineage**; treat a
non-zero count as an alert, because forgetting a message cannot reach them.

Items (store keys are `<letta id>@<revision>`; revision is `updated_at` or `Block.version`, so an old revision is not
"retrievable" once Letta overwrote it):

| Letta row | ItemKind | Inputs | Context |
| --- | --- | --- | --- |
| user message | RAW_TURN | none | none |
| assistant message | RAW_TURN | the agent's latest user message | same |
| tool message | TOOL_OUTPUT | latest user message + block/passage versions written by the tool | same |
| block version | PROFILE | previous version + triggering message | triggering message (`context_mode`) |
| archival passage | FACT | triggering message | triggering message |
| passage embedding | EMBEDDING | the passage | the passage |
| compiled system prompt | CACHE_ENTRY | the agent's block versions + previous revision | none |
| block checkpoint | CACHE_ENTRY | the block version | none |

Stores registered on the `MemoryGraph`: `letta` (`LettaTextFacade`, the graph's text store: routes to
`LettaMessageStore`, `LettaBlockStore`, `LettaPassageStore`, plus a private SQLite store for the engine's own request
payloads), `letta_passages` (the pgvector column as a `VectorStore`, `search` uses `<=>`) and `letta_sweep`
(`LettaSweepStore`, scans the whole-row text of every other public table). The facade exists because ForgetSafe builds
content probes only from items in the graph's text store.

`LettaForgetSafe.forget(...)` / `forget_letta_ids(...)`: dry-run plan, purge `provider_traces` and
`provider_trace_metadata` of the affected agents (which prompts saw the item is unknowable, so the agent's rows all go),
then the engine with `LETTA_POLICY` (DELETE for every kind) which calls:

* messages: `MessageManager.delete_messages_by_ids_async(strict_mode=True)`, then SQL delete, then removal of the id from
  `agents.message_ids`. A system message is never deleted; Letta rebuilds it from the (already scrubbed) blocks.
* blocks: `BlockManager.update_block_async(value="")` (default `block_delete="reset"`, the agent keeps a working empty
  block) or `delete_block_async`; then SQL clearing of description/metadata/history pointer, deletion of all
  `block_history` rows of the block, and a forced prompt rebuild for every attached agent.
* passages: `delete_agent_passage_by_id_async(strict_mode=True)` then SQL delete from the passage table and
  `passage_tags`.
* compact step: `VACUUM FULL` of every touched table. Until it ran the delete is reported `physically_removed=False`.
After the engine, capture is re-enabled and the rows Letta rebuilt are re-recorded by `reconcile()`.
`resume(request_id)` finishes an interrupted request (capture stays paused).

## Lineage: captured vs not

* Captured with context lineage: memory edits made through the memory tools (context = the triggering message; with
  `context_mode="window"` also every message in `agents.message_ids`).
* Input-only: assistant/tool messages (inputs = latest user message), compiled system prompts, checkpoints.
* Not capturable: Letta builds prompts internally (system prompt template, compiled memory, summaries, the window sent
  to the model). With the default `"trigger"` mode a model that writes a memory because of an earlier message in its
  window, without the trigger message, is not linked to that earlier message. That gap is covered by content verification:
  every registered store plus the sweep is scanned for spans of the forgotten text, so a leftover is a trace and the
  certificate is FAILED instead of VERIFIED. `"window"` over-approximates: forgetting one message then deletes every
  memory written while it was in the window.
* Policy is DELETE for all kinds. Letta cannot rebuild a block or summary from clean inputs, so a block derived from a
  forgotten message is emptied (including its harmless content) and the agent re-learns it. Passages derived from other
  messages survive.
* The vector probes use `MemoryGraph.embedder`; use the model Letta embeds with, or the probes are not comparable.

## Known gaps and unsafe behaviour (surfaced, not hidden)

* Free-text tables other than the prompt-copy tables are only scanned: a leftover there is reported as a trace
  (certificate FAILED); the integration does not delete them.
* Remote vector mirrors (Turbopuffer/Pinecone, message mirror) cannot be inspected: reported UNVERIFIED in the
  certificate (tested by marking an archive `TPUF`; the real remote call was not run).
* WAL, replicas, base backups, the server log: not touched, not detected. Set up retention accordingly.
* The sweep reads every row of every table on each verification: slow on large databases; pass `sweep_tables=`.
* `reconcile()` touches the whole database, not one user.
* Unverified: behaviour with the real agent loop (only the tools it calls were run), multi-process servers, `memory_*`
  tools other than those listed as executed, Letta versions other than 0.16.8.
* Only the heap tables are vacuumed; I did not inspect the PostgreSQL data files for the secret after `VACUUM FULL`.

## Use

See `examples/letta_demo.py`. Create `LocalLetta` (or set `LETTA_PG_URI`) before anything imports `letta`, build
`LettaForgetSafe(bridge, actor, embedder=..., llm=...)`, call `install()`, run Letta through the same event loop as the
bridge (`LettaBridge(loop=...)` for an existing server loop), then `forget_letta_ids(agent_id, [message_id])`.
Tests: `pip install "letta==0.16.8" asyncpg pgvector pg8000 psycopg2-binary pgserver` on Python 3.11+, then
`pytest tests/test_integration_letta.py`.
