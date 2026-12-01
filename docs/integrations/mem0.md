# Mem0 integration

`forgetsafe.integrations.mem0.ForgetSafeMem0` wraps a `mem0.Memory` (package `mem0ai`).
Tested with **mem0ai 2.2.1** and qdrant-client 1.20.0, Python 3.10. `AsyncMemory` is not wrapped.

```python
from mem0 import Memory
from forgetsafe.integrations.mem0 import ForgetSafeMem0
from forgetsafe.forget.resolve import ItemScope

fs = ForgetSafeMem0(Memory(config), tenant_id="acme", graph_db_url="sqlite:///lineage.db")
out = fs.add("I adore Zebramark the pet.", user_id="ann", run_id="s1")
cert = fs.forget(ItemScope(ids=out["forgetsafe"]["raw_item_ids"]), user_id="ann").certificate
```

`add`, `update`, `delete`, `delete_all`, `reset` and `forget` are ForgetSafe-aware; everything else
(`search`, `get`, `get_all`, `history`) is passed through to `Memory`. Run offline with
`build_offline_memory(path)` (fake model and embedder, local Qdrant); `examples/mem0_demo.py` shows it.
Set `MEM0_TELEMETRY=False` before importing mem0, otherwise mem0 sends analytics.

## What Mem0 stores, and where

| Store | Content | ForgetSafe adapter |
|---|---|---|
| Vector store collection `mem0` (default provider Qdrant; `QdrantConfig` default path `/tmp/qdrant`) | one point per memory: vector + payload (`data` = memory text, `text_lemmatized`, `hash`, ids, metadata) | `mem0_memories` (text) and `mem0_vectors` (vector) |
| Vector store collection `mem0_entities` (created lazily) | entity text (e.g. a name) + `linked_memory_ids` | `mem0_entities` (scanned, cleaned) |
| SQLite `history` table (`history_db_path`, default `~/.mem0/history.db`) | one row per ADD/UPDATE/DELETE with `old_memory` and `new_memory` text | `mem0_history` |
| SQLite `messages` table (same file) | the last 10 raw messages per session scope (`user_id=..&run_id=..`) | `mem0_messages` |
| Graph store | none: this version has no graph memory | see "Graph memory" |

Derived data: memories (and their payload text, lemmatized text) are derived from messages by the extraction
model; vectors and entity records are derived from memories.

## What Mem0's own deletes really do (observed on 2.2.1)

* `Memory.delete(id)`: deletes the vector point. It then **writes a new history row with `old_memory` = the deleted
  text**, and no history row is ever removed. Entity links are cleaned **only if the entity collection was already opened in
  this process**; after a restart the entity text stays. The source messages in the `messages` buffer are untouched
  (and are fed to later extraction prompts).
* `Memory.delete_all(...)`: loops `delete`, so the same applies; messages and history survive.
* `Memory.reset()`: drops both SQLite tables (freed bytes survive unless SQLite was built with `secure_delete`; Ubuntu's is),
  deletes and recreates the vector collection, resets the entity collection **only if opened in this process**.
  A fresh process leaves the entity text on disk (verified).
* `Memory.update(id, text)`: overwrites the point; the previous text stays in `history` (`old_memory`, and the earlier
  `new_memory`). Entity links of the old text are removed only under the same process condition.
* Physical removal in Qdrant local mode: points live in a pickled SQLite file (`storage.sqlite`). Deletion is physical only
  if SQLite zeroes freed pages; ForgetSafe rebuilds the file (`VACUUM`, `secure_delete=ON`) and byte-scans it. For a Qdrant
  server or any other provider, deletes are not inspectable: the certificate reports them as not proven physical.

## What ForgetSafe does

* `add`: per call, records `RAW_TURN` items for the messages (key = the `messages` row when Mem0 buffered it), `FACT`
  items for the extracted memories (input = the messages), an `EMBEDDING` + `INDEX_ENTRY` per memory and a `CACHE_ENTRY` per
  history row. The embedding item's id is the Mem0 uuid re-encoded as an item id, so vector hits resolve to graph items.
  Lineage is written after Mem0 succeeds; if recording fails the new memories are purged again. A forget in progress
  for the same owner blocks `add` before Mem0 is called.
* Owner mapping: `user_id`, else `agent:<id>`, else `run:<id>`; `run_id` is the session id.
* `forget(scope, user_id=...)`: deletes through `Memory.delete`, then removes the leftover history rows (including the new
  DELETE row), unlinks entity records (even after a restart), deletes the vector directly if Mem0 left it, deletes buffered
  messages, rebuilds the SQLite files and byte-scans the Qdrant files. All stores are registered, so content verification
  scans memory payloads, history, messages and entities, and searches vectors.
* `delete(id)` forgets the memory and its derivatives. The raw source message normally still carries the same words, so
  verification reports it (status FAILED, trace in `mem0_messages`) until you pass `include_sources=True` or escalate;
  `include_sources` also removes the other memories extracted from those messages.
* `delete_all(user_id=...)` is account erasure (messages, memories, vectors, history). With `agent_id`/`run_id` it forgets
  the matching memories and their derivatives.
* `update(..., scrub_history=True)` erases the superseded text from the history rows; without it, it stays.
* `reset()` forgets every known owner, then resets Mem0 and the entity collection regardless of process state.
* `adopt_existing(...)` (called by `forget`/`delete`) records memories created before the wrapper existed.

## Lineage limits

Mem0 builds the extraction prompt internally (ADDITIVE_EXTRACTION_PROMPT with the top-10 similar memories, the last
buffered messages and the new messages), so the wrapper cannot rebuild a memory from clean inputs. Therefore:

* default: **input-only lineage** (memory <- messages of that `add`), policy **DELETE** for facts, summaries and profiles
  (never REDERIVE), and stronger content verification (spans and embeddings of what was forgotten are searched in every
  store). Paraphrases that share no span and are not near in embedding space cannot be detected.
* `capture_prompt_context=True` hooks `vector_store.search` and `db.get_last_messages` during `add` and records the memories
  and messages the model was shown as context. Forgetting any of them then also deletes memories extracted while it was
  visible. This over-deletes (and verification then flags the independent source messages of those memories).
* The text passed to `update` is not recorded as a separate raw item. Supersede scopes are rejected; use `update`.

## Known gaps reported rather than hidden

* Memories whose text Mem0 already deleted before ForgetSafe ran cannot be probed: certificate INCOMPLETE.
* Untracked rows (messages or history of data created without the wrapper) are found by scanning, not by lineage: FAILED
  with a trace until escalated.
* Non-Qdrant or remote vector stores: `physically_removed=False`, certificate VERIFIED_WITH_PENDING.
* Backups, snapshots, filesystem free space are out of scope.

## Graph memory

mem0ai 2.2.1 has no graph memory. Older releases (`enable_graph`, Neo4j/Memgraph/Kuzu) kept relations in an external
service, which cannot be exercised here. If `memory.enable_graph` or `memory.graph` is present the wrapper adds one item in
an unregistered store `mem0_graph` per `add`, so every certificate is INCOMPLETE ("cannot verify") instead of claiming success.
This was tested only with a stub attribute, not a real graph store.
