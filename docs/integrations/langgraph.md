# LangGraph long-term memory

`forgetsafe.integrations.langgraph.ForgetSafeStore` wraps any `langgraph.store.base.BaseStore`
(`InMemoryStore`, `SqliteStore`, `PostgresStore`, or your own) and gives it lineage and
verified deletion.

Tested with `langgraph` 1.2.24 (`langgraph-checkpoint` 4.3.2), `langgraph-checkpoint-sqlite`
3.1.3, `langgraph-checkpoint-postgres` 3.2.1 (code read; no PostgreSQL server was available).
Install with `pip install "forgetsafe[langgraph]"`.

```python
store = ForgetSafeStore(InMemoryStore(index={...}), tenant_id="acme", graph_db_url="sqlite:///lineage.db")
store.put(("memories", "alice", "notes"), "k", {"text": "..."})
with store.track_context():                       # what the agent reads here is "in context"
    hits = store.search(("memories", "alice", "notes"), query="...")
    store.put(("memories", "alice", "summary"), "s", {"text": "..."})
store.forget_namespace(("memories", "alice"), requested_by="alice")   # one certificate per user
```

Use the wrapper wherever the agent uses its store (`graph.compile(store=store)`). It
implements `batch`/`abatch`, so `get/search/put/delete/list_namespaces` and their `a...`
variants all go through it.

## Where the inner stores keep data

| Store | Items | Vectors (`index=` set) | What its delete really does |
|---|---|---|---|
| `InMemoryStore` | `_data[namespace][key] -> Item` | `_vectors[namespace][key][field_path]` | `put(value=None)` pops both. `defaultdict` keeps an empty namespace entry (its labels, often user ids, stay listed by `list_namespaces`). **`put` over an existing key never clears vector paths the new value lacks**: the old text's embedding stays and keeps influencing search. No TTL support. |
| `SqliteStore` | table `store(prefix, key, value, created_at, updated_at, expires_at, ttl_minutes)` | table `store_vectors(prefix, key, field_name, embedding)` | `DELETE FROM store`. The foreign key `ON DELETE CASCADE` is declared but **the store never enables `PRAGMA foreign_keys`, so the vector rows stay behind** (verified). No `secure_delete`, no vacuum; in WAL mode old page images stay in the `-wal` file. TTL: expired rows stay stored **and are still returned by `get`/`search`** until `sweep_ttl()` runs; reads refresh `expires_at` when `refresh_on_read`. No soft delete or history table. |
| `PostgresStore` | table `store` (jsonb value, `expires_at`, `ttl_minutes`) | table `store_vectors` (pgvector) | `DELETE`; cascade works. Dead row versions remain in heap, indexes and WAL until vacuum; replicas and backups are untouched. Same TTL behaviour (sweep deletes expired rows). |
| other `BaseStore` | unknown | unknown | only the public API is visible |

## What ForgetSafe registers

Two adapters, always registered on `store.memory` (a `MemoryGraph`):

* `langgraph` (`LangGraphItemStore`, a text store): the items. Its `scan_text` walks every
  stored item through `BaseStore.search` and exposes the *text view* of the value (all string
  leaves, keys sorted, joined by newlines; field names are left out so an indexed field looks
  exactly like what was embedded). Store key = lineage item id; the key is "present" only while
  the stored value still hashes to that item's `content_hash`, so forgetting an overwritten old
  version never deletes its successor.
* `langgraph_vectors` (`LangGraphVectorStore`, a vector store): the index. Key = id of the
  `embedding` item recorded at write time. `search` is cosine over every stored vector (best
  field path per item). Vectors that no embedding item accounts for (left by direct deletes on
  the inner store) show up under `orphan:` keys, so verification flags them instead of missing them.

Physical access is chosen by store type (`InMemoryBackend`, `SqliteBackend`, `PostgresBackend`,
else the opaque generic backend):

* Deletes go through `BaseStore.delete` **and** the physical tables: vectors are removed
  explicitly (SQLite does not cascade), empty in-memory namespaces are pruned.
* `SqliteBackend` turns on `secure_delete`; a delete counts as physical in rollback-journal mode.
  In WAL mode it is reported as *not yet physical* until `compact()` ran `wal_checkpoint(TRUNCATE)`
  (the engine runs it because `requires_compaction` is true). Compaction also removes orphaned
  vector rows. `residual_risk()` reports expired-but-unswept rows and orphaned vectors.
* `PostgresBackend` needs the autocommit psycopg connection (`postgres_connection=`, or the
  store's own `conn` if it is a plain connection). Deletes are never reported physical before a
  successful `VACUUM FULL store, store_vectors`; replicas and backups are listed as residual risk.
  **This backend is covered only by a fake-connection test; it has not run against a server.**
* Any other store (including `AsyncSqliteStore` / `AsyncPostgresStore`, which have no sync
  connection to reach) gets the generic backend: deletes use `BaseStore.delete` only, are
  reported as not physically removed, and the certificate is `VERIFIED_WITH_PENDING` at best.
  For async-only stores call forgetting from a worker thread (`aforget_namespace` does).

## Lineage: what is full context lineage and what is input-only

LangGraph never tells a store what the caller read before a write. Therefore:

| Write | Lineage |
|---|---|
| `put` inside `with store.track_context():` (everything the wrapper returned by `get`/`search` in the block, sync or async, nested blocks share) | **full**: reads become context edges |
| `put(..., context=[items])` | **full** for exactly the items you pass |
| `put(..., inputs=[items])` | input edges (intended sources); pass both when relevant |
| `put` with none of the above | **no lineage**: the item is recorded as a source only. `store.lineage_gaps()` counts these, and reads of values the graph does not know |
| writes made straight on the inner store | not seen until `adopt()` records them as import items |
| anything the agent derived from a read that bypassed the wrapper (cached state, prompt history, checkpointer state) | not captured |

Declared items are `Item` objects returned by the store (this exact version is resolved by
content hash), lineage ids, or `MemoryItem`s. Declaring an item the graph does not know raises
`UntrackedItemError`; declaring a forgotten item raises `ForgottenInputError`. The embedding of
each indexed write is recorded as an `embedding` item derived from it. LangGraph checkpoints
(thread state) are a different store and are **not** covered.

Derived writes get kind `SUMMARY` and operator `custom`, so ForgetSafe **deletes** them when any
ancestor is forgotten: it cannot rebuild them (it only rebuilds `extract_facts`, `summarize`,
`update_profile` made by its own pipeline). Re-create them from clean reads afterwards; inside
`track_context()` the new write cannot depend on forgotten items, and a stale `Item` read before
the forget is refused. Plain writes default to kind `DOCUMENT`.

Per-user safety: items are owned by `user_of(namespace)` (default: second namespace label, the
LangGraph convention `("memories", user_id, ...)`). Writes take ForgetSafe's per-user guard, so
a forget in progress blocks or refuses them. In `abatch` that guard is a threading lock taken on
the event-loop thread: while a forget runs in another thread a write waits up to `lock_timeout`
and then fails with `ForgetInProgress`.

## Forgetting

* `store.forget_namespace(prefix, requested_by=..., user_id=None, dry_run=False)` forgets every
  item under the prefix (including items the agent already deleted or that expired, because
  what was derived from them must go too), adopting untracked values first. One request and one
  certificate per user under the prefix. `store.namespace_scope(prefix, user_id=...)` returns an
  `ItemScope` to use with `forget(store.memory, ForgetRequest(...))` directly.
* Natural-language, subject, supersede and session scopes need ForgetSafe's own pipeline and are
  not provided; the item text store is read-only (`put` raises).

## Verification and known gaps

* Content verification scans the text view of every stored item and searches the vector index
  with probes embedded by the inner store's own embedding function. Probes are only built for
  items readable at forget time: a value the agent deleted earlier cannot be probed and the
  certificate is `INCOMPLETE` (it says so).
* Without `llm=` there are no entity probes (phrases, numbers, e-mails, phones and exact copies
  only); items of kind `FACT`/`RAW_TURN` need an LLM.
* Derived `SUMMARY` items are probed only when they are seeds (joins inside derived text match
  retained look-alikes by fuzzy search).
* Multi-field values are indexed per field but probed as one joined text, so near-duplicate
  vector detection is strongest for single-field values; the structural check (vectors gone) and
  physical deletion still apply.
* The in-memory store cannot erase process memory: objects returned earlier by `get`/`search`
  stay alive while the caller holds them.
* The lineage graph stores `(namespace, key)` in `origin_ref` as identifiers; keep user ids out of
  namespaces if they are sensitive, or hash them in `user_of` and the namespaces you write.
* Backups, snapshots, replicas, `-wal`/`-journal` copies made elsewhere are out of reach.
  `has_backups=True` makes certificates say so.
