# Stores and their deletion guarantees

Each store implements the same protocol and reports deletion honestly: `physically_removed` is
`True` only when the bytes are gone as far as the store's own API can tell. A store that deletes
lazily returns `False` and lists the key as pending until `compact()` has run. The descriptions below
come from inspecting the files and tables of real instances after a delete, not from documentation.

| Store | After `delete` | `compact()` | Residual risk |
|---|---|---|---|
| SQLite text store | physical (`secure_delete` zeroes freed pages) | not needed | backups and filesystem snapshots |
| numpy vector store | physical (file rewritten atomically) | not needed | backups |
| FAISS, `mode="flat"` | physical (`remove_ids` compacts the arrays) | not needed | backups |
| FAISS, `mode="hnsw"` | **pending**: `remove_ids` is unsupported, the vector stays in the in-memory graph | rebuilds the graph from live vectors | backups |
| Chroma (local) | **pending**: the document stays in the `embeddings_queue` write-ahead table | rebuild the collection, then `chroma vacuum` | backups |
| Chroma (server) | **pending** | rebuild only; the operator must run `chroma vacuum` | server log until vacuumed |
| Qdrant | **pending**: payload stays in segment storage and the WAL; the vacuum optimizer did not remove it | copy live points into a new collection, switch an alias, drop the old one | backups |
| pgvector (PostgreSQL) | **pending**: the row stays in the heap and HNSW index until vacuumed | `VACUUM FULL`, `REINDEX`, `CHECKPOINT` | WAL segments until recycled or archived; replicas |

`has_backups` can be declared per store (`SqliteTextStore(has_backups=True)`), and
`verify(..., backup_expiry={"sqlite": "2027-01-15"})` puts the expiry date in the certificate.

## What the executor does with these results

* A deleted item whose store reports `physically_removed=False` is **pending** until the store's
  compaction step has run and the store reports nothing outstanding.
* Compaction is a persisted step; `compact()` always rebuilds (it is idempotent), because pending-key
  tracking inside an adapter is in memory and would not survive a restart.
* A store that was never registered (`mg.register_store(...)`) cannot be deleted from or searched.
  The certificate says removal cannot be guaranteed and the status is `INCOMPLETE`, never `VERIFIED`.
* The special store name `ephemeral` marks items that never had stored content (answer audit
  records); deleting them touches the graph only.

## Writing your own adapter

Implement `put`, `get`, `delete` (returning `DeleteResult`), `exists`, `scan_text`,
`pending_physical_delete`, `residual_risk` and `capabilities`; vector stores add `search` and
`compact`. `scan_text` matters: content verification calls it on every registered store to look for
leftovers. See `forgetsafe.stores.base` and the conformance suite in `tests/test_stores_conformance.py`.
