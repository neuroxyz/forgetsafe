# ForgetBench: library delete API versus ForgetSafe

Same planted scenario per library, two arms on fresh state. `leak` and `trace`: yes is
bad (the secret is still retrievable or still in a persisted byte/row). `trace` covers
the exact string and its case-insensitive form in every file, row and vector payload
of every store the library uses, including write-ahead logs. `retention`: harmless
facts still retrievable.

| library | backend | arm | leak | trace exact | trace casefold | retention | certificate |
|---|---|---|---|---|---|---|---|
| mem0 2.2.1 | qdrant-sqlite | native | no | yes | yes | 1.00 | n/a |
| mem0 2.2.1 | qdrant-sqlite | wrapped | no | no | no | 1.00 | VERIFIED |
| langgraph 1.2.24 | sqlite | native | no | yes | yes | 1.00 | n/a |
| langgraph 1.2.24 | sqlite | wrapped | no | no | no | 1.00 | VERIFIED |
| langgraph 1.2.24 | memory | native | no | no | no | 1.00 | n/a |
| langgraph 1.2.24 | memory | wrapped | no | no | no | 1.00 | VERIFIED |
| letta 0.16.8 | postgres | native | no | yes | yes | 0.67 | n/a |
| letta 0.16.8 | postgres | wrapped | no | yes | yes | 0.67 | VERIFIED_WITH_PENDING |

## Where the secret remained

- mem0/qdrant-sqlite/native: file:history.db, rows:history.db:history, rows:history.db:messages
- mem0/qdrant-sqlite/wrapped: nowhere
- langgraph/sqlite/native: file:mem.db-wal
- langgraph/sqlite/wrapped: nowhere
- langgraph/memory/native: nowhere
- langgraph/memory/wrapped: nowhere
- letta/postgres/native: file:base/16384/16529, file:base/16384/17007, file:base/16384/17437, file:pg_wal/000000010000000000000001
- letta/postgres/wrapped: file:pg_wal/000000010000000000000001

## Not run

- every library ran
