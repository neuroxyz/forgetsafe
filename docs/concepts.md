# Concepts

ForgetSafe records where every piece of agent memory came from, so a deletion can follow
the data instead of stopping at the first row.

## Items

A **memory item** is one unit of stored memory, described without its content. The lineage
graph stores only ids, kinds, timestamps and salted hashes; the content itself lives in
the physical stores (a text store, a vector store, ...).

| Kind | What it is |
|---|---|
| `raw_turn`, `tool_output`, `document` | material that entered the system |
| `fact` | a statement extracted from a source |
| `summary` | a session or rolling summary |
| `profile` | one field of the user profile (preferences, relationships, facts) |
| `embedding`, `index_entry` | the vector, and its entry in a search index |
| `cache_entry` | a cached retrieval result |
| `export` | an answer shown to the user, kept as an audit record only |

Every item has a tenant, a user, an optional session, an origin (`user`, `assistant`,
`tool`, `import`, plus an `origin_ref` such as a URL or tool name), the store and key that
hold its content, and a status: `live`, `tombstoned`, `rederived` or `pending_external`.

Subject tags (person, entity, topic, PII type) are attached as **salted hashes** so the graph
can answer "what is about my ex?" without storing the name. Hashes use a per-tenant salt and
are not comparable across tenants.

## Derivations and context lineage

A **derivation** records how output items were produced: the operator (`extract_facts`,
`summarize`, `update_profile`, `embed`, `index`, `cache`, `custom`), its version, the model,
and two sets of edges:

* `input_item_ids`: the intended sources.
* `context_item_ids`: **everything that was visible to the operator**, such as every item in a
  prompt, even if it was never meant as a source.

The difference matters. A session summary written while the user's profile was injected into
the prompt has the profile in its *context*. If a fact in that profile is forgotten, the
summary may still repeat it. Deleting along input edges alone misses this; ForgetSafe follows
both. Capturing context is structural: prompts are built only through `PromptBuilder`, and
models are called only through `DerivationBuilder.complete`, which records every item in the
prompt. A test fails if any code calls a model another way.

## Closure and classification

Given a forget set, ForgetSafe computes the closure (everything reachable through input and
context edges, using a recursive query; 100k items take about 0.3 s on SQLite) and classifies each
descendant:

* **fully tainted**: no clean input remains, so nothing legitimate can be rebuilt. Delete it.
* **mixed**: some inputs are forgotten and some are clean. Rebuild it from the clean ones.
* **context only**: forgotten items were in the prompt but not a source. Rebuild it without them.

Contamination propagates: something derived from a mixed item is itself affected until that
item is rebuilt, so classification runs in topological order.

## Rederivation

Mixed and context-only items are rebuilt by re-running the original operator with the recorded
operator version and parameters, using only clean inputs and a context that excludes the forget
set. If the version is no longer available the current one is used and the change is recorded.
If no clean input remains, the item is deleted instead. Embeddings, index entries and caches of
anything deleted or rebuilt are deleted, and rebuilt items are re-embedded.

Policy is configurable per item kind (`rederive`, `delete`, `keep_and_flag`). The defaults rebuild
facts, summaries and profiles and delete everything else.

## The execution protocol

1. **Plan** (dry run by default): closure, classification, actions, cost estimate and the stores
   touched with their capabilities. The plan shows ids and kinds, never content.
2. **Write-ahead**: the plan and the status of every step are persisted before any store is touched.
3. **Tombstone** in the graph first, so retrieval and profile reads stop returning the items
   immediately.
4. **Delete** from the stores, **rederive** in topological order, **re-embed**, **compact** stores
   that need it, **finalize** (one audit record per request, never content).
5. **Verify** and issue a [certificate](certificate.md).

Every step is idempotent and every effect is safe to repeat, so `resume()` continues an interrupted
request from its last completed step. While a request runs, writers for that user wait on a
per-user lock and, as a second line of defence, the commit of any derivation that uses a forgotten
item or belongs to a user with a running request is rejected inside the same database transaction.
