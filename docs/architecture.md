# Architecture

ForgetSafe is a library with an optional service layer. The library has five parts that mirror the life of a memory:
capture, store, derive, forget, verify.

```
                     ┌───────────────────────── your agent ─────────────────────────┐
                     │   add_turn / extract_facts / end_session / retrieve / answer │
                     └──────────────────────────────┬───────────────────────────────┘
                                                    │
                          ┌─────────────────────────▼──────────────────────────┐
                          │  MemoryGraph (pipeline)                            │
                          │  extractor · summarizer · profile · retrieval      │
                          │  every model call goes through PromptBuilder       │
                          │  and DerivationBuilder.complete                    │
                          └───────┬──────────────────────────────┬─────────────┘
              ids, hashes, edges  │                              │  content
                          ┌───────▼────────┐             ┌───────▼───────────────┐
                          │ Lineage graph  │             │ Stores                │
                          │ SQLite/Postgres│             │ text · vector         │
                          │ no content     │             │ (SQLite, numpy, FAISS,│
                          └───────▲────────┘             │ Chroma, Qdrant,       │
                                  │                      │ pgvector)             │
                          ┌───────┴──────────────────────┴───────────────────────┐
                          │  Forget engine: resolve → plan → execute → rederive  │
                          └───────────────────────────┬──────────────────────────┘
                                                      │
                          ┌───────────────────────────▼──────────────────────────┐
                          │  Verification: structural · content · behavioural    │
                          │  → signed DeletionCertificate                        │
                          └──────────────────────────────────────────────────────┘

   Optional: REST API (FastAPI) · CLI (Typer) · Docker · Mem0 / Letta / LangGraph adapters
```

## 1. Capture and lineage

The lineage graph (`forgetsafe.lineage`) is a SQLAlchemy 2 database, SQLite by default or PostgreSQL. It holds no content.

| Table | Holds |
|---|---|
| `items` | id, kind, tenant, user, session, origin, store and key, status, content hash |
| `derivations`, `derivation_inputs`, `derivation_context`, `derivation_outputs` | which operator produced which items from which inputs, and what else was visible |
| `subjects` | salted hashes of people, entities, topics and PII types |
| `tombstones`, `audit` | what was removed, when, for which request (no content) |
| `forget_requests`, `forget_steps`, `item_marks` | the persisted plan and its progress |
| `backups` | backups of a store with when they were taken and when they expire (see [Backups](backups.md)) |
| `certificates`, `secrets` | issued certificates, and the per-tenant keys and salts |

Three design rules keep it safe:

* **Hashes, not text.** Hashes use a per-tenant salt, so they cannot be compared across tenants.
* **Atomic capture.** `graph.derive(...)` is a context manager: inputs, context and outputs are committed together or not
  at all, and a commit-time guard refuses a derivation whose input was already forgotten.
* **Context is structural.** Prompts are built only through `PromptBuilder` and models are called only through
  `DerivationBuilder.complete`, so everything a model saw is recorded. A test fails if code calls a model any other way.

Closure over the graph uses a recursive query (100k items in about 0.3 s on SQLite). Each descendant is classified as
fully tainted, mixed or context only (see [Concepts](concepts.md)).

## 2. Stores

Stores implement one protocol (`put`, `get`, `delete`, `exists`, `scan_text`, `capabilities`, `pending_physical_delete`,
`residual_risk`, and `search` and `compact` for vectors). `delete` returns whether bytes are actually gone. Soft-deleting
stores report *pending* until compaction runs, and the certificate carries their residual risk. Details per backend are in
[Stores](stores.md).

## 3. The pipeline

`MemoryGraph` (`forgetsafe.pipeline`) is a reference memory implementation: turns become facts (with named-entity tags),
sessions become summaries, facts update a profile, and retrieval embeds, searches and caches. It uses any
OpenAI-compatible model through `OpenAICompatibleLLM` and any embedder. Model JSON is parsed tolerantly and retried before
it fails closed. If you already have a memory system, use an [integration](integrations/index.md) instead.

## 4. The forget engine

`forgetsafe.forget` runs a request in four stages. Every stage is persisted before it acts, so a crash resumes where it
stopped.

1. **Resolve.** A scope becomes seed items: by id, session, time range, subject, origin, whole user, natural language
   (with a confirmation step below a confidence threshold) or supersede. See [Scopes](scopes.md).
2. **Plan.** The closure of the seeds is classified and turned into ordered steps, under a `ForgetPolicy`:
   `REDACT → TOMBSTONE → DELETE → REDERIVE → REEMBED → COMPACT → REPLACE → FINALIZE`. A dry run returns the plan without
   touching anything and stores no content.
3. **Execute.** Reads stop first (tombstones), then each store deletes, mixed items are rederived from clean inputs with
   deterministic ids, new embeddings are written, and stores are compacted. A per-user lock keeps ingestion from writing
   new items from forgotten inputs while this runs.
4. **Report.** Removed hashes, per-store counts, pending items and rederived ids go into a report used by verification.

## 5. Verification and certificates

`forgetsafe.verify` builds probes from the texts about to be deleted. Probes live only in process memory and are
discarded after use.

| Check | What it does |
|---|---|
| Structural | no live item descends from a forgotten one; tombstones, store keys and counts agree with the plan |
| Content | scans every registered store for exact copies, distinctive spans and near-duplicate vectors; an embedding hit on a live known item counts only if its text shares wording or is a near copy |
| Behavioural | asks the agent questions about the forgotten facts and about facts that should remain; a model judges each answer, and a leak needs 2 of 3 verdicts. The judge prompt treats denials and corrections as not leaks |

The result is an Ed25519-signed `DeletionCertificate` with status `VERIFIED`, `VERIFIED_WITH_PENDING`, `FAILED` or
`INCOMPLETE`. A request that matched nothing, a model failure during probing, an unregistered store or a retained copy of
the forgotten wording can each only lower the status. `escalate` widens a failed request to what the checks traced and runs
it again. `recheck` re-reads the backup registry and reissues a pending certificate once backups expire. See [Certificates](certificate.md) and [Backups](backups.md).

## 6. Service layer

* **REST API** (FastAPI): per-tenant API keys, a token-bucket rate limit, a log filter that allows only metadata, and
  `/v1/signing-key` so anyone can verify a certificate.
* **CLI** (Typer): the same operations from a shell.
* **Docker Compose**: API, PostgreSQL with pgvector, and Qdrant.
* **Settings** come from `FORGETSAFE_*` environment variables; stores are per tenant.

## 7. Integrations

Adapters for Mem0, Letta and LangGraph route those systems' writes and deletes through capture and the engine, then
add the system's own residual risks to the certificate (for example Letta's PostgreSQL WAL). They live in
`forgetsafe.integrations` and need their own extras.

## Privacy invariants

* Content never enters the lineage graph, the audit log, application logs, exceptions or certificates.
* A deletion request never stores the text it deletes; only supersede keeps its replacement text, in the text store.
* Probes are never written to disk.
* Anything that cannot be proven lowers the certificate status instead of being omitted.
