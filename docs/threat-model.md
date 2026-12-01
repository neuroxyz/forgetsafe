# Threat model

What ForgetSafe protects against, what it does not, and what it tells you about the difference.

## Assets and goals

The asset is user content held in agent memory: raw conversation turns, tool outputs, documents, and everything
derived from them. The goal is that, after a deletion request, none of it can be retrieved, reproduced or inferred
from the memory system, and that the system can *show* this.

## What it protects against

| Risk | How |
|---|---|
| Raw text deleted but derived data remains (facts, summaries, profiles, embeddings, caches) | the closure over input **and** context edges, rebuild of mixed items, deletion of the rest |
| A summary or fact that only *saw* forgotten text in its prompt | context lineage records every prompt item, so those outputs are rebuilt without it |
| Deleting from the application store but not from the vector index | every registered store is deleted from and then scanned; vector stores report soft deletes honestly and compact |
| Crash halfway through a deletion | persisted steps, idempotent effects, `resume()`; writers for that user are refused until it finishes |
| A new derivation racing with a deletion | per-user lock plus a commit-time check inside the database transaction |
| Logs, audit records, certificates or errors leaking what was forgotten | those carry only ids, counts and salted hashes; reasons are a closed set; request text is never persisted; the REST log filter drops every field not on an allow-list |
| A certificate that overclaims | conservative status; `INCOMPLETE` for anything unproven; signed so it cannot be edited afterwards |
| Poisoned memory (a planted instruction in a tool output or web page) | `OriginScope` removes the source and everything derived from it |
| Cross-tenant disclosure | per-tenant salts, per-tenant stores in the server, API keys bound to one tenant, tenant checks on every lookup |

## What it does not protect against

* **Backups, snapshots and replicas.** ForgetSafe cannot reach them. Stores can declare `has_backups`, and the
  certificate says they were not touched (and their expiry date, if you supply it).
* **Provider-side logs of hosted model APIs.** If a prompt containing the content was sent to a hosted model, the
  provider's retention is outside ForgetSafe. Use endpoints with zero-retention terms, or self-hosted models, where this matters.
* **Filesystem remnants.** Freed blocks and unlinked files can hold bytes after any store deletes them. SQLite's
  `secure_delete` and the rebuild-then-drop approach shrink this; full-disk encryption and secure erase do the rest.
* **Model weights.** Memory is not training. Content that has already been used to fine-tune a model is not removed by this
  library (see the roadmap for planned work on shard-level exact deletion).
* **Copies that left the system.** Exports, screenshots, downstream databases, and answers the user already received.
* **Information the user keeps stating.** If the same wording stands in items outside the request, ForgetSafe will not
  delete them on its own; it reports them (`INCOMPLETE`) so a person can widen the request.
* **Inference from what remains.** Statistically related facts that were not forgotten may allow inference of the forgotten one.
* **Integrations that cannot capture context lineage** (the library builds its prompts internally). They fall back to input-only
  lineage and stronger content verification and delete rather than rebuild; see each integration page.
* **A compromised host.** An attacker with access to the process, the signing key or the database can forge or alter anything.

## Trust boundaries

* The lineage database holds salted hashes of content and of subject values. Anyone with the salt and a guess can confirm the
  guess; keep salts (`FORGETSAFE_SALT_<tenant>` or `FORGETSAFE_MASTER_SALT`) in a secret store, not next to the data.
* The signing key should come from the environment. A certificate proves what ForgetSafe observed, not that an operator did
  not tamper with the host afterwards.
* Verification probes are derived from forgotten content, so they exist only in process memory while verification runs.

## Residual risks reported by the stores

Each store states what it cannot confirm (`residual_risk()`), for example PostgreSQL's write-ahead log or a remote Chroma
server's log. These surface in the certificate as `VERIFIED_WITH_PENDING`, never as success.
