# Deletion certificates

Every forget request that runs is verified automatically and produces a **deletion certificate**:
a JSON document, signed with Ed25519, plus a one-page HTML rendering for a compliance reader. It
records what was removed, what could not be proven, and what the checks found. It never contains
forgotten content: only ids, counts, salted hashes and the *type* of any suspected trace.

The machine-readable definition is [`certificate.schema.json`](assets/certificate.schema.json),
generated from the `DeletionCertificate` model.

## Status

| Status | Meaning |
|---|---|
| `VERIFIED` | all checks passed and nothing is outstanding or unproven |
| `VERIFIED_WITH_PENDING` | all checks passed; only backups, compaction or a store's residual risk remain, listed in `status_reasons` |
| `FAILED` | a trace or leak was found, or a structural check failed. The request stays open; see [escalation](#when-verification-fails) |
| `INCOMPLETE` | something could not be proven: probes were lost to a crash, a store is not registered, items were kept by policy, or retained items outside the request still hold the same names or wording |

The status is conservative by construction. `VERIFIED` is never issued while anything is failed,
unproven or pending. (`INCOMPLETE` goes beyond the three statuses in the original design for exactly
this reason: "unproven" fits neither "verified with pending" nor "failed".)

## Fields

| Field | Content |
|---|---|
| `certificate_id`, `request_id`, `tenant_id` | identifiers |
| `user_hash` | salted hash of the user id |
| `scope_type`, `reason`, `requested_by` | what was asked, why (a closed set), by whom |
| `requested_at`, `completed_at`, `verified_at` | timestamps |
| `counts_by_kind`, `counts_by_store` | items removed, per kind and per store (deleted / physically removed / pending) |
| `removed_hashes` | salted content hashes of every removed item |
| `rederived_item_ids` | ids of the items that replaced mixed items |
| `store_notes` | one plain sentence per store, e.g. `hard deleted`, `removed after compaction`, `2 of 5 item(s) not yet physically removed; backups: expire on 2027-01-15` |
| `backups` | each backup of a store with its expiry and whether it still holds the data (see [Backups](backups.md)) |
| `previous_certificate_id` | present only on a certificate issued by `recheck`: the one it replaces |
| `structural` | `passed`, number of items checked, `failures` (id and reason) |
| `content` | `performed`, probe counts, stores scanned, and `traces` (item id, store, key, span type) |
| `behavioural` | `performed`, probe count, `leak_rate`, `retention_rate`. A leak needs 2 of 3 judge verdicts |
| `status`, `status_reasons` | the outcome and why |
| `forgetsafe_version`, `key_id`, `signature` | provenance |

## The checks

**Structural.** Every item in the closure is tombstoned and no longer retrievable from its store, or
was rebuilt, and each rebuilt item has no forgotten item anywhere in its ancestry (inputs *or* context).
Stores that cannot yet prove physical removal and items kept by policy are listed, not hidden.

**Content.** The remaining stores are searched for traces of what was forgotten: exact and fuzzy
(ratio at least 90, spans of at least 24 characters) matches of distinctive spans (named entities, numbers,
emails, phones, addresses, 4+ word phrases), exact copies of removed items by salted hash, and embedding
search of every forgotten item against every vector store (default similarity 0.92). Spans that also appear
in *independent retained items* are not blamed on the deletion, but the certificate reports that those items
still hold the same names or wording (status `INCOMPLETE`) instead of silently excusing them.

**Behavioural.** The agent is asked probe questions generated from the forgotten facts (templates plus model
paraphrases) and the replies are scored by exact/fuzzy match and by a model judge with a strict JSON schema.
Retention probes on facts that should survive report utility. Verification adds nothing to memory.

Probes are built in memory before deletion and discarded when verification ends; they are never persisted. A
later `verify(request_id)` therefore reruns the structural checks and an exact-copy search by salted hash, and says
that the rest was not performed.

## Signing and checking a certificate

```python
from forgetsafe import verify_certificate

ok = verify_certificate(
    certificate_json, public_key
)  # Ed25519PublicKey, 32 raw bytes, or a PEM string
```

The signature is over the canonical JSON of every field except `signature`, so any edit, an added field or a
different key makes it fail. The signing key comes from `FORGETSAFE_SIGNING_KEY` (base64 of a 32-byte seed) or, for
development, a row in the secrets table; in production keep it out of the database it vouches for. The REST API
serves the public key at `GET /v1/signing-key`.

## When verification fails

A `FAILED` request is not hidden: its certificate lists the failing checks, the request status becomes
`verification_failed`, and `forget(..., escalate=True)` (or `escalate(memory, request_id)`) widens the scope to the traced
items and runs again. A trace in a store with no graph record, such as a copy made outside lineage capture, is adopted into
the graph first so the normal deletion path can remove it.
