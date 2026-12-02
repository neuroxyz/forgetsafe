# Introduction

## The problem

An agent's memory is not a table of records. It is a chain of derived artefacts:

```
turn ──► fact ──► profile line
  │        └────► embedding ──► vector index ──► retrieval cache
  └──► session summary ──► embedding
```

When a user says "forget that I told you about my diagnosis", deleting the turn removes one link. The fact, the summary,
the profile entry, the embeddings and the cached retrieval results still carry the diagnosis, and the agent can still
answer questions about it. Memory frameworks delete the record you name; they do not know what was built from it.

## What ForgetSafe does

ForgetSafe adds three things around an existing memory pipeline.

1. **Lineage.** Every item, and every derivation that produced it, is recorded as ids and salted hashes. Two kinds of
   edge are kept: *input* edges (the item was computed from these) and *context* edges (these were merely visible to the
   model when it produced the item).
2. **A forget engine.** A request is resolved to seed items, the closure of everything derived from them is computed and
   classified, and each item is deleted, tombstoned or rebuilt. Summaries and profiles that mixed forgotten and clean
   material are rederived from the clean inputs only, so good data is not lost.
3. **Verification.** After deletion, ForgetSafe searches the stores, probes the agent with questions and issues an
   Ed25519-signed certificate. The certificate's status is never better than what was proven.

## What makes it different

| | Typical memory delete | ForgetSafe |
|---|---|---|
| Scope of deletion | the record you name | the record and everything derived from it |
| Mixed summaries and profiles | left as they are, or dropped whole | rebuilt from the clean inputs |
| Influence through the prompt | ignored | tracked as context lineage |
| Vector stores | row removed (soft delete) | physical removal reported honestly: rebuild, vacuum, WAL residue |
| Proof | none | signed certificate with checks and residual risks |
| Failure mode | silent | `FAILED` or `INCOMPLETE`, never a generous `VERIFIED` |

On the synthetic benchmark (see [Benchmark](benchmarks.md)), deleting only the raw turn leaves every forgotten fact
answerable; tracking input lineage alone still leaks about a quarter; ForgetSafe leaks none.

## Who can use it

* **Teams building agents with memory** that serve people in regulated settings (healthcare, finance, education, HR,
  legal) and need to honour erasure or consent withdrawal.
* **Platform and privacy engineers** who must show an auditor what was removed, where, and what could not be.
* **Companies already on Mem0, Letta or LangGraph** that want deletion to reach derived data without replacing their stack
  (see [Integrations](integrations/index.md)).
* **Security teams** that need to purge poisoned tool output or an injected document together with everything it
  influenced.
* **Researchers** studying machine unlearning for agents, using ForgetBench as a reproducible harness.

It is a good fit when you control the memory pipeline, or can route writes through ForgetSafe's capture API. It is a poor
fit when memory lives entirely in a system you cannot instrument.

## What it does not do

* It cannot reach backups, provider-side logs of hosted models, or copies that left the system. Certificates say so.
* It does not change model weights; it removes data from the memory layer around the model.
* It only tracks what flows through capture. Memory written outside it is invisible to the lineage, although the content
  checks can find and adopt stray copies.
* It is engineering support for erasure requests, not legal advice.

## Where next

[Quickstart](quickstart.md) for a five-minute run, [Architecture](architecture.md) for how the parts fit,
[Concepts](concepts.md) for the vocabulary, [Certificates](certificate.md) for what a deletion proof contains.
