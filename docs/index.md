# ForgetSafe

ForgetSafe makes AI agent memory truly forgettable: one request removes a memory from raw logs, extracted facts,
summaries, profiles, vector indexes and caches, and proves it with a signed certificate.

![How ForgetSafe follows data](assets/how-it-works.svg)

Agent memory is *derived*. A conversation turn becomes a fact, the fact feeds a profile and a summary, each of them is
embedded, and retrieval results are cached. Deleting the turn deletes none of that. ForgetSafe records which item came
from which (and which items were merely *visible* when something was produced), so a deletion follows the data:

* **Lineage graph**: every item, derivation and the context an operator saw, stored as ids and salted hashes, never content.
* **Closure and rederivation**: forgotten items and everything derived from them are removed; summaries and profiles that
  mixed forgotten and clean material are rebuilt from the clean part.
* **Honest stores**: soft-deleting stores (Qdrant, Chroma, FAISS-HNSW, PostgreSQL) report `physically_removed=False` until
  compacted.
* **Verification**: structural, content and behavioural checks, then an Ed25519-signed certificate whose status is never
  better than what was proven.

Start with the [introduction](introduction.md) and the [architecture](architecture.md), then the [quickstart](quickstart.md), [concepts](concepts.md) and the [threat model](threat-model.md).
What the benchmark shows, and what it does not, is on the [benchmark](benchmarks.md) and [limitations](limitations.md) pages.

!!! note
    ForgetSafe provides engineering support for erasure requests. It is not legal advice, and it cannot reach backups,
    provider-side logs of hosted model APIs, or copies that left the system.
