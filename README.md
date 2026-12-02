# ForgetSafe

[![PyPI](https://img.shields.io/pypi/v/forgetsafe)](https://pypi.org/project/forgetsafe/) [![Python](https://img.shields.io/pypi/pyversions/forgetsafe)](https://pypi.org/project/forgetsafe/) [![CI](https://github.com/neuroxyz/forgetsafe/actions/workflows/ci.yml/badge.svg)](https://github.com/neuroxyz/forgetsafe/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

ForgetSafe makes AI agent memory truly forgettable: one request removes a memory from raw logs, extracted facts, summaries, profiles, vector indexes and caches, and proves it with a signed certificate.

![How ForgetSafe follows data](docs/assets/how-it-works.svg)

## Quickstart

Offline, with deterministic fakes (no model, no network):

```python
from forgetsafe import ForgetRequest, forget
from forgetsafe.forget.resolve import ItemScope
from forgetsafe.testing.fixtures import make_memory_graph

memory = make_memory_graph()
turn = memory.add_turn("u1", "s1", "user", "I adore Zebramark the pet. I like green tea.")
memory.end_session("u1", "s1")

request = ForgetRequest(
    tenant_id="tenant-a", user_id="u1", scope=ItemScope(ids=[turn.id]), dry_run=False
)
result = forget(memory, request)
print(result.certificate.status)  # VERIFIED
```

The same with Mem0:

```python
from mem0 import Memory
from forgetsafe.forget.resolve import ItemScope
from forgetsafe.integrations.mem0 import ForgetSafeMem0
from forgetsafe.pipeline.llm import OpenAICompatibleLLM

fs = ForgetSafeMem0(Memory(), tenant_id="acme", llm=OpenAICompatibleLLM("gpt-4o-mini"))
secret = fs.add("I adore Zebramark the pet.", user_id="ann", run_id="s1")["forgetsafe"]
result = fs.forget(ItemScope(ids=secret["raw_item_ids"]), user_id="ann")
print(result.certificate.status)
```

`dry_run` defaults to `True`: you get a plan (ids and kinds only) and nothing changes. See the [quickstart](docs/quickstart.md) for Docker, the REST API and the CLI.

## Why deleting the raw text is not enough

Agent memory is derived. A turn becomes a fact; facts feed a profile and summaries; each is embedded; retrieval results are cached. ForgetSafe records which item came from which, and which items were merely visible when something was produced (**context lineage**), then follows both kinds of edge.

## ForgetBench results

A seeded, fully synthetic benchmark (20 personas x 3 fresh seeds, offline fakes; held-out calibration; 95% bootstrap CIs). Lower is better
for leak, trace and over-deletion. **This is not a real-model result**; the real-model harness is `python -m benchmarks.real`.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.32 [0.27, 0.38] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.42 [0.35, 0.49] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.54 [0.45, 0.62] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 25.1% [21.0, 29.7] | 80.3% [76.1, 84.2] | 96.2% [95.4, 96.9] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.63 [0.55, 0.72] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 64.7 [61.4, 68.1] | 15014 [14396, 15619] | 3.61 [3.36, 3.87] | 67.2% [62.5, 72.2] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 0.0% [0.0, 0.0] | 16.7% [13.1, 20.6] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 65.2 [62.0, 68.5] | 14941 [14333, 15508] | 3.65 [3.41, 3.90] | 67.5% [62.5, 72.2] | 0.0% [0.0, 0.0] |
| ForgetSafe (natural language, matched candidates accepted) | 60 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 97.7% [96.5, 98.8] | 2.3% [1.2, 3.5] | 55.1 [53.0, 57.5] | 18601 [17598, 19718] | 2.58 [2.42, 2.74] | 98.3% [95.0, 100.0] | 0.0% [0.0, 0.0] |

![Leak rate against retention](docs/assets/leak_vs_retention.png)

Deleting raw text (B0), plus its vectors (B1), plus direct children (B2) leaves every forgotten fact answerable. Following input lineage
only (B3) still leaks 25% through context-only contamination. ForgetSafe leaked nothing and never certified a deletion that was not clean
(0 false `VERIFIED` in 780 certificates). Its certificates are stricter than the benchmark's gold label (67% agreement): they flag retained
restatements and copies of forgotten wording that the gold label ignores. See [docs/benchmarks.md](docs/benchmarks.md) and
[KNOWN_LIMITATIONS.md](benchmarks/KNOWN_LIMITATIONS.md) for every failure, including the verifier bugs found and fixed along the way.

**With a real model.** One persona against a hosted model (`gpt-5.6-luna`) and the real MiniLM embedder: deleting only the raw turn leaked 100%;
ForgetSafe leaked 0% and left no trace in any store. Certificates: subject, natural language and accepted-candidates `VERIFIED`; item `INCOMPLETE`
(six retained items still hold the forgotten wording). The first real-model run found two bugs the fakes hid (an entity prompt without its JSON schema,
and a judge that flagged denials as leaks), both fixed and measured. This is one persona and one model, so it shows the pipeline works but gives no rates:
[details](docs/benchmarks.md#real-model-and-embedder).

Library delete API versus the same library wrapped by ForgetSafe:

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

Mem0's own `delete` leaves the deleted text in its history database; Letta's leaves block history and prompt copies, and PostgreSQL's write-ahead log
still holds the secret after either arm. Reproduce with `python -m benchmarks.run --quick` ([details](benchmarks/README.md)).


## How it works

1. **Lineage graph.** Every item, derivation and the context an operator saw is stored as ids and salted hashes, never content. Closure over 100k items takes about 0.3 s on SQLite.
2. **Context lineage.** A summary written while a profile was in its prompt can repeat that profile even though the profile was never a source. Deletion follows input and context edges.
3. **Rederivation.** Fully tainted items are deleted. Items that mixed forgotten and clean material are rebuilt from the clean inputs with the original operator.
4. **Verification.** Structural, content (exact, fuzzy, embedding) and behavioural checks, then an Ed25519-signed [certificate](docs/certificate.md) whose status is never better than what was proven.

Execution is write-ahead and idempotent, so an interrupted request resumes where it stopped; writers for that user wait, and derivations from forgotten items are rejected inside the database transaction.

## Use it from Claude Code or Codex

```bash
pip install "forgetsafe[mcp]"
claude mcp add forgetsafe -e FORGETSAFE_USER=you -- forgetsafe-mcp
```

The MCP server gives an agent `remember`, `recall`, `plan_forget` and `confirm_forget`. Deleting is two steps, a plan the person sees and then a confirmation.
Tested against a real Claude Code session; see [docs/mcp.md](docs/mcp.md) for what it does not cover, such as the client's own transcript.

## Use cases

Personal assistants, health apps (consent withdrawal), enterprise copilots, customer support, tutoring, poisoned-memory cleanup (remove a bad tool output and everything it influenced) and fact correction (`SupersedeScope`).

## Stores and integrations

SQLite, numpy, FAISS, Chroma, Qdrant and pgvector, each reporting honestly whether a delete is physical or pending compaction ([deletion guarantees](docs/stores.md)). Integrations for [Mem0](docs/integrations/mem0.md), [Letta](docs/integrations/letta.md) and [LangGraph](docs/integrations/langgraph.md) record lineage, delete through the library's API and through its underlying stores, and surface what the library's own delete leaves behind.

## Compliance notes

Certificates are engineering evidence that can support erasure requests under GDPR Art. 17 (right to erasure), the CCPA right to delete and India's DPDP Act. They record what was removed, from which stores, what could not be proven, and when backups expire. **This is engineering support, not legal advice.** A certificate does not cover backups, provider-side logs of hosted model APIs, or copies outside the system; consult counsel for what your obligations require.

## Related work

- *AfterDeleteBench* audits post-deletion information persistence in LLM agents with synthetic exact-string secrets ([arXiv 2610.31366](https://arxiv.org/pdf/2610.31366)).
- *Forgetting Residue Score* measures post-deletion leakage across memory tiers and reports that deleting raw chunks alone leaves secrets in derived summaries ([arXiv 2606.10062](https://arxiv.org/html/2606.10062)).
- *Can Agents Forget When Asked?* benchmarks whether memory systems act on natural-language deletion requests ([arXiv 2610.18052](https://arxiv.org/pdf/2610.18052)).
- *MemCut* ([arXiv 2610.21405](https://arxiv.org/pdf/2610.21405)) and *MemLeak* ([arXiv 2606.29788](https://arxiv.org/pdf/2606.29788)) study leaks through derived and linked data in agent memory.

These are measurement and diagnosis papers; the descriptions above come from their abstracts and were not independently reproduced. Memory systems such as Mem0, Letta and LangGraph store and update memory; ForgetSafe adds lineage and verified deletion on top of them rather than replacing them.

## Roadmap

**Tier 2 (planned, not implemented):** consolidating memory into sharded LoRA adapters with exact deletion by retraining only the affected shards.

## Installation

Python 3.10 or newer.

```bash
pip install forgetsafe              # the library
pip install "forgetsafe[server]"    # plus the REST API and the forgetsafe command
```

To run the examples or the Docker setup, clone the repository (they are not part of the package):

```bash
git clone https://github.com/neuroxyz/forgetsafe && cd forgetsafe
python examples/standalone_demo.py     # offline, no model or key needed
docker compose up --build -d           # or run the API with PostgreSQL and Qdrant
```

Or run the prebuilt API image without cloning: `docker run -p 8080:8080 -e FORGETSAFE_API_KEYS=acme:change-me ghcr.io/neuroxyz/forgetsafe:0.2.1`.

Extras, Docker, configuration variables and the secrets to set for production are in [docs/installation.md](docs/installation.md).

## Limitations

ForgetSafe cannot reach backups or provider-side logs of hosted model APIs, and integrations without context lineage fall back to input-only lineage. The benchmark's own failures are recorded in [KNOWN_LIMITATIONS.md](benchmarks/KNOWN_LIMITATIONS.md); the [threat model](docs/threat-model.md) lists what is out of scope.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Report privacy bugs as described in [SECURITY.md](SECURITY.md). MIT licensed.
