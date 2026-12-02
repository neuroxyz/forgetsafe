# FAQ

**Why not just delete the raw conversation?**
Because agent memory is derived: facts, summaries, a profile, embeddings and caches all carry the content. In ForgetBench,
deleting raw turns (or raw turns plus their vectors, or their direct children) left every forgotten fact answerable. See the
[benchmark](benchmarks.md).

**What is context lineage and why does it matter?**
It records every item that was *visible* when something was produced, not just the intended sources. A summary written with a
profile in its prompt can repeat the profile even though the profile was never one of its inputs. Following input edges only misses it.

**Does it need a real model?**
Only for the model-backed steps: fact extraction, summaries, natural-language scope resolution and verification probes. Everything
runs offline with the deterministic fakes in `forgetsafe.testing`, which is how the tests and the benchmark run. For real
use, point `OpenAICompatibleLLM` at OpenAI, vLLM, Ollama or LM Studio. It has been run end to end on one persona against a hosted model
(see the [benchmark](benchmarks.md#real-model-and-embedder)); small local models (1.5B, 4B) were too weak or too slow to finish. Prompts and the
behavioural judge were tuned against that one model, so check another with `python -m benchmarks.judge_check --llm MODEL@URL`.

**Is a `VERIFIED` certificate a legal guarantee?**
No. It is engineering evidence about the stores ForgetSafe could reach, signed so it cannot be edited. It is not legal advice and
it does not cover backups, provider-side logs or copies outside the system. See the [threat model](threat-model.md).

**Why did I get `INCOMPLETE`?**
Something could not be proven: probes were lost because the process crashed after deleting text, a store was not registered,
items were kept by policy, or other retained items still hold the same names or wording. `status_reasons` says which.

**Why did I get `FAILED`?**
A trace or leak was found, or a structural check failed. The request stays open. Use `forget(..., escalate=True)` to widen it to the
traced items. Note that verification can be stricter than the ground truth; the benchmark measures how often.

**A backup still holds the data. How does the certificate clear?**
Register the backup with its expiry, then `recheck` after it passes. See [Backups](backups.md).

**What happens if the process dies during a deletion?**
Call `resume(memory, request_id)`. Steps are persisted before they run and are idempotent. Until it finishes, writes for that
user are refused. Probes cannot survive a crash, so a resumed request is certified with what could still be read.

**Can two things delete at once?**
Writers for a user wait on a per-user lock while a request runs, and any derivation that uses a forgotten item, or belongs to a user
with a running request, is rejected inside the database transaction that would commit it.

**Does it work with Postgres?**
Yes: the lineage graph runs on PostgreSQL (the Docker setup uses it) and pgvector is a supported vector store. SQLite is the default.

**How big is the lineage graph?**
About 1.6 KB per memory item in SQLite in the benchmark (items, derivations, edges, subject hashes, tombstones and audit).

**What is not covered?**
See [Limitations](limitations.md) and the [threat model](threat-model.md).
