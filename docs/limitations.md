The authoritative copy is `benchmarks/KNOWN_LIMITATIONS.md` in the repository.

# Limitations

Every failure observed while building and running ForgetBench, recorded as found. Items marked **decision needed** are
proposals; thresholds and benchmark policy are not changed after seeing test results without agreement.

## How the numbers were produced

* **Three evaluation runs**, each on fresh seeds, because the verifier was fixed twice after looking at results:
  `results-quick.md` (seeds 1-3, original), `results-quick-confirm.md` (seeds 11-13, after the first fix) and
  `results-quick-final.md` (seeds 21-23, after the second fix). The table in the README is the last one. Earlier runs are kept
  so the history is visible.
* **Deterministic fakes, not a real model.** The fake model extracts only first-person sentences and the fake embedder is a
  hashed bag of words. Absolute numbers will not transfer to a real model or embedder, and the data is templated, so linguistic
  variety is low.
* **`--quick` only.** The 200-persona `--full` run was not executed. The quick preset uses 5-8 sessions of 10-20 turns, smaller than
  the 5-15 x 10-40 of the full preset.
* **AfterDeleteBench was not run.** No public dataset or format specification was found; `benchmarks/external.py` reads a
  minimal JSONL format and skips when none is supplied.

## What went wrong, and what was done

| # | Finding | Status |
|---|---|---|
| 1 | **False `VERIFIED` on a request that matched nothing.** A subject request resolved zero items (the tagger called the name an *entity*, the request asked for a *person*) and the certificate still said `VERIFIED`. 5.0% of native-scope requests in run 1 and 5.8% in run 2. | Fixed: an empty forget set is `INCOMPLETE`, and person/entity subjects match each other. Run 3: 0 false `VERIFIED` in 720 certificates. |
| 2 | **Retained duplicates were excused silently** (names or wording that also stand in items outside the request). | Fixed: reported as `INCOMPLETE` with a count, not excused. |
| 3 | Behavioural judge false positives: words from a forgotten fact scattered across unrelated retained sentences. Fuzzy matches (ratio 90) collided on near-identical templated sentences. | Fixed in the fake judge (co-occurrence in one statement) and by requiring spans of 24+ characters for fuzzy matching. |
| 4 | **Embedding-trace threshold is degenerate.** Calibration on the held-out seed chose 0.50, the edge of the grid, with F1 0.61 and a monotonically falling curve. With the hashed embedder, distinct templated sentences are highly similar, so the signal separates nothing. Consequence: ForgetSafe shows a 35.6% trace rate with **0% leak and 0% exact-string traces**, every trace being an embedding neighbour; and 104 of 232 certificates on ground-truth-clean cases are `FAILED` (certificate accuracy 69%). | **Decision needed.** Not changed. Proposals: re-run with a real embedder; extend the grid below 0.50; or count an embedding hit as a trace only when a string or span match corroborates it. |
| 5 | **Judge-prompt calibration is a three-way tie** (accuracy 1.0 for default, strict and lenient) because the fake model ignores instruction text, so the "chosen" prompt is just the default. | Needs a real model. |
| 6 | **Supersede leaves restatements.** 100% leak: the old value is restated in other turns (including the "I moved from A to B" turn) and the scope only forgets the stated fact and its source. The certificate is correctly `FAILED`. | **Decision needed.** Proposal: let supersede also resolve restatements through subject matching, or return the unresolved ones as candidates. |
| 7 | **Native natural-language requests were never evaluated.** All 60 stopped at `ConfirmationRequired`, because the default 0.85 confidence threshold is not reached with the fake embedder and classifier. | **Decision needed.** Proposal: a benchmark option that confirms the returned candidates, reported separately. |
| 8 | **Over-deletion is undercounted.** Facts that share a turn with a forgotten fact are ambiguous in the gold labels and excluded from both sets, and most keep-facts are restated elsewhere, so collateral loss from whole-turn deletion barely shows (0.0%). | Gold-label design limit. |
| 9 | Certificate accuracy is low (69%) even though no certificate was ever too generous: the verifier errs toward `FAILED`/`INCOMPLETE`. This is the intended direction, but it means many clean deletions would need a person to look. | See 4. |

## Baselines, as measured (run 3)

B0, B1 and B2 leave every forgotten fact answerable (100% leak). B3 (full input lineage, no context lineage, no rederivation)
still leaks 24.0% through context-only contamination and 81.4% of requests leave a trace. ForgetSafe (same seeds): 0.0% leak, 0%
exact-string traces, 100% retention, about 65 LLM calls and 15k estimated tokens per forget, and about 5 s wall time with the
fakes (dominated by Python and SQLite, not a model). Lineage storage was about 1.6 KB per memory item.

## Integrations

* **Letta on PostgreSQL:** the wrapped delete leaves nothing the API can reach, but a raw byte scan of the cluster still finds the
  secret in `pg_wal`. The certificate is `VERIFIED_WITH_PENDING` and names the WAL; ForgetSafe does not purge it.
* **Mem0:** its own `delete` keeps the deleted text in the history database and leaves buffered raw messages. The wrapped path
  removes both; memories deleted before ForgetSafe ran cannot be probed, so those certificates are `INCOMPLETE`.
* **LangGraph:** context lineage exists only where the caller declares it; the SQLite WAL is not physical until checkpointed.
* Scenarios are small (3-4 facts, one secret), use the offline fakes, and were measured on the backends listed in
  `results/integrations.md`. Letta's graph store, Mem0's graph memory and remote vector stores were not exercised.

## Checks with a real model and a real embedder

These are smoke checks, not benchmark results.

* **Real embedder** (`all-MiniLM-L6-v2`, 4 personas, 148 samples, seed 31). Paraphrases of one fact score about 0.86 and different facts about 0.07,
  so the embedder separates well, yet calibration still chose 0.50 (F1 0.55) and certificate agreement was about 58% (24 samples, wide interval). The
  degenerate threshold is therefore not only a fake-embedder artefact: the calibration labels count any neighbour whose source text contains the value,
  including long summaries whose vectors are dissimilar by nature. **Decision needed** (item 4 above): calibrate for near-duplicates only, or
  require a string or span match to corroborate an embedding hit.
* **Real LLM** (qwen2.5:1.5b through Ollama on CPU, one persona). It exposed brittle parsing, fixed since: invented entity labels, facts as objects,
  JSON wrapped in prose, strings where lists belong, nested lists and a typo'd key. Replies are now parsed tolerantly and retried up to three times
  before failing closed. A model failure while building or running verification probes no longer blocks the deletion; the certificate becomes `INCOMPLETE`.
  Consolidation took 218 s and the forget 489 s on CPU. The 1.5B model still failed to tag some items (so the certificate was `INCOMPLETE`) and
  wrote a poor profile; use a capable model (7B or larger, or a hosted one) for real use.
* **CI.** All five GitHub Actions jobs (core and full on Python 3.10 and 3.12, plus the PostgreSQL and Qdrant services job) pass on the pushed `main`.
  CI caught two problems local runs had missed: mypy without optional extras, and a pgvector config check that imported before validating.
  GitHub Pages is not enabled, so the docs deploy job is gated on the repository variable `PAGES_ENABLED`.

## Not verified

* The sentence-transformers wrapper is exercised with a real model only in the smoke checks above, and the CI tests use an injected stand-in.
* Probes are never persisted, so `verify(request_id)` run later cannot repeat content or behavioural probes.
* No hosted model API (OpenAI or similar) was exercised; the OpenAI-compatible client was tested against a local stub and a real Ollama server.

## Outside ForgetSafe's reach

Backups and snapshots, provider-side logs of hosted model APIs, filesystem remnants, copies that left the system and model weights. See the
[threat model](threat-model.md). Integrations whose libraries build prompts internally use input-only lineage.
