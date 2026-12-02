The authoritative copy is `benchmarks/KNOWN_LIMITATIONS.md` in the repository.

# Known limitations and failures

Every failure observed while building and running ForgetBench, recorded as found. Thresholds and benchmark policy are not
changed after seeing test results without agreement; each run after a fix uses fresh seeds.

## How the numbers were produced

* **Five evaluation runs**, each on fresh seeds, because the verifier and the fake judge were fixed after looking at results
  (`results-quick*.md`; seeds 1-3, 11-13, 21-23, 31-33 and 41-43). The table in the README is the last one (`results-quick-v3.md`).
  Earlier runs are kept so the history is visible. Run 4 informed fixes, so only run 5 is clean of them.
* **The five runs above use deterministic fakes, not a real model.** The fake model extracts only first-person sentences and the fake embedder is a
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
| 4 | **Embedding-trace threshold was degenerate.** Calibration picked 0.50 (grid edge, F1 0.61): labels counted any neighbour whose source text held the value, including long summaries. | Fixed in run 4-5: an embedding hit on a live known item counts only with matching wording or a near copy (score 0.97); calibration labels near-copies only. Calibration now picks 0.70 (F1 0.79) and ForgetSafe's trace rate is 0%. Verified only with the fake embedder at scale. |
| 5 | **Judge-prompt calibration is a three-way tie with the fake model**, which ignores instruction text. | Measured with a real model instead: `python -m benchmarks.judge_check` (38 labelled answers). See items 10 and 13. |
| 6 | **Supersede left restatements.** | Fixed: supersede also removes other facts sharing a named entity with the old one (`supersede_restatements`, default on). Native-scope leak 16.7% to 0%. It can over-remove a fact that merely mentions the same place. |
| 7 | **Natural-language requests were never evaluated.** | Evaluated with the `FSC` system: candidates the system rates as matches are accepted. Recall 100%, precision 90%, 2.3% over-deletion, 59 of 60 `VERIFIED`. The default confidence threshold is still never reached with the fakes, so every request asks for confirmation. Fakes only. |
| 8 | **Over-deletion is undercounted.** Facts that share a turn with a forgotten fact are ambiguous in the gold labels and excluded from both sets, and most keep-facts are restated elsewhere, so collateral loss from whole-turn deletion barely shows (0.0%). | Gold-label design limit. |
| 9 | Certificate accuracy is 67% although none was ever too generous. | Hand inspection: item-scope certificates are `INCOMPLETE` because a co-mentioned fact is restated elsewhere; session-scope `FAILED` are real restatements the agent repeats. The gold label ignores restatements. There is no way yet to acknowledge a retained copy and clear `INCOMPLETE`. |
| 10 | **Fake judge flagged templated sentences about a different person** (shared template words, different name) and the verifier treated "my brother" as an identifying name. Hidden by trace failures until run 4 (160 of 360 certificates). | Fixed in the fake judge and in span extraction; run 5 on fresh seeds. |
| 11 | `forgetsafe.forget` is both the function and the subpackage name, so `import forgetsafe.forget.execute as m` fails; `from forgetsafe.forget.execute import ...` works. | Open. |
| 12 | **Entity-extraction prompts for natural-language requests and probes never stated the JSON shape.** Local models guessed it; a hosted model invented its own key and the request crashed. | Fixed: one shared instruction with a test. Found only with a real model. |
| 13 | **The behavioural judge flagged denials and corrections as leaks** ("No, you live in Halvard"): up to 8 of 20 samples on the hosted model, enough to fail a certificate on a clean deletion. | Fixed: a prompt with worked examples (0/20 on the failing answers) and a 2-of-3 vote. Measured on one model with hand-written cases; other models need their own check. |
| 14 | **Real-model evidence is one persona on one hosted model.** The local 1.5B and 4B models were too slow or weak to finish. | Open. No rates can be quoted; see `docs/benchmarks.md`. |

## Baselines, as measured (run 5)

B0, B1 and B2 leave every forgotten fact answerable (100% leak). B3 (full input lineage, no context lineage, no rederivation)
still leaks 25.1% through context-only contamination and 80.3% of requests leave a trace. ForgetSafe (same seeds): 0.0% leak, 0%
traces, 100% retention, about 65 LLM calls and 15k estimated tokens per forget, and about 3.6 s wall time with the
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
* **Hosted model** (`gpt-5.6-luna`, real MiniLM embedder, one persona, item/subject/natural-language requests). ForgetSafe leaked 0% with no trace while the raw-turn baseline leaked
  100%. The first run crashed on natural-language entity extraction and failed every certificate on judge false alarms; both are fixed (items 12 and 13). Final certificates: subject,
  natural language and accepted-candidates `VERIFIED`; item `INCOMPLETE` because six retained items still hold wording from the forgotten turn. A 5-repeat subject deletion was `VERIFIED`
  5 of 5 after the fix (4 of 5 before). Each forget took 80 to 100 s. One persona and one model only: see item 14 and `docs/benchmarks.md`.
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
* One hosted model (`gpt-5.6-luna`) was exercised on one persona. Other providers and models were not; the OpenAI-compatible client was also tested against a local stub and Ollama.
