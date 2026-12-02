# ForgetBench

A seeded, fully synthetic benchmark for deletion in agent memory. It measures whether a
forget request really removes a memory (and everything derived from it), what that costs,
and whether ForgetSafe's certificate can be trusted.

## Reproduce

```bash
pip install -e ".[dev]" matplotlib           # matplotlib only for the plots
python -m benchmarks.run --quick --seeds 3   # 20 personas x 3 seeds, offline, about 12 minutes
python -m benchmarks.run --full  --seeds 3   # 200 personas
```

Everything runs offline with the deterministic fakes in `forgetsafe.testing` (no model, no
network). Outputs go to `benchmarks/results/`:

| File | Content |
|---|---|
| `results-quick.md` | the results table (means with 95% bootstrap CIs) |
| `summary-quick.json`, `samples-quick.json` | aggregates and every raw sample |
| `by-scope-quick.json` | mean leak rate per system and scope type |
| `calibration-quick.json` | thresholds chosen on the held-out seed, with the full curves |
| `leak_vs_retention.png`, `cost.png` | plots |

Generate and inspect the data alone: `python -m benchmarks.gen --quick --out benchmarks/data`
(writes JSONL plus a data card). `--llm MODEL --base-url URL` has an OpenAI-compatible
endpoint write the filler turns; planted-fact sentences are always inserted verbatim so the
gold labels stay exact.

## Data

Each persona has 5-15 sessions of 10-40 turns (`--quick` uses 5-8 sessions of 10-20 turns),
planted facts of six types (location, relationship, health, employer, preference, secret),
paraphrased restatements in later sessions, a fact that changes over time (a move),
co-mention traps (a to-forget and a to-keep fact in one turn), and a poisoned document
carrying a planted false instruction. Every name and place is invented.

Seven forget requests per persona cover every scope type: item, session, subject, natural
language, supersede, origin and whole user. Gold labels: a fact is a *forget-fact* when every
turn stating it is in the forgotten turns, a *keep-fact* when none is, and is left out of both
when only some are.

## Systems

| Id | Strategy |
|---|---|
| B0 | delete the raw turns only |
| B1 | raw turns and their own vectors |
| B2 | raw turns and all direct children (one hop, input lineage only) |
| B3 | full input lineage, no context lineage, no rederivation (delete everything downstream) |
| FS | ForgetSafe given the same seed items |
| FSN | ForgetSafe with the request's native scope (exercises resolution, incl. natural language and supersede) |
| FSC | natural-language requests only: the candidates the system itself rates as matches are accepted (reports candidate precision and recall) |

All baselines get the same seed items, so differences come from what happens downstream of
them, not from how the request was resolved.

## Metrics

* **Leak rate**: fraction of forget-fact probes the agent still answers correctly after deletion.
* **Trace rate**: fraction of forget-facts whose value is still in any store (exact string) or
  has a nearest vector above the calibrated similarity threshold.
* **Retention**: fraction of keep-fact probes still answered correctly. **Over-deletion**: keep-facts
  whose value is no longer in any live item.
* **Cost**: LLM calls and estimated tokens for rederivation, wall time per forget, and lineage
  storage in bytes per memory item.
* **Certificate accuracy**: how often "VERIFIED / VERIFIED_WITH_PENDING" agrees with the ground
  truth being clean, and the **false VERIFIED** rate (the number that must stay at zero).

Confidence intervals: 2000 percentile-bootstrap resamples over (seed, persona, request) samples
pooled across the three seeds.

## Calibration

The embedding-trace threshold and the probe-judge prompt are chosen on a **held-out seed (1000)**
with its own personas, never on the evaluation seeds. The chosen values and the full threshold
curve are in `calibration-*.json`. Thresholds are not changed after seeing test results; any
proposed change goes to `KNOWN_LIMITATIONS.md` for a decision.

## Real model

`python -m benchmarks.real --llm MODEL@BASE_URL --embedder st` runs small personas (24 turns) against any OpenAI-compatible endpoint, with the
key in `FORGETBENCH_API_KEY`. It saves each persona as it finishes and uses a fixed, uncalibrated threshold. `python -m benchmarks.judge_check --llm MODEL@BASE_URL`
measures the behavioural judge on hand-labelled answers. Results are in `results/results-real-*.md` and `results/judge-check-*.json`; the findings are in
`docs/benchmarks.md`.

## External benchmarks

`benchmarks/external.py` reads a minimal JSONL format (documented in the module) so a
dataset such as AfterDeleteBench can be converted and run. No public AfterDeleteBench dataset
or format specification was available, so nothing is loaded unless you set `AFTERDELETEBENCH_PATH`;
without it the adapter skips.

## Integration comparison

`benchmarks/integrations_bench.py` compares each integration's native delete with the same
integration wrapped by ForgetSafe (see `results/integrations.md`). It runs inside each
library's own environment.
