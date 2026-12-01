# Benchmark

ForgetBench is a seeded, fully synthetic benchmark for deletion in agent memory (see `benchmarks/README.md` for the data, the systems and
the metrics). Everything below ran offline with the deterministic fakes, 20 personas x 3 seeds, with the embedding threshold and judge prompt
chosen on a held-out seed.

## Results

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.50 [0.41, 0.60] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.60 [0.50, 0.72] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.79 [0.66, 0.93] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 24.0% [19.7, 28.5] | 81.4% [77.2, 85.3] | 96.6% [95.9, 97.3] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.92 [0.81, 1.05] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 35.6% [30.8, 40.3] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 64.7 [61.4, 67.9] | 14970 [14386, 15598] | 4.93 [4.60, 5.27] | 69.2% [64.4, 73.9] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 16.7% [13.1, 20.6] | 35.6% [30.8, 40.3] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 62.9 [59.5, 66.2] | 14631 [14048, 15242] | 4.78 [4.48, 5.09] | 69.2% [64.4, 73.9] | 0.0% [0.0, 0.0] |

![Leak rate against retention](assets/leak_vs_retention.png)
![Cost](assets/cost.png)

* **B0, B1, B2** leave every forgotten fact answerable and every string in the stores.
* **B3** (full input lineage) still leaks 24.0% through context-only contamination, and loses a few harmless facts because it cannot rebuild mixed summaries.
* **ForgetSafe** leaked nothing and kept every harmless fact. It was never too generous: 0 false `VERIFIED` in 720 certificates on fresh seeds.
* Its certificates were often *too strict* (agreement with ground truth 69%): the embedding-similarity signal is degenerate with the fake embedder, so many
  clean deletions were certified `FAILED`. That needs a real embedder to judge fairly.
* Cost with the fakes: about 65 LLM calls and 15k estimated tokens per forget, about 5 s wall time, about 1.6 KB of lineage per item.

## Library delete versus wrapped delete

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

Where the secret remained, and the gaps behind each row, are in `benchmarks/results/integrations.md` and the [integration pages](integrations/index.md).

## How the numbers were obtained

The verifier was fixed twice after earlier runs showed problems, so there are three runs on fresh seeds (1-3, 11-13, 21-23); the table above is
the last. The first two showed a 5.0% and 5.8% false `VERIFIED` rate for native-scope requests: a request that matched nothing was certified.
See [Limitations](limitations.md).
