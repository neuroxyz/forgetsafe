# ForgetBench results (quick-fix, seeds [31, 32, 33])

Embedding-trace threshold 0.7 and judge prompt `default` were chosen on held-out seed 1000 only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.35 [0.29, 0.41] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.46 [0.38, 0.55] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.58 [0.48, 0.67] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 22.8% [18.5, 27.2] | 78.6% [74.2, 82.8] | 96.7% [96.0, 97.4] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.69 [0.59, 0.80] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 65.6 [62.3, 68.8] | 15786 [15166, 16452] | 3.89 [3.60, 4.17] | 33.6% [28.9, 38.6] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 0.0% [0.0, 0.0] | 16.7% [13.1, 20.6] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 65.8 [62.5, 69.1] | 15608 [14987, 16253] | 3.91 [3.64, 4.18] | 50.3% [45.3, 55.6] | 0.0% [0.0, 0.0] |

Lineage storage overhead: 1554 bytes per memory item (SQLite file, includes the text-free graph, derivations, tombstones and audit tables).
