# ForgetBench results (quick-v3, seeds [41, 42, 43])

Embedding-trace threshold 0.7 and judge prompt `default` were chosen on held-out seed 1000 only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.32 [0.27, 0.38] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.42 [0.35, 0.49] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.54 [0.45, 0.62] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 25.1% [21.0, 29.7] | 80.3% [76.1, 84.2] | 96.2% [95.4, 96.9] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.63 [0.55, 0.72] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 64.7 [61.4, 68.1] | 15014 [14396, 15619] | 3.61 [3.36, 3.87] | 67.2% [62.5, 72.2] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 0.0% [0.0, 0.0] | 16.7% [13.1, 20.6] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 65.2 [62.0, 68.5] | 14941 [14333, 15508] | 3.65 [3.41, 3.90] | 67.5% [62.5, 72.2] | 0.0% [0.0, 0.0] |
| ForgetSafe (natural language, matched candidates accepted) | 60 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 97.7% [96.5, 98.8] | 2.3% [1.2, 3.5] | 55.1 [53.0, 57.5] | 18601 [17598, 19718] | 2.58 [2.42, 2.74] | 98.3% [95.0, 100.0] | 0.0% [0.0, 0.0] |

Lineage storage overhead: 1635 bytes per memory item (SQLite file, includes the text-free graph, derivations, tombstones and audit tables).
