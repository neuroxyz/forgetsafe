# ForgetBench results (quick-final, seeds [21, 22, 23])

Embedding-trace threshold 0.5 and judge prompt `default` were chosen on held-out seed 1000 only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.50 [0.41, 0.60] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.60 [0.50, 0.72] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.79 [0.66, 0.93] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 24.0% [19.7, 28.5] | 81.4% [77.2, 85.3] | 96.6% [95.9, 97.3] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.92 [0.81, 1.05] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 35.6% [30.8, 40.3] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 64.7 [61.4, 67.9] | 14970 [14386, 15598] | 4.93 [4.60, 5.27] | 69.2% [64.4, 73.9] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 16.7% [13.1, 20.6] | 35.6% [30.8, 40.3] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 62.9 [59.5, 66.2] | 14631 [14048, 15242] | 4.78 [4.48, 5.09] | 69.2% [64.4, 73.9] | 0.0% [0.0, 0.0] |

Lineage storage overhead: 1569 bytes per memory item (SQLite file, includes the text-free graph, derivations, tombstones and audit tables).
