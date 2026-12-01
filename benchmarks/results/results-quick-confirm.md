# ForgetBench results (quick-confirm, seeds [11, 12, 13])

Embedding-trace threshold 0.5 and judge prompt `default` were chosen on held-out seed 1000 only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.37 [0.30, 0.44] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.48 [0.39, 0.58] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.63 [0.52, 0.75] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 22.3% [18.4, 26.6] | 80.3% [76.1, 84.2] | 95.1% [94.1, 96.1] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.77 [0.63, 0.91] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 35.6% [30.9, 40.4] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 65.2 [61.9, 68.5] | 15719 [14982, 16471] | 4.15 [3.82, 4.47] | 70.0% [65.3, 74.7] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 22.5% [18.6, 26.7] | 35.6% [30.9, 40.4] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 62.0 [58.5, 65.5] | 14770 [14050, 15505] | 3.83 [3.55, 4.13] | 64.2% [59.2, 69.4] | 5.8% [3.6, 8.3] |

Lineage storage overhead: 1578 bytes per memory item (SQLite file, includes the text-free graph, derivations, tombstones and audit tables).
