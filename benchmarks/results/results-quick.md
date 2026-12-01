# ForgetBench results (quick, seeds [1, 2, 3])

Embedding-trace threshold 0.5 and judge prompt `default` were chosen on held-out seed 1000 only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.44 [0.37, 0.51] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.56 [0.47, 0.65] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.73 [0.62, 0.84] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 20.4% [16.5, 24.4] | 79.7% [75.6, 83.9] | 95.3% [94.5, 96.1] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.86 [0.75, 0.97] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 35.1% [30.5, 39.8] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 64.9 [61.6, 68.3] | 14965 [14400, 15543] | 4.85 [4.55, 5.16] | 72.2% [67.2, 76.7] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 21.7% [17.8, 25.8] | 35.1% [30.5, 39.8] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 61.9 [58.4, 65.5] | 14207 [13659, 14777] | 4.67 [4.36, 4.98] | 67.2% [62.2, 72.2] | 5.0% [3.1, 7.5] |

Lineage storage overhead: 1586 bytes per memory item (SQLite file, includes the text-free graph, derivations, tombstones and audit tables).
