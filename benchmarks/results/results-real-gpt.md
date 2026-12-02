# ForgetBench results (real-gpt: gpt-5.6-luna@https://api.openai.com/v1, st embedder, seeds [61])

Embedding-trace threshold 0.7 and judge prompt `default` were chosen on held-out seed none: threshold fixed, not calibrated only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 3 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 86.9% [85.7, 87.5] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.02 [0.02, 0.02] | n/a | n/a |
| B3 full input lineage, no rederivation | 3 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 86.9% [85.7, 87.5] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.07 [0.06, 0.08] | n/a | n/a |
| ForgetSafe (same seeds) | 3 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 86.9% [85.7, 87.5] | 0.0% [0.0, 0.0] | 53.7 [50.0, 61.0] | 17071 [16837, 17405] | 86.86 [81.16, 98.23] | 66.7% [0.0, 100.0] | 0.0% [0.0, 0.0] |
| ForgetSafe (natural language, matched candidates accepted) | 1 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 87.5% [87.5, 87.5] | 0.0% [0.0, 0.0] | 52.0 [52.0, 52.0] | 17739 [17739, 17739] | 88.09 [88.09, 88.09] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] |

Lineage storage overhead: 2434 bytes per memory item (SQLite file, includes the text-free graph, derivations, tombstones and audit tables).
