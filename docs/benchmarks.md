# Benchmark

ForgetBench is a seeded, fully synthetic benchmark for deletion in agent memory (see `benchmarks/README.md` for the data, the systems and
the metrics). The table below ran offline with the deterministic fakes, 20 personas x 3 fresh seeds (41-43), with the embedding threshold
(0.70) and judge prompt chosen on a held-out seed. **These are not results with a real model**; see [Real model and embedder](#real-model-and-embedder).

## Results

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.32 [0.27, 0.38] | n/a | n/a |
| B1 + direct vectors | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.42 [0.35, 0.49] | n/a | n/a |
| B2 + direct children | 360 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.54 [0.45, 0.62] | n/a | n/a |
| B3 full input lineage, no rederivation | 360 | 25.1% [21.0, 29.7] | 80.3% [76.1, 84.2] | 96.2% [95.4, 96.9] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.63 [0.55, 0.72] | n/a | n/a |
| ForgetSafe (same seeds) | 360 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 64.7 [61.4, 68.1] | 15014 [14396, 15619] | 3.61 [3.36, 3.87] | 67.2% [62.5, 72.2] | 0.0% [0.0, 0.0] |
| ForgetSafe (native scope) | 360 | 0.0% [0.0, 0.0] | 16.7% [13.1, 20.6] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] | 65.2 [62.0, 68.5] | 14941 [14333, 15508] | 3.65 [3.41, 3.90] | 67.5% [62.5, 72.2] | 0.0% [0.0, 0.0] |
| ForgetSafe (natural language, matched candidates accepted) | 60 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 97.7% [96.5, 98.8] | 2.3% [1.2, 3.5] | 55.1 [53.0, 57.5] | 18601 [17598, 19718] | 2.58 [2.42, 2.74] | 98.3% [95.0, 100.0] | 0.0% [0.0, 0.0] |

![Leak rate against retention](assets/leak_vs_retention.png)
![Cost](assets/cost.png)

* **B0, B1, B2** leave every forgotten fact answerable and every string in the stores.
* **B3** (full input lineage) still leaks 25.1% through context-only contamination and loses a few harmless facts.
* **ForgetSafe** leaked nothing, left no trace by the benchmark's own measure, and kept every harmless fact. No certificate was ever too
  generous: 0 false `VERIFIED` in 780 certificates.
* **Natural-language requests** always asked for confirmation (the confidence never reached 0.85). With the candidates the system itself
  rated as matches accepted, candidate recall was 100% and precision 90%; the extra candidates cost 2.3% over-deletion.
* **Native scope** (supersede included) now leaks 0%. Before the change that also removes restatements of the old value it leaked 16.7%.
* Cost with the fakes: about 65 LLM calls and 15k estimated tokens per forget, about 3.6 s wall time, about 1.6 KB of lineage per item.

### What the certificates said

Certificate accuracy is 67%: agreement with the benchmark's gold label, which calls a deletion clean when the forgotten facts are gone. By scope:

| Scope (same seeds) | VERIFIED | INCOMPLETE | FAILED |
|---|---|---|---|
| item | 0 | 60 | 0 |
| session | 4 | 16 | 40 |
| subject | 59 | 0 | 1 |
| origin | 60 | 0 | 0 |
| user | 60 | 0 | 0 |
| natural language (candidates accepted) | 59 | 1 | 0 |

The disagreements are not false alarms of the same kind. I inspected a sample by hand:

* **item**: the forgotten turn also contained an unrelated fact the user had said elsewhere. The retained copy holds forgotten wording, so
  the certificate is `INCOMPLETE` ("forget them too or confirm that is intended"). There is no way yet to acknowledge such a copy and clear the status.
* **session**: retained sessions restate the forgotten fact ("I still work at ..."), and the agent repeats it when asked. That is a real leak
  of the forgotten value that the gold label does not count, so `FAILED` is right.

Only a handful of cases were checked by hand, so treat the 67% as "stricter than the gold label", not as an error rate.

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

## Real model and embedder

`python -m benchmarks.real --llm MODEL@BASE_URL --embedder st` runs small personas (24 turns, 2 sessions) against any OpenAI-compatible endpoint
and a real sentence-transformer. Results, when run, are in `benchmarks/results/results-real-*.md`. See [Limitations](limitations.md) for what has and
has not been run.

## How the numbers were obtained

Five runs on fresh seeds, because the verifier and the fake judge were fixed after looking at results:

| Run | Seeds | What changed before it |
|---|---|---|
| 1 | 1-3 | original |
| 2 | 11-13 | empty request no longer certifies; person/entity subjects match each other |
| 3 | 21-23 | retained duplicates reported; fuzzy match length floor; fake judge co-occurrence |
| 4 | 31-33 | embedding hits on live items need matching wording; supersede removes restatements; calibration labels near-copies only |
| 5 | 41-43 | fake judge needs the identifying name or code; "my brother" is not an identifying name |

Run 4 showed that the fake judge flagged templated sentences about a different person as leaks, which the trace failures of runs 1-3 had hidden.
The table above is run 5, on seeds nobody had looked at. Earlier runs are kept in `benchmarks/results/`.
