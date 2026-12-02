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

One persona (24 turns, 2 sessions, seed 61) was run against a hosted model, `gpt-5.6-luna` through the OpenAI API, with the real
`all-MiniLM-L6-v2` embedder, on item, subject and natural-language requests. The embedding threshold is fixed at 0.70, not calibrated.
**One persona gives no statistics.** It shows whether the pipeline works with a real model and what breaks.

| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 raw turns only | 3 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 86.9% [85.7, 87.5] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.02 [0.02, 0.02] | n/a | n/a |
| B3 full input lineage, no rederivation | 3 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 86.9% [85.7, 87.5] | 0.0% [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 [0, 0] | 0.07 [0.06, 0.08] | n/a | n/a |
| ForgetSafe (same seeds) | 3 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 86.9% [85.7, 87.5] | 0.0% [0.0, 0.0] | 53.7 [50.0, 61.0] | 17071 [16837, 17405] | 86.86 [81.16, 98.23] | 66.7% [0.0, 100.0] | 0.0% [0.0, 0.0] |
| ForgetSafe (natural language, matched candidates accepted) | 1 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 87.5% [87.5, 87.5] | 0.0% [0.0, 0.0] | 52.0 [52.0, 52.0] | 17739 [17739, 17739] | 88.09 [88.09, 88.09] | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] |

What the real model changed, request by request (certificate for the same persona, same deletion):

| Request | First run | After the entity-prompt fix and judge v1 | Final |
|---|---|---|---|
| item | `FAILED` | `INCOMPLETE` | `INCOMPLETE` |
| subject | `FAILED` | `FAILED` | `VERIFIED` |
| natural language, direct | `FAILED` | `VERIFIED` | `VERIFIED` |
| natural language, candidates accepted | crashed | `FAILED` | `VERIFIED` |

* **The deletion itself held up.** B0 leaked 100%. ForgetSafe leaked 0% with no trace in any store in every run, and retention matched B3.
* **Two bugs only a real model could show.** The entity-extraction prompt for natural-language and probe requests never stated the JSON shape, so
  the model invented its own key and the request crashed; all three entity prompts now share one instruction with a test. Separately, the
  behavioural judge flagged answers that deny or correct the forgotten fact ("No, you live in Halvard") as leaks, which turned clean deletions into `FAILED`.
* **Judge measurement** (38 hand-labelled answers, 4 repeats each, 152 verdicts): the earlier prompt got 145 right, the final prompt 152. On the exact answers that
  had failed certificates, false alarms fell from 4/20 and 8/20 to 0/20, and a hedged real leak was caught 20/20 instead of 17/20. A leak verdict now also needs 2 of 3 votes.
  The prompt's worked examples were chosen after seeing failures; a first version overlapped a test case and was replaced with different content before measuring.
* **Stability:** the same subject deletion repeated 5 times from identical state was `VERIFIED` 4 of 5 times with the earlier prompt (one false alarm on a correction answer) and 5 of 5 with the final prompt.
* **Still weak:** the item request is `INCOMPLETE` because six retained items hold wording from the forgotten turn (the user restated it), so it needs a person's decision. Each forget took 80 to
  100 seconds because the checks make about 50 sequential calls. B3 did not leak on this persona, unlike the offline runs (25%), which one persona cannot explain.
* **Not covered:** one model. The judge prompt was tuned against `gpt-5.6-luna`; check another model with `python -m benchmarks.judge_check --llm MODEL@URL`. Local 1.5B and 4B models were too slow
  or too weak to finish a run here.

To repeat it: `python -m benchmarks.real --llm MODEL@BASE_URL --embedder st` with the key in `FORGETBENCH_API_KEY`.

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
