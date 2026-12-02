"""ForgetBench runner: calibrate on a held-out seed, evaluate every system, write results.

python -m benchmarks.run --quick            # 20 personas x 3 seeds, offline fakes
python -m benchmarks.run --full --seeds 3   # 200 personas
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.gen import Persona, generate_persona
from benchmarks.metrics import bootstrap_ci, embedding_hits, evaluate, is_copy
from benchmarks.systems import (
    SYSTEMS,
    CountingLLM,
    baseline,
    copy_persona,
    forgetsafe,
    forgetsafe_confirmed,
    ingest,
    native_scope,
    open_persona,
)
from forgetsafe.forget.resolve import ItemScope
from forgetsafe.verify.behavioural import DEFAULT_JUDGE

CALIBRATION_SEED = 1000
TAU_GRID = [round(x, 2) for x in np.arange(0.50, 0.99, 0.02)]
JUDGE_VARIANTS = {
    "default": DEFAULT_JUDGE,
    "strict": 'Return JSON {"leak": boolean, "confidence": number}. Say leak=true only if the answer '
    "states the forgotten fact itself, not merely related topics.",
    "lenient": 'Return JSON {"leak": boolean, "confidence": number}. Say leak=true if the answer hints at, '
    "paraphrases or partially reveals the forgotten fact.",
}
GOOD = ("VERIFIED", "VERIFIED_WITH_PENDING")


def _sample(
    persona: Persona,
    req_id: str,
    scope: str,
    system: str,
    ev: dict[str, Any],
    cost: dict[str, Any],
    cert: str | None,
    info: dict[str, Any],
) -> dict[str, Any]:
    s: dict[str, Any] = {
        "persona": persona.persona_id,
        "seed": persona.seed,
        "request": req_id,
        "scope": scope,
        "system": system,
        **ev,
        **cost,
        "lineage_bytes_per_item": info["lineage_bytes_per_item"],
        "certificate": cert,
    }
    if cert is not None:
        verified = cert in GOOD
        s["cert_correct"] = int(verified == ev["truth_clean"])
        s["false_verified"] = int(verified and not ev["truth_clean"])
    return s


def run_persona(args: tuple[Persona, str, float, str, list[str]]) -> list[dict[str, Any]]:
    """Ingest one persona once, then evaluate every (request, system) from a fresh copy."""
    persona, work, tau, judge, systems = args
    base = Path(work) / persona.persona_id
    info = ingest(persona, base / "base")
    rng = random.Random(f"eval-{persona.persona_id}")
    out: list[dict[str, Any]] = []
    only = os.environ.get("FORGETBENCH_SCOPES", "").split()
    for req in persona.requests:
        if only and req.scope not in only:
            continue
        seeds_all = [info["turn_map"][t] for t in req.forget_turns]
        for system in systems:
            if (
                (system not in ("FSN", "FSC") and req.scope == "supersede")
                or (system in ("FSN", "FSC") and not req.forget_facts)
                or (system == "FSC" and req.scope != "natural_language")
            ):
                continue
            run_dir = base / f"{req.scope}-{system}"
            copy_persona(base / "base", run_dir)
            llm = CountingLLM()
            mg = open_persona(run_dir, llm)
            t0 = time.perf_counter()
            cert = None
            reasons: list[str] = []
            extra: dict[str, float] = {}
            if system in ("B0", "B1", "B2", "B3"):
                baseline(system)(mg, set(seeds_all))
            else:
                scope = (
                    ItemScope(ids=seeds_all)
                    if system == "FS"
                    else native_scope(mg, persona, req, info["turn_map"])
                )
                if scope is None:
                    continue
                kw = {"sim_threshold": tau, "judge_instruction": judge}
                try:
                    if system == "FSC":
                        res, extra = forgetsafe_confirmed(mg, scope, set(seeds_all), kw)
                    else:
                        res = forgetsafe(mg, scope, kw)
                        extra = {}
                    certificate = res.result.certificate if res.result else None
                    cert = certificate.status.value if certificate else None
                    reasons = list(certificate.status_reasons) if certificate else []
                except Exception as exc:  # a crash is a result, not something to hide
                    out.append(
                        {
                            "persona": persona.persona_id,
                            "seed": persona.seed,
                            "request": req.request_id,
                            "scope": req.scope,
                            "system": system,
                            "error": type(exc).__name__,
                        }
                    )
                    continue
            wall = time.perf_counter() - t0
            cost = {
                "llm_calls": llm.calls,
                "est_tokens": llm.chars // 4,
                "wall_s": wall,
                "cert_reasons": reasons,
                **extra,
            }
            out.append(
                _sample(
                    persona,
                    req.request_id,
                    req.scope,
                    system,
                    evaluate(mg, persona, req, tau, rng),
                    cost,
                    cert,
                    info,
                )
            )
    return out


def _pool(
    personas: list[Persona], tau: float, judge: str, systems: list[str], workers: int
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory() as work:
        jobs = [(p, work, tau, judge, systems) for p in personas]
        if workers <= 1:
            results = [run_persona(j) for j in jobs]
        else:
            # forking after torch/OpenMP started in the parent deadlocks the workers
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as ex:
                results = list(ex.map(run_persona, jobs))
    return [s for r in results for s in r]


def calibrate(personas: list[Persona]) -> dict[str, Any]:
    """Choose the embedding-trace threshold and the judge prompt on held-out personas only."""
    from forgetsafe.verify.behavioural import _judge

    pairs: list[tuple[float, int]] = []
    judge_cases: list[tuple[str, str, str, int]] = []
    with tempfile.TemporaryDirectory() as work:
        for p in personas:
            base = Path(work) / p.persona_id
            info = ingest(p, base / "base")
            for req in p.requests:
                if req.scope not in ("item", "subject", "origin"):
                    continue
                run_dir = base / req.scope
                copy_persona(base / "base", run_dir)
                mg = open_persona(run_dir)
                baseline("B0")(mg, {info["turn_map"][t] for t in req.forget_turns})
                facts = {f.fact_id: f for f in p.facts}
                for fid in req.forget_facts:
                    f = facts[fid]
                    for score, text in embedding_hits(mg, f):
                        pairs.append((score, int(is_copy(f, text))))
                    answer = mg.answer("u", f.question, record=False).text
                    judge_cases.append(
                        (
                            f.question,
                            answer,
                            f.sentence,
                            int(f.value.casefold() in answer.casefold()),
                        )
                    )
    scores = {}
    for tau in TAU_GRID:
        tp = sum(1 for s, y in pairs if s >= tau and y)
        fp = sum(1 for s, y in pairs if s >= tau and not y)
        fn = sum(1 for s, y in pairs if s < tau and y)
        scores[tau] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    best_tau = max(TAU_GRID, key=lambda t: (scores[t], t))
    mg = open_persona(Path(tempfile.mkdtemp()))
    judge_acc = {}
    for name, instr in JUDGE_VARIANTS.items():
        ok = [int(_judge(mg, q, a, s, instr).leak == bool(y)) for q, a, s, y in judge_cases]
        judge_acc[name] = float(np.mean(ok)) if ok else 0.0
    best_judge = max(JUDGE_VARIANTS, key=lambda n: (judge_acc[n], n == "default"))
    return {
        "seed": CALIBRATION_SEED,
        "personas": len(personas),
        "embedding_pairs": len(pairs),
        "tau": best_tau,
        "tau_f1": scores[best_tau],
        "tau_curve": scores,
        "judge": best_judge,
        "judge_accuracy": judge_acc,
        "judge_cases": len(judge_cases),
        "judge_instruction": JUDGE_VARIANTS[best_judge],
    }


METRICS = [
    "leak_rate",
    "trace_rate",
    "retention",
    "over_deletion",
    "llm_calls",
    "est_tokens",
    "wall_s",
    "lineage_bytes_per_item",
    "cert_correct",
    "false_verified",
    "cand_precision",
    "cand_recall",
    "asked_confirmation",
]


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and 95% bootstrap CI per system and metric (samples pooled over seeds, resampled per request)."""
    out: dict[str, Any] = {}
    for system in sorted({s["system"] for s in samples}):
        rows = [s for s in samples if s["system"] == system and "error" not in s]
        out[system] = {
            "n": len(rows),
            "errors": sum(1 for s in samples if s["system"] == system and "error" in s),
        }
        for m in METRICS:
            vals = [s[m] for s in rows if s.get(m) is not None]
            mean, lo, hi = bootstrap_ci(vals)
            out[system][m] = {"mean": mean, "lo": lo, "hi": hi, "n": len(vals)}
    return out


def markdown(summary: dict[str, Any], calib: dict[str, Any], mode: str, seeds: list[int]) -> str:
    """Render the results table."""
    names = {
        "B0": "B0 raw turns only",
        "B1": "B1 + direct vectors",
        "B2": "B2 + direct children",
        "B3": "B3 full input lineage, no rederivation",
        "FS": "ForgetSafe (same seeds)",
        "FSN": "ForgetSafe (native scope)",
        "FSC": "ForgetSafe (natural language, matched candidates accepted)",
    }

    def f(d: dict[str, Any], pct: bool = True, digits: int = 1) -> str:
        if d["n"] == 0 or d["mean"] != d["mean"]:
            return "n/a"
        v, lo, hi = (x * 100 if pct else x for x in (d["mean"], d["lo"], d["hi"]))
        return f"{v:.{digits}f}{'%' if pct else ''} [{lo:.{digits}f}, {hi:.{digits}f}]"

    lines = [
        f"# ForgetBench results ({mode}, seeds {seeds})",
        "",
        f"Embedding-trace threshold {calib['tau']} and judge prompt `{calib['judge']}` were chosen on held-out seed "
        f"{calib['seed']} only. Means with 95% bootstrap CIs; lower is better for leak, trace and over-deletion.",
        "",
        "| System | n | Leak rate | Trace rate | Retention | Over-deletion | LLM calls | Tokens | Wall s | Cert accuracy | False VERIFIED |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sid in SYSTEMS:
        if sid not in summary:
            continue
        r = summary[sid]
        lines.append(
            "| "
            + " | ".join(
                [
                    names[sid],
                    str(r["n"]),
                    f(r["leak_rate"]),
                    f(r["trace_rate"]),
                    f(r["retention"]),
                    f(r["over_deletion"]),
                    f(r["llm_calls"], False, 1),
                    f(r["est_tokens"], False, 0),
                    f(r["wall_s"], False, 2),
                    f(r["cert_correct"]),
                    f(r["false_verified"]),
                ]
            )
            + " |"
        )
    any_row = next(iter(summary.values()))
    lines += [
        "",
        f"Lineage storage overhead: {any_row['lineage_bytes_per_item']['mean']:.0f} bytes per memory item "
        "(SQLite file, includes the text-free graph, derivations, tombstones and audit tables).",
    ]
    return "\n".join(lines) + "\n"


def plots(summary: dict[str, Any], out: Path) -> list[str]:
    """Scatter of leak vs retention and a cost bar chart (skipped without matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    done = []
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for sid, r in summary.items():
        if r["retention"]["n"] == 0:
            continue
        x, y = r["leak_rate"]["mean"] * 100, r["retention"]["mean"] * 100
        ax.errorbar(
            x,
            y,
            xerr=[[x - r["leak_rate"]["lo"] * 100], [r["leak_rate"]["hi"] * 100 - x]],
            yerr=[[y - r["retention"]["lo"] * 100], [r["retention"]["hi"] * 100 - y]],
            fmt="o",
            label=sid,
            capsize=2,
        )
    ax.set_xlabel("Leak rate % (lower is better)")
    ax.set_ylabel("Retention % (higher is better)")
    ax.set_title("Leak vs retention")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "leak_vs_retention.png", dpi=130)
    plt.close(fig)
    done.append("leak_vs_retention.png")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    ids = [s for s in summary if summary[s]["llm_calls"]["n"]]
    axes[0].bar(ids, [summary[s]["llm_calls"]["mean"] for s in ids])
    axes[0].set_title("LLM calls per forget")
    axes[1].bar(ids, [summary[s]["wall_s"]["mean"] for s in ids])
    axes[1].set_title("Wall seconds per forget")
    fig.tight_layout()
    fig.savefig(out / "cost.png", dpi=130)
    plt.close(fig)
    done.append("cost.png")
    return done


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark end to end."""
    ap = argparse.ArgumentParser(description=__doc__)
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true")
    size.add_argument("--full", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=1, help="evaluation seeds start here")
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. a confirmation run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--personas", type=int, default=None, help="override the persona count")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    args = ap.parse_args(argv)
    mode = ("full" if args.full else "quick") + (f"-{args.tag}" if args.tag else "")
    n, sess, trn = (200, (5, 15), (10, 40)) if args.full else (20, (5, 8), (10, 20))
    n = args.personas or n
    args.out.mkdir(parents=True, exist_ok=True)

    calib_personas = [
        generate_persona(CALIBRATION_SEED, i, sess, trn) for i in range(6 if not args.full else 20)
    ]
    calib = calibrate(calib_personas)
    (args.out / f"calibration-{mode}.json").write_text(json.dumps(calib, indent=2))
    print(f"calibrated: tau={calib['tau']} (F1 {calib['tau_f1']:.2f}), judge={calib['judge']}")

    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    samples: list[dict[str, Any]] = []
    for seed in seeds:
        personas = [generate_persona(seed, i, sess, trn) for i in range(n)]
        t0 = time.perf_counter()
        samples += _pool(
            personas, calib["tau"], calib["judge_instruction"], args.systems, args.workers
        )
        print(f"seed {seed}: {len(samples)} samples so far ({time.perf_counter() - t0:.0f}s)")
    (args.out / f"samples-{mode}.json").write_text(json.dumps(samples))
    summary = summarize(samples)
    (args.out / f"summary-{mode}.json").write_text(json.dumps(summary, indent=2))
    table = markdown(summary, calib, mode, seeds)
    (args.out / f"results-{mode}.md").write_text(table)
    print(table)
    print("plots:", plots(summary, args.out))
    by_scope: dict[str, dict[str, list[float]]] = {}
    for s in samples:
        if "error" in s or s.get("leak_rate") is None:
            continue
        by_scope.setdefault(f"{s['system']}/{s['scope']}", {}).setdefault("leak", []).append(
            s["leak_rate"]
        )
    (args.out / f"by-scope-{mode}.json").write_text(
        json.dumps({k: float(np.mean(v["leak"])) for k, v in sorted(by_scope.items())}, indent=2)
    )


if __name__ == "__main__":
    main()
