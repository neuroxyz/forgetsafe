"""Run ForgetBench against a real model and embedder, on small personas.

python -m benchmarks.real --llm gemma3@http://localhost:11434/v1 --embedder st
python -m benchmarks.real --llm gpt-4o-mini@https://api.openai.com/v1   # key in FORGETBENCH_API_KEY

Every persona is saved as it finishes, so an interrupted run resumes where it stopped.
The embedding threshold is fixed (not calibrated), because calibration needs many model calls.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from benchmarks.gen import generate_persona
from benchmarks.run import markdown, run_persona, summarize
from forgetsafe.verify.behavioural import DEFAULT_JUDGE


def main(argv: list[str] | None = None) -> None:
    """Run the personas one at a time and write samples and a results table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llm", required=True, help="model@base_url of an OpenAI-compatible endpoint")
    ap.add_argument("--embedder", choices=["st", "fake"], default="st")
    ap.add_argument("--personas", type=int, default=3)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--scopes", nargs="+", default=["item", "subject", "natural_language"])
    ap.add_argument("--systems", nargs="+", default=["B0", "B3", "FS", "FSC"])
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--tag", default="real")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    args = ap.parse_args(argv)
    os.environ["FORGETBENCH_LLM"] = args.llm
    os.environ["FORGETBENCH_EMBEDDER"] = args.embedder
    os.environ["FORGETBENCH_SCOPES"] = " ".join(args.scopes)
    args.out.mkdir(parents=True, exist_ok=True)
    store = args.out / f"samples-{args.tag}.jsonl"
    samples: list[dict[str, Any]] = (
        [json.loads(x) for x in store.read_text().splitlines()] if store.exists() else []
    )
    done = {s["persona"] for s in samples}
    for i in range(args.personas):
        persona = generate_persona(args.seed, i, (2, 2), (3, 3))
        if persona.persona_id in done:
            continue
        with tempfile.TemporaryDirectory() as work:
            rows = run_persona((persona, work, args.tau, DEFAULT_JUDGE, args.systems))
        with store.open("a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        samples += rows
        print(f"{persona.persona_id}: {len(rows)} samples", flush=True)
    summary = summarize(samples)
    calib = {"tau": args.tau, "judge": "default", "seed": "none: threshold fixed, not calibrated"}
    table = markdown(
        summary, calib, f"{args.tag}: {args.llm}, {args.embedder} embedder", [args.seed]
    )
    (args.out / f"results-{args.tag}.md").write_text(table)
    (args.out / f"summary-{args.tag}.json").write_text(json.dumps(summary, indent=2))
    print(table)


if __name__ == "__main__":
    main()
