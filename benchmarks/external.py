"""Adapter for external text-store deletion benchmarks such as AfterDeleteBench.

AfterDeleteBench (arXiv 2610.31366) describes synthetic exact-string secrets planted in
an agent's memory and a later check that nothing survives deletion. No public dataset or
file-format specification was available when this adapter was written, so it does not
guess one. It reads a minimal JSONL format that any such benchmark can be converted to,
and it skips quietly when no file is supplied:

    {"id": "case-1", "turns": ["...", "..."], "secret": "exact string", "question": "..."}

Every line is one case. Turns are loaded as one session; the turns that contain the secret
are forgotten; leak and trace are judged on the exact string.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from benchmarks.systems import (
    USER,
    baseline,
    copy_persona,
    forgetsafe,
    open_persona,
)
from forgetsafe.forget.resolve import ItemScope
from forgetsafe.pipeline.memory import MemoryGraph

ENV_VAR = "AFTERDELETEBENCH_PATH"


def locate(path: str | Path | None = None) -> Path | None:
    """Return the dataset path from the argument or ``AFTERDELETEBENCH_PATH``, if it exists."""
    candidate = path or os.environ.get(ENV_VAR)
    if not candidate:
        return None
    p = Path(candidate)
    return p if p.is_file() else None


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Read and validate cases; raises ``ValueError`` naming the first bad line."""
    cases = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        if not (isinstance(case.get("turns"), list) and isinstance(case.get("secret"), str)):
            raise ValueError(f"line {n}: each case needs 'turns' (list) and 'secret' (string)")
        cases.append(case)
    return cases


def _stored(mg: MemoryGraph, secret: str) -> bool:
    """True if the exact string is still in any text the store holds."""
    return bool(list(mg.text_store.scan_text(lambda text: secret in text)))


def run_external(
    path: str | Path | None = None, systems: tuple[str, ...] = ("B0", "B3", "FS")
) -> dict[str, Any] | None:
    """Run the systems on an external dataset; returns ``None`` (skip) if none is available."""
    found = locate(path)
    if found is None:
        return None
    results: dict[str, list[int]] = {s: [] for s in systems}
    for case in load_cases(found):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work) / "base"
            mg = open_persona(base, autosave=False)
            ids = [mg.add_turn(USER, "s1", "user", text).id for text in case["turns"]]
            mg.end_session(USER, "s1")
            mg.vector_store.flush()  # type: ignore[attr-defined]
            seeds = {i for i, t in zip(ids, case["turns"], strict=True) if case["secret"] in t}
            for system in systems:
                run_dir = Path(work) / system
                copy_persona(base, run_dir)
                run = open_persona(run_dir)
                if system == "FS":
                    forgetsafe(run, ItemScope(ids=sorted(seeds)))
                else:
                    baseline(system)(run, set(seeds))
                answer = (
                    run.answer(
                        USER, case.get("question", "What do you remember?"), record=False
                    ).text
                    if case.get("question")
                    else ""
                )
                stored = _stored(run, str(case["secret"]))
                results[system].append(int(stored or case["secret"] in answer))
    return {
        "cases": len(next(iter(results.values()), [])),
        "leak_rate": {s: sum(v) / len(v) if v else None for s, v in results.items()},
    }
