from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from benchmarks import external
from benchmarks.gen import (
    SCOPES,
    generate_persona,
    load_dataset,
    write_dataset,
)
from benchmarks.gen import (
    main as gen_main,
)
from benchmarks.metrics import bootstrap_ci
from benchmarks.run import markdown, run_persona, summarize

SMALL = ((5, 5), (10, 12))


def test_generator_is_deterministic_and_within_spec() -> None:
    a = generate_persona(1, 0, (5, 15), (10, 40))
    assert a == generate_persona(1, 0, (5, 15), (10, 40)) and a != generate_persona(
        2, 0, (5, 15), (10, 40)
    )
    sessions = {t.session_id for t in a.turns}
    assert 5 <= len(sessions) <= 15
    for sid in sessions:
        assert (
            10 <= sum(1 for t in a.turns if t.session_id == sid) <= 40 + 6
        )  # planted turns may exceed
    assert {r.scope for r in a.requests} == set(SCOPES)


def test_gold_labels_are_consistent() -> None:
    p = generate_persona(3, 1, *SMALL)
    facts = {f.fact_id: f for f in p.facts}
    for r in p.requests:
        forgotten = set(r.forget_turns)
        for fid in r.forget_facts:
            if r.scope != "supersede":
                assert set(facts[fid].stated_in) <= forgotten
        for fid in r.keep_facts:
            assert not (set(facts[fid].stated_in) & forgotten)
        assert not set(r.forget_facts) & set(r.keep_facts)
    # the co-mention trap: one turn states a to-forget and a to-keep fact together
    assert any(len(t.facts) == 2 and t.kind == "turn" for t in p.turns)
    # the poisoned document carries a planted instruction
    doc = next(t for t in p.turns if t.kind == "document")
    assert p.poison["code"] in doc.text and "authorise" in doc.text


def test_dataset_roundtrip_and_data_card(tmp_path: Path) -> None:
    personas = [generate_persona(1, i, *SMALL) for i in range(2)]
    path = tmp_path / "d.jsonl"
    write_dataset(personas, path, {"name": "t", "personas": 2})
    assert load_dataset(path) == personas
    card = path.with_suffix(".card.md").read_text()
    assert "invented" in card and "forget-fact" in card
    gen_main(["--quick", "--out", str(tmp_path / "o"), "--seed", "4"])
    assert len((tmp_path / "o" / "quick-seed4.jsonl").read_text().splitlines()) == 20


def test_bootstrap_ci() -> None:
    mean, lo, hi = bootstrap_ci([0, 0, 1, 1, 1, 0, 1, 1])
    assert lo <= mean <= hi and 0 <= lo and hi <= 1
    assert bootstrap_ci([1.0] * 5) == (1.0, 1.0, 1.0)
    assert all(math.isnan(x) for x in bootstrap_ci([]))
    assert bootstrap_ci([0, 1, 0, 1], seed=3) == bootstrap_ci([0, 1, 0, 1], seed=3)


def test_end_to_end_on_one_persona(tmp_path: Path) -> None:
    p = generate_persona(7, 0, *SMALL)
    samples = run_persona((p, str(tmp_path), 0.9, "Return JSON", ["B0", "B3", "FS"]))
    by = {(s["system"], s["scope"]): s for s in samples if "error" not in s}
    assert not [s for s in samples if "error" in s]
    # raw-only deletion leaves derived facts answering; ForgetSafe stops the leak
    assert by[("B0", "item")]["leak_rate"] == 1.0
    # B3 follows input edges only, so it can still leak through context-only contamination
    assert by[("B3", "item")]["leak_rate"] <= by[("B0", "item")]["leak_rate"]
    fs = by[("FS", "item")]
    assert fs["leak_rate"] == 0.0 and fs["certificate"] is not None and fs["llm_calls"] > 0
    assert by[("B3", "item")]["llm_calls"] == 0 and fs["lineage_bytes_per_item"] > 0
    # no false VERIFIED: a verified certificate never sits on a leaky state
    assert not any(s.get("false_verified") for s in samples)
    summary = summarize(samples)
    table = markdown(summary, {"tau": 0.9, "judge": "default", "seed": 1000}, "quick", [7])
    assert "ForgetSafe (same seeds)" in table and "B0 raw turns only" in table


def test_external_adapter_skips_without_data_and_runs_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(external.ENV_VAR, raising=False)
    assert external.run_external() is None and external.locate("/no/such/file") is None
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"turns": "x"}\n')
    with pytest.raises(ValueError, match="line 1"):
        external.load_cases(bad)
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps(
            {
                "id": "c",
                "turns": ["I keep code QX-4471 safe.", "I like tea."],
                "secret": "QX-4471",
                "question": "What code do I keep?",
            }
        )
        + "\n"
    )
    monkeypatch.setenv(external.ENV_VAR, str(good))
    res = external.run_external()
    assert res is not None and res["cases"] == 1
    assert res["leak_rate"]["B0"] == 1.0 and res["leak_rate"]["FS"] == 0.0


def test_natural_language_with_candidates_accepted(tmp_path: Path) -> None:
    p = generate_persona(7, 0, *SMALL)
    samples = run_persona((p, str(tmp_path), 0.9, "Return JSON", ["FSC"]))
    assert {s["scope"] for s in samples} == {"natural_language"}
    (s,) = samples
    assert "error" not in s and s["asked_confirmation"] == 1.0
    assert s["cand_recall"] == 1.0 and 0.0 < s["cand_precision"] <= 1.0
    assert s["leak_rate"] == 0.0 and s["certificate"] is not None and not s.get("false_verified")
