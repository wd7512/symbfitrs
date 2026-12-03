import json

import numpy as np
import pytest

from bench.gate import (
    RULE_COLS,
    _sample,
    _side,
    compare_records,
    merge_gate_shards,
    score_gate,
)


def test_side_is_deterministic_per_group():
    assert _side("mgh/Rosenbrock") == _side("mgh/Rosenbrock")
    sides = {_side(f"suite/model{i}") for i in range(50)}
    assert sides == {"dev", "test"}


def test_sample_spreads_over_groups():
    cases = [(i, 0) for i in range(30)]
    groups = ["a"] * 20 + ["b"] * 5 + ["c"] * 5
    picked = _sample(cases, groups, 6, np.random.default_rng(0))
    got = [groups[i] for i, _ in picked]
    assert sorted(got) == ["a", "a", "b", "b", "c", "c"]


def _fit(ref):
    return {
        "type": "fit", "problem": "p", "dataset": "d", "model": "m", "start": "s",
        "solver": "symbfitrs", "n_nonfinite": 0, "loss0": 1.0, "best_loss": 0.5,
        "hist_t_ms": [0.1], "hist_loss": [0.5], "ref_loss": ref, "ref_mode": "given",
        "gate_mode": "absolute", "gate_target": 0.1, "gate_floor": 1e-20,
    }  # fmt: skip


def test_rules_replace_the_stored_reference(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(_fit(0.0)) + "\n")  # loss 0.5 misses a reference of 0
    assert not score_gate(path, [1.0])["ok_1"].iloc[0]
    rules = score_gate(path, [1.0]).assign(ref_loss=0.45).groupby("problem")[RULE_COLS].first()
    assert score_gate(path, [1.0], rules)["ok_1"].iloc[0]


def _gate_fit(pid, elapsed_ms, best_loss=1e-10):
    return {
        "type": "fit",
        "problem": pid,
        "dataset": "d",
        "model": "m",
        "suite": "nist_strd",
        "start": "s0",
        "solver": "symbfitrs",
        "status": "converged",
        "elapsed_ms": elapsed_ms,
        "n_nonfinite": 0,
        "loss0": 1.0,
        "best_loss": best_loss,
        "hist_t_ms": [elapsed_ms],
        "hist_loss": [best_loss],
        "ref_loss": 0.0,
        "ref_mode": "given",
        "gate_mode": "absolute",
        "gate_target": 1e-6,
        "gate_floor": 1e-20,
    }


def test_merge_gate_shards_and_compare_records(tmp_path):
    meta = {"type": "meta", "n_jobs": 20}
    b0 = tmp_path / "b0.jsonl"
    b1 = tmp_path / "b1.jsonl"
    c0 = tmp_path / "c0.jsonl"
    c1 = tmp_path / "c1.jsonl"
    b_rows = [_gate_fit(f"p{i}", 2.0) for i in range(40)]
    c_rows = [_gate_fit(f"p{i}", 1.5) for i in range(40)]
    for idx, path, rows in (
        (0, b0, b_rows[:20]),
        (1, b1, b_rows[20:]),
        (0, c0, c_rows[:20]),
        (1, c1, c_rows[20:]),
    ):
        records = [{**meta, "shard": [idx, 2]}, *rows, {"type": "end", "completed": 20}]
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    with pytest.raises(ValueError, match="expected 2 shards"):
        merge_gate_shards([b0], tmp_path / "partial.jsonl")
    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text(b1.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="completion marker"):
        merge_gate_shards([b0, truncated], tmp_path / "partial.jsonl")

    b_merged = merge_gate_shards([b0, b1], tmp_path / "b.jsonl")
    c_merged = merge_gate_shards([c0, c1], tmp_path / "c.jsonl")
    res = compare_records(b_merged, c_merged, tier="test", min_speedup=1.05, strict=True)
    assert res.decision == "pass"
    assert res.speedup_geo > 1.2


@pytest.mark.parametrize(
    ("candidate_history", "candidate_times", "regressed"),
    [
        ([10.0], [0.0], True),
        ([10.0, 0.01], [0.0, 101.0], True),
        ([10.0, 0.01], [0.0, 99.0], False),
    ],
)
def test_release_throughput_checks_loss_by_deadline(
    tmp_path, candidate_history, candidate_times, regressed
):
    from bench.release_gate import score_round
    from bench.sprt import DualGateConfig

    base = {
        "type": "fit",
        "solver": "symbfitrs_t1",
        "problem": "p",
        "start": "s",
        "status": "deadline",
        "best_loss": 0.01,
        "hist_t_ms": [0.0, 40.0, 90.0],
        "hist_loss": [10.0, 1.0, 0.01],
    }
    candidate = {
        **base,
        "hist_t_ms": candidate_times,
        "hist_loss": candidate_history,
        "best_loss": min(candidate_history),
    }
    paths = [tmp_path / "base.jsonl", tmp_path / "candidate.jsonl"]
    for path, record in zip(paths, (base, candidate), strict=True):
        rows = [{"type": "meta", "wall_s": {"1": 0.1}}, record, {"type": "end", "completed": 1}]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    failures = []
    _, regressions, times = score_round(
        {"kind": "throughput", "threads": [1], "budgets": [100.0]},
        paths,
        {("p", "s")},
        DualGateConfig(),
        failures,
        deadline_loss_rtol=0.05,
        deadline_clock_rtol=0.05,
    )
    assert not failures
    assert times == {1: 0}
    assert bool(regressions) is regressed
