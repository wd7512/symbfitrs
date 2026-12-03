"""Release-policy regressions: required benchmark shape and deadline edge cases."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from bench import release_gate
from bench.sprt import DualGateConfig


def _manifest():
    return tomllib.loads(release_gate.MANIFEST.read_text())


def _entry(manifest, name):
    return next(entry for entry in manifest["benchmark"] if entry["name"] == name)


def test_required_benchmark_cannot_be_redefined_as_another_kind():
    manifest = _manifest()
    _entry(manifest, "test").update(kind="eb", suites=["synthetic"])
    with pytest.raises(ValueError, match="must have kind 'gate'"):
        release_gate.validate_manifest(manifest)


def test_required_benchmark_cannot_drop_budgets_or_all_starts():
    manifest = _manifest()
    _entry(manifest, "test").update(budgets=[1.0])
    with pytest.raises(ValueError, match="budgets"):
        release_gate.validate_manifest(manifest)

    manifest = _manifest()
    _entry(manifest, "test").update(all_starts=False)
    with pytest.raises(ValueError, match="all starts"):
        release_gate.validate_manifest(manifest)


def test_required_throughput_cannot_drop_threads():
    manifest = _manifest()
    _entry(manifest, "mgh").update(threads=[1])
    with pytest.raises(ValueError, match="threads"):
        release_gate.validate_manifest(manifest)


def _fit(status, loss, times, losses, wall=1.0):
    return {
        "type": "fit",
        "solver": "symbfitrs_t1",
        "problem": "p",
        "start": "s",
        "status": status,
        "best_loss": loss,
        "hist_t_ms": times,
        "hist_loss": losses,
        "n_nonfinite": 0,
    }


def _deadline_paths(tmp_path, base, cand):
    paths = []
    for name, record in (("base", base), ("cand", cand)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in [
                    {"type": "meta", "wall_s": {"1": 1.0}},
                    record,
                    {"type": "end", "completed": 1},
                ]
            )
        )
        paths.append(path)
    return paths


def test_deadline_final_loss_check_is_not_skipped_by_candidate_overrun(tmp_path):
    paths = _deadline_paths(
        tmp_path,
        _fit("converged", 0.001, [0.0, 101.0], [10.0, 0.001]),
        _fit("deadline", 0.009, [0.0, 120.0], [10.0, 0.009]),
    )
    failures = []
    _, regressions, _ = release_gate.score_round(
        {"kind": "throughput", "threads": [1], "budgets": [100.0]},
        paths,
        {("p", "s")},
        DualGateConfig(),
        failures,
        deadline_loss_rtol=0.05,
        deadline_clock_rtol=0.05,
    )
    assert not failures
    assert ("loss@100ms", ("symbfitrs_t1", "p", "s")) in regressions


def test_deadline_missing_history_fails_closed(tmp_path):
    paths = _deadline_paths(
        tmp_path,
        _fit("deadline", 0.001, [], []),
        _fit("deadline", 0.009, [0.0, 100.0], [10.0, 0.009]),
    )
    failures = []
    release_gate.score_round(
        {"kind": "throughput", "threads": [1], "budgets": [100.0]},
        paths,
        {("p", "s")},
        DualGateConfig(),
        failures,
        deadline_loss_rtol=0.05,
        deadline_clock_rtol=0.05,
    )
    assert any("missing history" in failure for failure in failures)
