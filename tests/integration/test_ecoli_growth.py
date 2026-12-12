"""Synthetic fixture tests only; benchmark data are the original measured workbooks."""

import numpy as np

from bench.experiment import EcoliGrowthDataset, ExperimentConfig
from bench.suites import build_problems
from bench.suites.ecoli_growth import load_curves


def test_ecoli_growth(tmp_path):
    path = tmp_path / "growth.npz"
    x = np.arange(10.0)
    y = np.linspace(0.1, 0.8, 10)
    np.savez_compressed(
        path,
        labels=["a", "b", "c", "flat"],
        conditions=["one", "one", "two", "three"],
        rounds=["Round01", "Round02", "Round01", "Round01"],
        offsets=np.arange(0, 41, 10),
        times=np.tile(x, 4),
        od=np.concatenate([y, y + 0.1, y + 0.2, np.ones(10)]),
    )
    assert set(load_curves(path)) == {"a", "b", "c"}
    cfg = ExperimentConfig(
        name="growth",
        datasets=[EcoliGrowthDataset(kind="ecoli_growth", path=path)],
    )
    problems = build_problems(cfg, np.random.default_rng(42))
    assert len(problems) == 4
    assert len({p.curve for p in problems}) == 2
    assert {p.tags["condition_id"] for p in problems} == {"one", "two"}
    assert [p.pid for p in problems] == [
        p.pid for p in build_problems(cfg, np.random.default_rng(42))
    ]
    for p in problems:
        assert p.ref_mode == "best_found"
        assert p.model.n_linear == 2
        assert p.m == 10 and p.p == 4
        assert all(np.isfinite(p.loss_at(start)) for start in p.starts.values())
