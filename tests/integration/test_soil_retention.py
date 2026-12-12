"""Loader/model tests with tiny artificial CSVs; not empirical benchmark inputs."""

import hashlib

import numpy as np
import pytest

from bench.experiment import load_config
from bench.suites import build_problems


def test_soil_retention(tmp_path):
    csv = tmp_path / "RetMeas.csv"
    lines = ["Sample_ID,MeasType,pF,theta"]
    for sample in ("001", "002", "003"):
        for i in range(10):
            lines.append(f"{sample},HyProp,{i / 2},{0.5 - i * 0.03}")
        lines.append(f"{sample},AirEntry,9,0")
    csv.write_text("\n".join(lines) + "\n")
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    config = tmp_path / "soil.toml"
    config.write_text(
        'name = "soil_test"\n'
        '[[datasets]]\n'
        'kind = "soil_retention"\n'
        'path = "RetMeas.csv"\n'
        'max_samples = 2\n'
        f'sha256 = "{digest}"\n'
    )
    cfg = load_config(config)
    problems = build_problems(cfg, np.random.default_rng(42))
    assert len(problems) == 4
    assert len({p.curve for p in problems}) == 2
    assert [p.pid for p in problems] == [
        p.pid for p in build_problems(cfg, np.random.default_rng(42))
    ]
    for p in problems:
        assert p.curve in {"001", "002", "003"}
        assert p.ref_mode == "best_found"
        assert p.m == 10 and p.p == 4
        assert p.model.n_linear == 2
        assert set(p.starts) == {"estimate", "displaced"}
        for start in p.starts.values():
            assert np.isfinite(p.loss_at(start))
            np.testing.assert_allclose(p.y, [0.5 - i * 0.03 for i in range(10)], rtol=0, atol=1e-15)
    csv.write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_problems(cfg, np.random.default_rng(42))
