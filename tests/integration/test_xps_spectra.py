"""Synthetic unit fixture for the loader and equations, never empirical evidence."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from bench.experiment import ExperimentConfig, XpsDataset
from bench.suites import build_problems
from bench.suites.xps_spectra import equation, load_curves


def test_xps_models(tmp_path):
    x = np.linspace(10, 20, 101)
    csv = tmp_path / "spectrum.csv"
    pd.DataFrame({"energy_ev": x, "intensity": 2 + np.exp(-(x - 15)**2)}).to_csv(
        csv, index=False
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": 1,
        "source_doi": "test fixture",
        "license": "CC-BY-4.0",
        "spectra": [{
            "id": "test",
            "file": csv.name,
            "source_member": "synthetic fixture",
            "sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        }],
    }))
    cfg = ExperimentConfig(
        name="test",
        datasets=[XpsDataset(kind="xps_spectra", path=manifest, peak_counts=[1, 8])],
    )
    ps = build_problems(cfg, np.random.default_rng(42))
    assert len(ps) == 6
    assert sorted(p.p for p in ps) == [5, 5, 6, 26, 26, 34]
    for p in ps:
        assert p.m == 101
        assert all(np.isfinite(p.loss_at(s)) for s in p.starts.values())
    _, names, linear = equation(8, "pseudo_voigt")
    assert len(names) == 34 and len(linear) == 18
    csv.write_text("corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_curves(manifest)
