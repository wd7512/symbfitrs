"""Integrity checks for the compact pre-release gate workload."""

from pathlib import Path

import numpy as np
import pytest

from bench.gate.workload import build_compact_workload

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / "data" / "external"
REQUIRED = (
    EXTERNAL / "nist" / "Misra1a.dat",
    EXTERNAL / "fitbenchmarking" / "examples" / "benchmark_problems",
    EXTERNAL / "stringer2019" / "gratings.npz",
)


@pytest.mark.skipif(
    not all(path.exists() for path in REQUIRED),
    reason="requires the bundled fixtures (uv run -m bench.prepare)",
)
def test_compact_workload_integrity():
    rows = build_compact_workload()

    assert len(rows) == 2769  # 1536 + 6 + 1 + 103 + 54 + 69 + 500 + 500
    ids = [row["id"] for row in rows]
    assert len(set(ids)) == len(ids)
    assert "weighted/linear-cancellation" in ids

    expected_prefixes = {
        "compact_scale/": 300,
        "shapes/": 200,
        "stringer2019/": 500,
    }
    for prefix, count in expected_prefixes.items():
        selected = [row for row in rows if row["id"].startswith(prefix)]
        assert len(selected) == count
    shapes = [row for row in rows if row["id"].startswith("shapes/")]
    assert {row["id"].split("/")[1] for row in shapes} == {
        "lorentzian",
        "pseudo_voigt",
        "hill",
        "gompertz",
        "substrate_inhibition",
        "chirp",
        "am_carrier",
        "power_product",
        "ridge",
        "interaction",
    }

    for row in rows:
        x = np.asarray(row["x"], dtype=float)
        y = np.asarray(row["y"], dtype=float)
        p0 = np.asarray(row["p0"], dtype=float)
        assert x.ndim in (1, 2) and x.size > 0
        assert y.ndim == 1 and y.size > 0
        assert x.shape[-1] == y.size
        assert p0.ndim == 1 and p0.size > 0
        assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(p0).all()
        assert np.isfinite(row["target_loss"]) and row["target_loss"] >= 0
        assert np.isfinite(row["budget_ms"]) and row["budget_ms"] > 0
