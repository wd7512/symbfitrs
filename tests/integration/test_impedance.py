"""Source integrity, independent complex predictions and fixed reference."""

from pathlib import Path

import numpy as np

from bench.experiment import ImpedanceDataset
from bench.suites.impedance import build, read_source

ROOT = Path(__file__).resolve().parents[2] / "bench" / "fixtures" / "impedance"


def test_measured_impedance():
    spec = ImpedanceDataset(kind="impedance", path=ROOT)
    problems = build(spec, np.random.default_rng(42))
    assert len(problems) == 25
    assert sum(p.ref_mode == "given" for p in problems) == 12
    assert sum(p.ref_mode == "best_found" for p in problems) == 13
    assert all(p.ref_params is None for p in problems)
    assert all(np.isfinite(p.loss_at(t)) for p in problems for t in p.starts.values())
    for pb in problems:
        if pb.ref_mode == "given":
            a = pb.model.jacobian(np.zeros(pb.p)) * pb.weights[:, None]
            y = pb.y * pb.weights
            beta, *_ = np.linalg.lstsq(a, y, rcond=None)
            np.testing.assert_allclose(
                pb.ref_loss, np.sum((a @ beta - y) ** 2) / (pb.m / 2), rtol=1e-10, atol=1e-14
            )
        elif pb.model_name.startswith("free_"):
            theta = pb.starts["estimate"]
            k = (pb.p - 2) // 2
            w = pb.model.x[: pb.m // 2, 0]
            z = theta[0] + 1j * w * theta[1]
            for j in range(k):
                z += theta[2 + j] / (1 + 1j * w * np.exp(theta[2 + k + j]))
            np.testing.assert_allclose(pb.model.predict(theta), np.r_[z.real, z.imag], atol=1e-12)
        else:
            f, _ = read_source(ROOT / "rlc_circuit.json")
            r, l, c = np.exp(pb.starts["estimate"])
            w = 2 * np.pi * f
            z = (r + 1j * w * l) / (1 + 1j * w * c * (r + 1j * w * l))
            np.testing.assert_allclose(
                pb.model.predict(pb.starts["estimate"]), np.r_[z.real, z.imag], atol=1e-12
            )
