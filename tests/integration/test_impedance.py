"""Source integrity, independent complex predictions and fixed reference."""

from pathlib import Path

import numpy as np
import pytest

from bench.experiment import ImpedanceDataset
from bench.suites.impedance import build, parse_source, read_source

ROOT = Path(__file__).resolve().parents[2] / "bench" / "fixtures" / "impedance"


def test_measured_impedance():
    spec = ImpedanceDataset(kind="impedance", path=ROOT)
    problems = build(spec, np.random.default_rng(42))
    assert len(problems) == 25
    assert sum(p.objective == "fixed" for p in problems) == 12
    assert sum(p.objective == "competitive" for p in problems) == 13
    assert all(p.generating_params is None and p.fitted_params is None for p in problems)
    assert all(np.isfinite(p.loss_at(t)) for p in problems for t in p.starts.values())
    for pb in problems:
        assert pb.denom == pytest.approx(0.5)
        if pb.objective == "fixed":
            assert all(pb.ref_loss <= pb.loss_at(t) + 1e-14 for t in pb.starts.values())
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
            r, inductance, c = np.exp(pb.starts["estimate"])
            w = 2 * np.pi * f
            branch_impedance = r + 1j * w * inductance
            z = branch_impedance / (1 + 1j * w * c * branch_impedance)
            np.testing.assert_allclose(
                pb.model.predict(pb.starts["estimate"]), np.r_[z.real, z.imag], atol=1e-12
            )


def test_deterministic_starts():
    spec = ImpedanceDataset(kind="impedance", path=ROOT, relaxation_counts=[1, 4])
    a = build(spec, np.random.default_rng(42))
    b = build(spec, np.random.default_rng(42))
    assert [p.pid for p in a] == [p.pid for p in b]
    for first, second in zip(a, b, strict=True):
        assert first.ref_loss == second.ref_loss
        for name in first.starts:
            np.testing.assert_array_equal(first.starts[name], second.starts[name])


def test_source_errors(tmp_path):
    path = tmp_path / "Samsung_pointwise.csv"
    with pytest.raises(FileNotFoundError, match="bench/IMPEDANCE.md"):
        read_source(path)
    path.write_text("corrupted")
    with pytest.raises(ValueError, match="blob mismatch"):
        read_source(path)
    with pytest.raises(ValueError, match="missing CSV columns"):
        parse_source(b"f,ec_re\n1,2\n", path.name)
    with pytest.raises(ValueError, match="missing JSON fields"):
        parse_source(b'{"class_":"Impedance","f":[]}', "rlc_circuit.json")
    with pytest.raises(ValueError, match="identical 1D shapes"):
        parse_source(
            b'{"class_":"Impedance","f":[1,2],"z_real":[1],"z_imag":[1]}',
            "rlc_circuit.json",
        )
    with pytest.raises(ValueError, match="fewer than 32"):
        parse_source(b"f,ec_re,ec_im\n1,2,3\n", path.name)
    for rows, match in (
        (["1,2,3"] * 32, "duplicate"),
        ([f"{j},2,3" for j in range(32)], "nonpositive"),
        ([f"{j + 1},0,0" for j in range(32)], "zero impedance"),
        ([f"{j + 1},nan,3" for j in range(32)], "nonfinite"),
    ):
        raw = ("f,ec_re,ec_im\n" + "\n".join(rows)).encode()
        with pytest.raises(ValueError, match=match):
            parse_source(raw, path.name)
