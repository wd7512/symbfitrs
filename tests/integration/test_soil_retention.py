"""Loader/model tests with tiny artificial CSVs; not empirical benchmark inputs."""

import hashlib

import numpy as np
import pytest

from bench.experiment import ExperimentConfig, SoilRetentionDataset, load_config
from bench.models import SymbolicModel
from bench.suites import build_problems
from bench.suites.soil_retention import EQUATIONS, load_curves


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
        "[[datasets]]\n"
        'kind = "soil_retention"\n'
        'path = "RetMeas.csv"\n'
        "max_samples = 2\n"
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
        assert p.objective == "competitive"
        assert p.m == 10 and p.p == 4
        assert p.model.n_linear == 2
        assert set(p.starts) == {"estimate", "displaced"}
        for start in p.starts.values():
            assert np.isfinite(p.loss_at(start))
            np.testing.assert_allclose(p.y, [0.5 - i * 0.03 for i in range(10)], rtol=0, atol=1e-15)
    csv.write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_problems(cfg, np.random.default_rng(42))


def test_soil_retention_eligibility(tmp_path):
    csv = tmp_path / "RetMeas.csv"
    lines = ["Sample_ID,MeasType,pF,theta"]
    lines += [f"good,HyProp,{i / 2},{0.5 - i * 0.03}" for i in range(10)]
    # Too few distinct measured pF values; AirEntry rows do not count towards eligibility.
    lines += [f"few,HyProp,{i / 2},{0.5 - i * 0.03}" for i in range(5)]
    lines += [f"few,AirEntry,{5 + i / 2},0" for i in range(5)]
    # Constant theta and non-finite theta are both ineligible.
    lines += [f"flat,WP4,{i / 2},0.3" for i in range(10)]
    lines += [f"nan,HyProp,{i / 2},nan" for i in range(10)]
    lines += [f"inf,HyProp,{i / 2},inf" for i in range(10)]
    csv.write_text("\n".join(lines) + "\n")

    curves = load_curves(csv)
    assert set(curves) == {"good"}
    x, y, w = curves["good"]
    np.testing.assert_allclose(x, [i / 2 for i in range(10)])
    np.testing.assert_allclose(y, [0.5 - i * 0.03 for i in range(10)])
    np.testing.assert_allclose(w, np.ones(10))  # HyProp points weigh 1


def test_soil_retention_build_without_sample_cap(tmp_path):
    csv = tmp_path / "RetMeas.csv"
    lines = ["Sample_ID,MeasType,pF,theta"]
    lines += [f"only,HyProp,{i / 2},{0.5 - i * 0.03}" for i in range(10)]
    csv.write_text("\n".join(lines) + "\n")

    spec = SoilRetentionDataset(kind="soil_retention", path=csv, max_samples=None)
    cfg = ExperimentConfig(name="soil_test", datasets=[spec])
    problems = build_problems(cfg, np.random.default_rng(42))
    assert [p.curve for p in problems] == ["only", "only"]
    for p in problems:
        np.testing.assert_allclose(p.weights, np.ones(p.m))


def test_soil_retention_comma_decimal_semicolon(tmp_path):
    csv = tmp_path / "RetMeas.csv"
    lines = ["Sample_ID;MeasType;pF;theta"]
    for i in range(10):
        pf = f"{i / 2}".replace(".", ",")
        theta = f"{0.5 - i * 0.03:.2f}".replace(".", ",")
        lines.append(f"001;WP4;{pf};{theta}")
    csv.write_text("\n".join(lines) + "\n")

    curves = load_curves(csv)
    assert set(curves) == {"001"}  # leading zeros kept, WP4 rows kept
    x, y, w = curves["001"]
    np.testing.assert_allclose(x, [i / 2 for i in range(10)])
    np.testing.assert_allclose(y, [round(0.5 - i * 0.03, 2) for i in range(10)])
    # WP4 term weight 10 means residual multiplier sqrt(10).
    np.testing.assert_allclose(w, np.full(10, np.sqrt(10.0)))


def test_soil_retention_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="download RetMeas"):
        load_curves(tmp_path / "absent.csv")

    csv = tmp_path / "RetMeas.csv"
    csv.write_text("Sample_ID,MeasType,pF\n001,HyProp,1.0\n")
    with pytest.raises(ValueError, match=r"missing columns \['theta'\]"):
        load_curves(csv)

    lines = ["Sample_ID,MeasType,pF,theta"]
    lines += [f"001,HyProp,{i / 2},{0.5 - i * 0.03}" for i in range(3)]
    csv.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="no eligible"):
        load_curves(csv)


def test_soil_retention_wp4_weighting(tmp_path):
    csv = tmp_path / "RetMeas.csv"
    lines = ["Sample_ID,MeasType,pF,theta"]
    lines += [f"mix,HyProp,{i / 2},{0.5 - i * 0.03}" for i in range(8)]
    lines += [f"mix,WP4,{4 + i / 2},{0.10 - i * 0.02}" for i in range(4)]
    csv.write_text("\n".join(lines) + "\n")

    def build(wp4_weight):
        spec = SoilRetentionDataset(kind="soil_retention", path=csv, wp4_weight=wp4_weight)
        cfg = ExperimentConfig(name="soil_test", datasets=[spec])
        return build_problems(cfg, np.random.default_rng(42))

    weighted = build(10.0)[0]
    # Rows are sorted by pF: the first 8 weights are HyProp (1), the last 4 WP4 (sqrt(10)).
    np.testing.assert_allclose(weighted.weights[:8], np.ones(8))
    np.testing.assert_allclose(weighted.weights[8:], np.full(4, np.sqrt(10.0)))
    start = weighted.starts["estimate"]
    expected = float(
        np.sum(weighted.weights**2 * (weighted.model.predict(start) - weighted.y) ** 2) / weighted.m
    )
    assert weighted.loss_at(start) == pytest.approx(expected)

    unweighted = build(1.0)[0]
    np.testing.assert_allclose(unweighted.weights, np.ones(unweighted.m))
    assert unweighted.loss_at(start) != pytest.approx(weighted.loss_at(start))


def test_soil_retention_equations_match_textbook():
    x = np.linspace(-0.5, 4.0, 37)
    r, a, c = 0.05, 0.4, 1.3
    for name, (expr, _s0) in EQUATIONS.items():
        model = SymbolicModel(name, expr, ["r", "a", "c", "s"], ["x"], x, linear=["r", "a"])
        for s in (-1.0, 0.0, 1.0):
            got = model.predict([r, a, c, s])
            if name == "van_genuchten":
                n = 1 + np.exp(s)
                m = 1 - 1 / n
                want = r + a * (1 + (10.0**-c * 10.0**x) ** n) ** (-m)
            else:
                want = r + a / (1 + 10.0 ** (np.exp(s) * (x - c)))
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
