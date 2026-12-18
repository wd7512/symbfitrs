"""Synthetic fixture tests only; benchmark data are the original measured workbooks."""

import numpy as np
import pandas as pd
import pytest

from bench.experiment import EcoliGrowthDataset, ExperimentConfig
from bench.fetch_ecoli import build_archive
from bench.models import SymbolicModel
from bench.suites import build_problems
from bench.suites.ecoli_growth import EQUATIONS, load_curves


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
        assert p.objective == "competitive"
        assert p.model.n_linear == 2
        assert p.m == 10 and p.p == 4
        assert all(np.isfinite(p.loss_at(start)) for start in p.starts.values())


def _write_archive(path, curves):
    """curves: (label, condition, round, x, y) tuples written as one archive."""
    offsets = [0]
    times, od = [], []
    for _label, _condition, _round, x, y in curves:
        times.extend(x)
        od.extend(y)
        offsets.append(len(times))
    np.savez_compressed(
        path,
        labels=[c[0] for c in curves],
        conditions=[c[1] for c in curves],
        rounds=[c[2] for c in curves],
        offsets=np.asarray(offsets),
        times=np.asarray(times, dtype=float),
        od=np.asarray(od, dtype=float),
    )
    return path


def test_ecoli_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="bench.fetch_ecoli"):
        load_curves(tmp_path / "growth.npz")

    duplicate = _write_archive(
        tmp_path / "duplicate.npz",
        [
            ("a", "one", "Round01", np.arange(10.0), np.linspace(0.1, 0.8, 10)),
            ("a", "two", "Round01", np.arange(10.0), np.linspace(0.1, 0.8, 10)),
        ],
    )
    with pytest.raises(ValueError, match="duplicate curve labels"):
        load_curves(duplicate)

    bad_offsets = tmp_path / "bad.npz"
    np.savez_compressed(
        bad_offsets,
        labels=["a"],
        conditions=["one"],
        rounds=["Round01"],
        offsets=np.asarray([1, 2]),
        times=np.asarray([0.0, 1.0]),
        od=np.asarray([0.1, 0.2]),
    )
    with pytest.raises(ValueError, match="Invalid growth archive"):
        load_curves(bad_offsets)

    no_eligible = _write_archive(
        tmp_path / "flat.npz",
        [
            ("flat", "one", "Round01", np.arange(10.0), np.ones(10)),
            ("few", "two", "Round01", np.arange(5.0), np.linspace(0.1, 0.5, 5)),
        ],
    )
    with pytest.raises(ValueError, match="No eligible"):
        load_curves(no_eligible)


def test_ecoli_eligibility(tmp_path):
    sparse_y = np.linspace(0.1, 0.9, 12)
    sparse_y[2] = np.nan
    sparse_y[5] = np.inf
    path = _write_archive(
        tmp_path / "growth.npz",
        [
            ("good", "one", "Round01", np.arange(10.0), np.linspace(0.1, 0.8, 10)),
            # 10 rows but only 5 distinct times: ineligible.
            (
                "fewdistinct",
                "two",
                "Round01",
                np.tile([0, 1, 2, 3, 4], 2),
                np.linspace(0.1, 0.8, 10),
            ),
            # Non-finite points are dropped before eligibility.
            ("sparsefinite", "three", "Round01", np.arange(12.0), sparse_y),
            # Decreasing trajectories are eligible by design (see bench/ECOLI.md).
            ("decreasing", "four", "Round01", np.arange(10.0), np.linspace(0.8, 0.1, 10)),
            # Duplicate timestamps are retained (and thus double-weighted).
            ("duptimes", "five", "Round01", [0, 0, *range(1, 10)], 0.1 + 0.07 * np.arange(11)),
        ],
    )
    curves = load_curves(path)
    assert set(curves) == {"good", "sparsefinite", "decreasing", "duptimes"}
    assert len(curves["sparsefinite"][2]) == 10
    assert curves["duptimes"][2][:2].tolist() == [0.0, 0.0]


def test_ecoli_cap_one_condition(tmp_path):
    path = _write_archive(
        tmp_path / "growth.npz",
        [
            ("a", "one", "Round01", np.arange(10.0), np.linspace(0.1, 0.8, 10)),
            ("b", "two", "Round01", np.arange(10.0), np.linspace(0.1, 0.8, 10)),
        ],
    )
    assert EcoliGrowthDataset(kind="ecoli_growth", path=path).max_conditions == 20
    spec = EcoliGrowthDataset(kind="ecoli_growth", path=path, max_conditions=1)
    cfg = ExperimentConfig(name="growth", datasets=[spec])
    problems = build_problems(cfg, np.random.default_rng(42))
    assert len(problems) == 2
    assert len({p.tags["condition_id"] for p in problems}) == 1


def test_ecoli_equations_match_textbook():
    x = np.linspace(0.0, 10.0, 41)
    b, a, c, k = 0.1, 0.7, 5.0, 0.5
    centre = 20  # x = 5.0 is grid point 20
    for name, expr in EQUATIONS.items():
        model = SymbolicModel(name, expr, ["b", "a", "c", "s"], ["x"], x, linear=["b", "a"])
        got = model.predict([b, a, c, np.log(k)])
        if name == "logistic":
            want = b + a / (1 + np.exp(-k * (x - c)))
            inflection = b + a / 2
        else:
            want = b + a * np.exp(-np.exp(-k * (x - c)))
            inflection = b + a / np.e
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
        assert got[centre] == pytest.approx(inflection)
        assert np.all(np.diff(got) > 0)  # monotone growth for a > 0
        ends = SymbolicModel(
            name, expr, ["b", "a", "c", "s"], ["x"], np.asarray([-50.0, 50.0]), linear=["b", "a"]
        )
        np.testing.assert_allclose(ends.predict([b, a, c, np.log(k)]), [b, b + a], atol=1e-6)


def test_ecoli_fetcher_build_archive():
    meta = pd.DataFrame(
        {
            "Label": ["Curve1", "Curve2", "Curve3"],
            "Assay ID": ["Round01_A", "Round02_A", "Round01_B"],
            "Condition ID": ["one", "two", "three"],
        }
    )
    frame1 = pd.DataFrame(
        {"Time (h)": [0.0, 1.0, 2.0], "Curve1": [0.1, 0.5, np.nan], "notes": ["x", "y", "z"]}
    )
    frame2 = pd.DataFrame({"Time (h)": [0.0, 1.0], "Curve2": [0.2, 0.9]})
    archive, unmatched = build_archive(meta, [frame1, frame2])
    assert unmatched == 1  # Curve3 has no growth sheet column
    assert archive["labels"].tolist() == ["Curve1", "Curve2"]
    assert archive["conditions"].tolist() == ["one", "two"]
    assert archive["rounds"].tolist() == ["Round01", "Round02"]
    assert archive["offsets"].tolist() == [0, 2, 4]  # NaN point dropped
    np.testing.assert_allclose(archive["times"], [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(archive["od"], [0.1, 0.5, 0.2, 0.9])

    dup_meta = pd.concat([meta, meta.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate metadata"):
        build_archive(dup_meta, [frame1, frame2])

    unknown = frame1.assign(Curve9=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="Unknown or duplicate curve Curve9"):
        build_archive(meta, [unknown, frame2])

    wrong_round_meta = meta.copy()
    wrong_round_meta.loc[0, "Assay ID"] = "Round02_A"
    with pytest.raises(ValueError, match="assigned to wrong round"):
        build_archive(wrong_round_meta, [frame1, frame2])

    with pytest.raises(ValueError, match=r"no 'Time \(h\)' column"):
        build_archive(meta, [frame1.drop(columns=["Time (h)"]), frame2])
