"""Synthetic fixtures for the XPS loader, equations and diagnostics.

Synthetic data only: never empirical evidence (see bench/XPS.md).
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from bench.experiment import ExperimentConfig, XpsDataset
from bench.fetch_xps import parse_blocks, prepared_csv
from bench.models import SymbolicModel
from bench.suites import build_problems
from bench.suites.xps_spectra import equation, jacobian_diagnostics, load_curves


def write_manifest(tmp_path, spectra, **overrides):
    """spectra: list of (id, dataframe_or_raw_text). Returns manifest path."""
    entries = []
    for sid, payload in spectra:
        fname = f"{sid}.csv"
        target = tmp_path / fname
        if isinstance(payload, str):
            target.write_text(payload)
        else:
            payload.to_csv(target, index=False)
        entries.append(
            {
                "id": sid,
                "file": fname,
                "source_member": f"synthetic/{sid}",
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "schema": 1,
        "source_doi": "10.5281/zenodo.10003052",
        "license": "CC-BY-4.0",
        "spectra": entries,
    }
    manifest.update(overrides)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def frame(n=101, peak=15.0):
    x = np.linspace(10, 20, n)
    return pd.DataFrame({"energy_ev": x, "intensity": 2 + np.exp(-((x - peak) ** 2))})


def test_equations_match_textbook():
    grid = np.array([-10.0, -0.5, 0.0, 0.5, 10.0])
    models = {}
    for family in ("gaussian", "lorentzian", "pseudo_voigt"):
        expr, names, linear = equation(1, family)
        model = SymbolicModel(family, expr, names, ["x"], grid, linear=linear)
        theta = np.array(
            [0.0, 0.0, 2.0, 0.0, np.log(0.5)] + ([0.5] if family == "pseudo_voigt" else [])
        )
        models[family] = (model, theta, names, linear)
        vals = model.predict(theta)
        assert vals[2] == pytest.approx(2.0)  # height at the centre
        assert vals[1] == pytest.approx(1.0)  # half height at c - HWHM
        assert vals[3] == pytest.approx(1.0)  # half height at c + HWHM
        # Far tails: Gaussian vanishes; Lorentzian decays as 2/(1+(10/0.5)^2).
        assert vals[0] == pytest.approx(vals[4])
        assert vals[0] < 0.01
        if family == "gaussian":
            assert vals[0] == pytest.approx(0.0, abs=1e-12)
        elif family == "lorentzian":
            assert vals[0] == pytest.approx(2.0 / 401.0)
        else:
            assert vals[0] == pytest.approx(1.0 / 401.0, abs=1e-9)
    # Faithful pseudo-Voigt limits: r=0 is Gaussian, r=1 is Lorentzian.
    gauss, gtheta, _, _ = models["gaussian"]
    lorentz, ltheta, _, _ = models["lorentzian"]
    pseudo, ptheta, _, _ = models["pseudo_voigt"]
    for r, ref in ((0.0, gauss), (1.0, lorentz)):
        theta = ptheta.copy()
        theta[-1] = r
        ref_theta = gtheta if r == 0.0 else ltheta
        assert pseudo.predict(theta) == pytest.approx(ref.predict(ref_theta))
    # Linear subsets: background/height linear; centres/widths(/r) nonlinear.
    assert models["gaussian"][3] == ["b", "slope", "h0"]
    assert models["pseudo_voigt"][3] == ["b", "slope", "h0"]
    _, names8, linear8 = equation(8, "pseudo_voigt")
    assert len(names8) == 34 and len(linear8) == 10


def test_wild_params_stay_finite():
    x = np.linspace(-1, 1, 51)
    for family in ("gaussian", "lorentzian", "pseudo_voigt"):
        expr, names, linear = equation(2, family)
        model = SymbolicModel(family, expr, names, ["x"], x, linear=linear)
        base = dict(zip(names, np.zeros(len(names)), strict=True))
        for j in range(2):
            base[f"h{j}"], base[f"c{j}"], base[f"w{j}"] = 10.0, 0.0, -50.0
            if f"r{j}" in base:
                base[f"r{j}"] = 10.0
        theta = np.array([base[n] for n in names])
        with np.errstate(all="ignore"):
            assert np.isfinite(model.predict(theta)).all()
            assert np.isfinite(model.jacobian(theta)).all()
        base = dict(zip(names, np.zeros(len(names)), strict=True))
        for j in range(2):
            base[f"h{j}"], base[f"c{j}"], base[f"w{j}"] = 10.0, 100.0, 20.0
        theta = np.array([base[n] for n in names])
        with np.errstate(all="ignore"):
            assert np.isfinite(model.predict(theta)).all()


def test_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_xps"):
        load_curves(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_curves(bad)
    with pytest.raises(ValueError, match="schema"):
        load_curves(write_manifest(tmp_path, [("a", frame())], schema=2))
    with pytest.raises(ValueError, match="source_doi"):
        load_curves(write_manifest(tmp_path, [("a", frame())], source_doi="test fixture"))
    with pytest.raises(ValueError, match="licence"):
        load_curves(write_manifest(tmp_path, [("a", frame())], license="CC-BY-NC-4.0"))
    dup = write_manifest(tmp_path, [("a", frame()), ("a", frame())])
    with pytest.raises(ValueError, match="duplicate"):
        load_curves(dup)
    # escape, checksum, columns, non-numeric
    manifest = json.loads(write_manifest(tmp_path, [("a", frame())]).read_text())
    manifest["spectra"][0]["file"] = "../outside.csv"
    esc = tmp_path / "esc.json"
    esc.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="escapes"):
        load_curves(esc)
    good = write_manifest(tmp_path, [("a", frame())])
    (tmp_path / "a.csv").write_text("corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_curves(good)
    wrong = write_manifest(tmp_path, [("a", pd.DataFrame({"energy": [1.0], "counts": [2.0]}))])
    with pytest.raises(ValueError, match="columns"):
        load_curves(wrong)
    nonnum = write_manifest(tmp_path, [("a", "energy_ev,intensity\n1,2\nx,y\n")])
    with pytest.raises(ValueError, match="non-numeric"):
        load_curves(nonnum)


def test_eligibility_duplicates_and_nonfinite(tmp_path):
    short = pd.DataFrame({"energy_ev": np.linspace(0, 1, 63), "intensity": np.linspace(1, 2, 63)})
    constant = pd.DataFrame({"energy_ev": np.linspace(0, 1, 101), "intensity": np.full(101, 3.0)})
    dup = pd.DataFrame(
        {
            "energy_ev": [0.0, 0.0, 1.0, 2.0] + list(np.linspace(3, 102, 100)),
            "intensity": [2.0, 4.0, 10.0, 20.0] + list(np.linspace(30, 129, 100)),
        }
    )
    nonfinite = frame()
    nonfinite.loc[0, "intensity"] = np.inf
    path = write_manifest(
        tmp_path,
        [("good", frame()), ("short", short), ("flat", constant), ("dup", dup), ("nf", nonfinite)],
    )
    curves = load_curves(path)
    assert set(curves) == {"good", "dup", "nf"}
    assert len(curves["nf"][0]) == 100  # non-finite row dropped, not fatal
    x, y = curves["dup"]
    assert x[0] == 0.0 and y[0] == pytest.approx(3.0)  # duplicates averaged
    only_flat = write_manifest(tmp_path, [("flat", constant)])
    with pytest.raises(ValueError, match="no eligible"):
        load_curves(only_flat)
    # Duplicate IDs are caught even when the first occurrence was ineligible.
    entries = []
    for fname, df in (("same1.csv", constant), ("same2.csv", frame())):
        target = tmp_path / fname
        df.to_csv(target, index=False)
        entries.append(
            {
                "id": "same",
                "file": fname,
                "source_member": "synthetic/same",
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    dup_after_skip = tmp_path / "dup_after_skip.json"
    dup_after_skip.write_text(
        json.dumps(
            {
                "schema": 1,
                "source_doi": "10.5281/zenodo.10003052",
                "license": "CC-BY-4.0",
                "spectra": entries,
            }
        )
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_curves(dup_after_skip)


def test_cap_determinism_and_validator(tmp_path):
    path = write_manifest(
        tmp_path,
        [("a__Al1s", frame()), ("b__Si1s", frame(peak=12.0)), ("c__O1s", frame(peak=18.0))],
    )
    cfg = ExperimentConfig(
        name="test",
        datasets=[XpsDataset(kind="xps_spectra", path=path, peak_counts=[1], max_spectra=2)],
    )
    first = build_problems(cfg, np.random.default_rng(7))
    second = build_problems(cfg, np.random.default_rng(7))
    assert [p.pid for p in first] == [p.pid for p in second]
    assert len(first) == 6  # 2 spectra x 1 count x 3 families
    assert XpsDataset(kind="xps_spectra", path=path).max_spectra == 7
    # Stratified: a 2-spectrum sample draws from two distinct regions.
    assert len({p.tags["region"] for p in first}) == 2
    for bad_counts in ([], [1, 1], [0], [13]):
        with pytest.raises(ValidationError):
            XpsDataset(kind="xps_spectra", path=path, peak_counts=bad_counts)


def test_fetcher_parse_blocks():
    text = (
        "3\nSampleA\nAl1s\n1\n1570.0,50.0\n1569.0,60.0\n\n"
        "3\nSampleA\nSu1s\n1\n5000.0,10.0\n0.0,20.0\n"
    )
    blocks = parse_blocks(text)
    assert [b["region"] for b in blocks] == ["Al1s", "Su1s"]
    csv_bytes = prepared_csv(blocks[0]).decode()
    assert csv_bytes.splitlines()[0] == "energy_ev,intensity"
    first_row = csv_bytes.splitlines()[1].split(",")
    assert float(first_row[0]) == 1569.0  # ascending energy, exact round-trip formatting
    with pytest.raises(ValueError, match="malformed"):
        parse_blocks("1\nS\nAl1s\n1\n1,2,3\n")
    with pytest.raises(ValueError, match="truncated"):
        parse_blocks("1\nS\n")


def test_jacobian_diagnostics_flag_coincident_peaks(tmp_path):
    path = write_manifest(tmp_path, [("a__Ni2p", frame())])
    cfg = ExperimentConfig(
        name="test",
        datasets=[XpsDataset(kind="xps_spectra", path=path, peak_counts=[2])],
    )
    (problem,) = [
        p for p in build_problems(cfg, np.random.default_rng(42)) if p.model_name == "gaussian_2"
    ]
    theta = problem.starts["estimate"].copy()
    separated = jacobian_diagnostics(problem, theta)
    assert separated["rank"] == problem.p and np.isfinite(separated["condition"])
    names = problem.model.param_names
    dup = theta.copy()
    dup[names.index("c1")] = dup[names.index("c0")]
    dup[names.index("w1")] = dup[names.index("w0")]
    coincident = jacobian_diagnostics(problem, dup)
    assert coincident["rank"] < problem.p or coincident["condition"] > separated["condition"]


def test_xps_models(tmp_path):
    path = write_manifest(tmp_path, [("test__Al1s", frame())])
    cfg = ExperimentConfig(
        name="test",
        datasets=[XpsDataset(kind="xps_spectra", path=path, peak_counts=[1, 8])],
    )
    ps = build_problems(cfg, np.random.default_rng(42))
    assert len(ps) == 6
    assert sorted(p.p for p in ps) == [5, 5, 6, 26, 26, 34]
    for p in ps:
        assert p.m == 101
        assert p.tags["region"] == "Al1s"
        assert all(np.isfinite(p.loss_at(s)) for s in p.starts.values())
