"""Smoke-level checks for bench.competitive.experiments.r6_batched (no queue timing)."""

import numpy as np
import pytest

from bench.competitive.experiments.r6_batched import _build_queue, _fit_single, _ttt


def _spec():
    x = np.linspace(0, 1, 40)
    y = 2 * np.exp(-3 * x) + 0.1
    return {
        "expr": "a*exp(-b*x)+c",
        "variables": ["x"],
        "params": ["a", "b", "c"],
        "x": [x.tolist()],
        "y": y.tolist(),
        "p0": [1, 1, 0],
        "denom": float(np.mean(y * y)),
    }


def _reaches_target(solver):
    r = _fit_single(solver, _spec())
    assert r["outcome"] == "ran", (solver, r)
    assert r["loss_norm"] is not None and r["loss_norm"] <= 1e-10
    assert _ttt(r["hist_t_ms"], r["hist_loss_norm"], 1e-6) is not None


def test_fit_single_reaches_target():
    for solver in ("symbfitrs", "scipy_lm"):
        _reaches_target(solver)


def test_fit_single_ceres_reaches_target():
    pytest.importorskip("pyceres")  # optional baseline, as in tests/integration/test_baselines.py
    _reaches_target("ceres_lm")


def test_bad_expression_is_unsupported():
    spec = _spec() | {"expr": "a*exp(-b*x)+zzz_unknown("}
    assert _fit_single("symbfitrs", spec)["outcome"] == "unsupported"


def test_quick_queue_shape():
    jobs = _build_queue(True)
    assert len(jobs) == 40
    assert all(j["p"] == len(j["params"]) and j["m"] == len(j["y"]) for j in jobs)
    assert len({(j["expr"], j["variables"], j["params"]) for j in jobs}) >= 5
