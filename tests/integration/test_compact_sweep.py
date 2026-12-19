"""The chart sweep can evolve independently of the calibrated gate."""

import json
import subprocess

import numpy as np
import pytest

import symbfitrs as sf
from bench import scale
from bench.baselines import Job, gsl_lm, missing
from bench.cli import resolve_config
from bench.config import CONFIG_DIR, benchmark_config
from bench.experiment import load_config
from bench.fitter.export import symbolic_form
from bench.suites import build_problems, synthetic


def test_sweep_sizes_and_export():
    for name in ("synthetic_scale", "stringer2019_gratings"):
        assert resolve_config(name) == benchmark_config(name)
        pinned = CONFIG_DIR / f"{name}.toml"
        assert resolve_config(str(pinned)) == pinned
        assert not load_config(pinned).scale_probe

    cells = load_config(benchmark_config("stringer2019_gratings")).datasets[0]
    assert cells.max_cells == 50 and cells.equations == "all" and cells.n_perturbed == 0
    cfg = load_config(benchmark_config("synthetic_scale"))
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    assert cfg.scale_probe
    assert all(ds.n_curves == 10 for ds in cfg.datasets)
    assert sum(len(pb.starts) for pb in problems) == 500
    assert len({pb.model_name for pb in problems}) == 13
    for pb in problems:
        if pb.dataset == "shapes":
            expr, variables, params, cols = symbolic_form(pb.model)
            model = sf.compile(expr, variables, params)
            np.testing.assert_allclose(model.predict(cols, pb.generating_params), pb.y, atol=1e-12)
            for start in pb.starts.values():
                assert np.isfinite(pb.loss_at(start))


@pytest.mark.parametrize("family", scale.FAMILIES)
@pytest.mark.parametrize("p", [8, 9])
def test_scale_expression(family, p):
    pb = synthetic.make_problem(family, p, np.random.default_rng(42))
    model = sf.compile(scale.expression(family, p), params=pb.model.param_names)
    np.testing.assert_allclose(model.predict(pb.model.x, pb.generating_params), pb.y, atol=1e-12)


def test_probe_watchdog(tmp_path, monkeypatch):
    def timeout(cmd, *, env, timeout):
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        assert timeout == scale.LIMITS[int(cmd[-2])][1]
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "check_output", timeout)
    path = tmp_path / "scale.jsonl"
    scale.run(path, 42)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert max(row["p"] for row in rows) == 999
    assert len(rows) == 8 and sum(r["timeout_s"] for r in rows) <= 100
    assert all(row["status"] == "watchdog" for row in rows)


@pytest.mark.skipif(bool(missing("gsl_lm")), reason="requires GSL")
def test_gsl_stops_on_callback_error():
    # Interrupt after the initial residual and finite-difference Jacobian.
    calls = 0

    def residual(p):
        nonlocal calls
        calls += 1
        if calls >= 5:
            raise TimeoutError
        return np.array([10 * (p[1] - p[0] ** 2), 1 - p[0]])

    with pytest.raises(TimeoutError):
        gsl_lm(Job(residual, np.array([-1.2, 1.0]), 25))
    assert calls == 5
