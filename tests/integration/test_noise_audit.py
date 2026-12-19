"""Noise-robustness audit: grid, noise scaling, determinism, export, reference semantics."""

import json
import time

import numpy as np
import pytest

import symbfitrs as sf
from bench import config
from bench.cli import resolve_config
from bench.config import CONFIG_DIR, benchmark_config
from bench.experiment import NoiseAuditDataset, load_config
from bench.fitter.export import symbolic_form
from bench.report import build_report
from bench.runner import run_job
from bench.suites import build_problems, noise_audit


def _config():
    return load_config(benchmark_config("noise_audit"))


def test_config_and_grid():
    assert benchmark_config("noise_audit") == CONFIG_DIR / "noise_audit.toml"
    assert resolve_config("noise_audit") == benchmark_config("noise_audit")
    cfg = _config()
    assert cfg.name == "noise_audit"
    assert len(cfg.datasets) == 1 and isinstance(cfg.datasets[0], NoiseAuditDataset)
    ds = cfg.datasets[0]
    assert ds.families == list(config.NOISE_AUDIT_FAMILIES)
    assert ds.noise_types == list(config.NOISE_AUDIT_TYPES)
    assert ds.scales == [1e-2, 1e-1]
    assert ds.sizes == [42, 128, 512]

    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    # 12 families x (1 noiseless + 5 noises x 2 scales) x 3 sizes
    assert len(problems) == 12 * 11 * 3 == 396
    assert len({pb.pid for pb in problems}) == len(problems)

    cells = {(pb.tags["family"], pb.tags["noise"], pb.tags["scale"]) for pb in problems}
    assert len(cells) == 12 * 11 == 132
    assert {pb.tags["family"] for pb in problems} == set(config.NOISE_AUDIT_FAMILIES)
    assert {pb.tags["noise"] for pb in problems} == set(config.NOISE_AUDIT_TYPES)
    assert {pb.m for pb in problems} == {42, 128, 512}
    assert {pb.tags["scale"] for pb in problems} == {"none", "0.01", "0.1"}

    for pb in problems:
        assert pb.dataset == "noise_audit"
        assert pb.ref_mode == "given"
        assert pb.ref_params is not None and pb.ref_params.shape == (pb.p,)
        assert set(pb.starts) == {"near"}
        assert np.isfinite(pb.y).all() and np.isfinite(pb.starts["near"]).all()
        assert np.isfinite(pb.ref_loss)
        assert pb.ref_loss == pytest.approx(pb.loss_at(pb.ref_params), rel=1e-14, abs=0)
        assert np.isfinite(pb.loss_at(pb.starts["near"]))
        if pb.tags["noise"] == "none":
            assert pb.ref_loss == 0.0
            np.testing.assert_array_equal(pb.y, pb.model.predict(pb.ref_params))
        else:
            assert pb.ref_loss > 0.0


def test_noise_scale_is_relative_to_signal_rms():
    spec = NoiseAuditDataset(
        kind="noise_audit",
        families=["linear"],
        noise_types=["gaussian"],
        scales=[0.1],
        sizes=[4096],
    )
    [pb] = noise_audit.build(spec, np.random.default_rng(7))
    clean = pb.model.predict(pb.ref_params)
    noise = pb.y - clean
    rms = np.sqrt(np.mean(clean**2))
    assert abs(np.mean(noise)) < 0.05 * rms
    np.testing.assert_allclose(np.std(noise), 0.1 * rms, rtol=0.05)

    spec = spec.model_copy(update={"noise_types": ["cauchy"]})
    [pb] = noise_audit.build(spec, np.random.default_rng(7))
    clean = pb.model.predict(pb.ref_params)
    noise = pb.y - clean
    rms = np.sqrt(np.mean(clean**2))
    # For Cauchy(0, gamma), P(|X| <= gamma) = 1/2, so median(|X|) = gamma.
    np.testing.assert_allclose(np.median(np.abs(noise)), 0.1 * rms, rtol=0.1)
    assert np.max(np.abs(noise)) > 5 * np.median(np.abs(noise))


def test_determinism():
    cfg = _config()
    a = build_problems(cfg, np.random.default_rng(cfg.seed))
    b = build_problems(cfg, np.random.default_rng(cfg.seed))
    assert [pb.pid for pb in a] == [pb.pid for pb in b]
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.y, y.y)
        np.testing.assert_array_equal(x.model.x, y.model.x)
        np.testing.assert_array_equal(x.starts["near"], y.starts["near"])
        np.testing.assert_array_equal(x.ref_params, y.ref_params)
        assert x.ref_loss == y.ref_loss
    c = build_problems(cfg, np.random.default_rng(cfg.seed + 1))
    noisy = [(x, z) for x, z in zip(a, c, strict=True) if x.tags["noise"] != "none"]
    assert all(not np.array_equal(x.y, z.y) for x, z in noisy)


def test_export_and_compile_all_families():
    cfg = _config()
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    seen = set()
    for pb in problems:
        if pb.tags["noise"] != "none" or pb.tags["family"] in seen:
            continue
        seen.add(pb.tags["family"])
        expr, variables, params, cols = symbolic_form(pb.model)
        model = sf.compile(expr, variables, params)
        np.testing.assert_allclose(model.predict(cols, pb.ref_params), pb.y, rtol=1e-12, atol=1e-12)
    assert seen == set(config.NOISE_AUDIT_FAMILIES)


def test_multi_is_multivariate():
    spec = NoiseAuditDataset(
        kind="noise_audit",
        families=["multi"],
        noise_types=["none"],
        scales=[1e-2],
        sizes=[96],
    )
    [pb] = noise_audit.build(spec, np.random.default_rng(1))
    assert pb.model.x.shape == (96, 3)
    assert pb.model.param_names == ["a", "b", "c", "k"]
    assert pb.p == 4 and pb.ref_loss == 0.0


def test_bad_spec_rejected():
    spec = NoiseAuditDataset(
        kind="noise_audit", families=["nope"], noise_types=["none"], sizes=[10]
    )
    with pytest.raises(ValueError, match="unknown noise-audit family"):
        noise_audit.build(spec, np.random.default_rng(0))

    spec = NoiseAuditDataset(
        kind="noise_audit", families=["linear"], noise_types=["gaussian"], scales=[0.0], sizes=[10]
    )
    with pytest.raises(ValueError, match="noise scales must be positive"):
        noise_audit.build(spec, np.random.default_rng(0))


def test_report_shows_noise_family_scale_and_recovery(tmp_path):
    problems = [pb for pb in build_problems(_config(), np.random.default_rng(42)) if pb.m == 42]
    assert {pb.tags["family"] for pb in problems} == set(config.NOISE_AUDIT_FAMILIES)
    assert {pb.tags["noise"] for pb in problems} == set(config.NOISE_AUDIT_TYPES)
    fits = [run_job(pb, "near", "scipy_lm", deadline_ms=25, budgets_ms=[5, 25]) for pb in problems]
    meta = {
        "type": "meta",
        "experiment": "noise_audit",
        "config": {
            "budgets_ms": [5, 25],
            "targets": [1e-6],
            "solvers": ["scipy_lm"],
            "success": "absolute",
        },
        "n_jobs": len(fits),
        "n_problems": len(problems),
    }
    end = {"type": "end", "completed": len(fits), "loop_s": 0.1, "worker_total_s": 0.1}
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in [meta, *fits, end]))
    build_report(records, tmp_path, None, time.perf_counter(), plot=False)
    summary = (tmp_path / "summary.md").read_text()
    assert "by family" in summary
    assert "by noise" in summary
    assert "by scale" in summary
    assert "Parameter accuracy vs reference parameters (LRE)" in summary


def test_noise_arms_are_matched_and_scales_reuse_draws():
    spec = NoiseAuditDataset(kind="noise_audit", families=["multi"], sizes=[8192])
    clean, *arms = noise_audit.build(spec, np.random.default_rng(13))
    rms = np.sqrt(np.mean(clean.y**2))
    for low, high in zip(arms[::2], arms[1::2], strict=True):
        for pb in (low, high):
            np.testing.assert_array_equal(pb.model.x, clean.model.x)
            np.testing.assert_array_equal(pb.ref_params, clean.ref_params)
            np.testing.assert_array_equal(pb.starts["near"], clean.starts["near"])
        np.testing.assert_allclose(high.y - clean.y, 10 * (low.y - clean.y), atol=1e-13)
        noise = low.tags["noise"]
        eps = (high.y - clean.y) / (0.1 * rms)
        if noise == "multiplicative":
            eps = (high.y / clean.y - 1) / 0.1
        if noise != "cauchy":
            assert eps.std() == pytest.approx(1, rel=0.05)
        if noise == "uniform":
            assert np.max(np.abs(eps)) <= np.sqrt(3)
        if noise == "laplace":
            assert np.mean(np.abs(eps)) == pytest.approx(1 / np.sqrt(2), rel=0.05)


def test_gate_uses_loss_only_and_requires_progress():
    from bench.gate.workload import noise_cases

    cfg = _config()
    problems = {pb.pid: pb for pb in build_problems(cfg, np.random.default_rng(cfg.seed))}
    for case in noise_cases():
        pb = problems[case["id"].removesuffix("/near")]
        assert case["truth"] is None
        assert (
            pb.ref_loss * pb.denom <= case["target_loss"] < pb.loss_at(pb.starts["near"]) * pb.denom
        )
