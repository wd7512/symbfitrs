"""Noise-robustness audit: grid, noise scaling, determinism, export, reference semantics."""

import json

import numpy as np
import pandas as pd
import pytest

import symbfitrs as sf
from bench import config
from bench.cli import resolve_config
from bench.config import CONFIG_DIR, benchmark_config
from bench.experiment import NoiseAuditDataset, load_config
from bench.fitter.export import symbolic_form
from bench.manifest import plan
from bench.reference import Target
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
        generator = np.array(pb.tags["generator"])
        assert pb.dataset == "noise_audit"
        assert set(pb.starts) == {"near"}
        assert np.isfinite(pb.y).all() and np.isfinite(pb.starts["near"]).all()
        assert np.isfinite(pb.loss_at(pb.starts["near"]))
        if pb.tags["noise"] == "none":
            assert pb.objective == "recovery" and pb.ref_loss == 0.0
            np.testing.assert_array_equal(pb.generating_params, generator)
            np.testing.assert_array_equal(pb.y, pb.model.predict(generator))
        elif pb.objective == "recovery":
            # Scored against the sample's least-squares optimum: converged, identifiable
            # and no worse than the generator on the noisy data.
            assert pb.tags["converged"] and pb.tags["recovery_margin"] > 1
            assert pb.ref_loss == pytest.approx(pb.loss_at(pb.generating_params), rel=1e-12)
            assert 0.0 < pb.ref_loss <= pb.loss_at(generator)
        else:
            assert pb.objective == "competitive"
            assert pb.generating_params is None and pb.ref_loss is None
            assert not pb.tags["converged"] or pb.tags["recovery_margin"] <= 1
        pb.metadata()  # a valid #236 target either way
    by_noise = {}
    for pb in problems:
        by_noise.setdefault(pb.tags["noise"], []).append(pb.objective == "recovery")
    assert all(by_noise["none"])
    for noise, flags in by_noise.items():
        assert sum(flags) / len(flags) > (0.6 if noise == "cauchy" else 0.9), noise


def test_noise_scale_is_relative_to_signal_rms():
    spec = NoiseAuditDataset(
        kind="noise_audit",
        families=["linear"],
        noise_types=["gaussian"],
        scales=[0.1],
        sizes=[4096],
    )
    [pb] = noise_audit.build(spec, np.random.default_rng(7))
    clean = pb.model.predict(np.array(pb.tags["generator"]))
    noise = pb.y - clean
    rms = np.sqrt(np.mean(clean**2))
    assert abs(np.mean(noise)) < 0.05 * rms
    np.testing.assert_allclose(np.std(noise), 0.1 * rms, rtol=0.05)

    spec = spec.model_copy(update={"noise_types": ["cauchy"]})
    [pb] = noise_audit.build(spec, np.random.default_rng(7))
    clean = pb.model.predict(np.array(pb.tags["generator"]))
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
        assert x.tags == y.tags and x.objective == y.objective
        if x.generating_params is not None:
            np.testing.assert_array_equal(x.generating_params, y.generating_params)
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
        truth = pb.generating_params
        np.testing.assert_allclose(model.predict(cols, truth), pb.y, rtol=1e-12, atol=1e-12)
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


def test_report_adds_noise_diagnostics(tmp_path):
    cfg = load_config(CONFIG_DIR / "smoke" / "noise_audit.toml")
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    chosen = [pb for pb in problems if pb.tags["family"] in ("multi", "periodic")]
    config_ = cfg.model_dump(mode="json") | {"solvers": ["scipy_lm"], "budgets_ms": [5, 25]}
    meta = {"type": "meta", **plan(chosen), "experiment": cfg.name, "config": config_}
    fits = [run_job(pb, "near", "scipy_lm", b) for pb in chosen for b in (5, 25)]
    end = {"type": "end", "completed": len(fits), "loop_s": 0.1, "worker_total_s": 0.1}
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in [meta, *fits, end]))
    build_report(records, tmp_path, None, plot=False)
    summary = (tmp_path / "summary.md").read_text()
    assert "## Noise diagnostics (not gated)" in summary
    table = pd.read_csv(tmp_path / "noise_diagnostics.csv")
    assert len(table) == len(chosen)
    assert set(table.columns) >= {"generator_error", "curve_error", "beats_optimum"}
    clean = table[table.noise == "none"]
    assert (clean.generator_error < 1e-3).all() and (clean.curve_error < 1e-3).all()
    assert not table.beats_optimum.any()


def test_noise_arms_are_matched_and_scales_reuse_draws():
    spec = NoiseAuditDataset(kind="noise_audit", families=["multi"], sizes=[8192])
    clean, *arms = noise_audit.build(spec, np.random.default_rng(13))
    rms = np.sqrt(np.mean(clean.y**2))
    for low, high in zip(arms[::2], arms[1::2], strict=True):
        for pb in (low, high):
            np.testing.assert_array_equal(pb.model.x, clean.model.x)
            assert pb.tags["generator"] == clean.tags["generator"]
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


def test_gate_recovers_the_sample_optimum_and_skips_cauchy():
    from bench.gate.workload import noise_cases

    cfg = _config()
    problems = {pb.pid: pb for pb in build_problems(cfg, np.random.default_rng(cfg.seed))}
    cases = noise_cases()
    assert len(cases) == 12 * 4
    assert {case["id"].split("/")[2] for case in cases} == {
        "gaussian",
        "uniform",
        "laplace",
        "multiplicative",
    }
    for case in cases:
        pb = problems[case["id"].removesuffix("/near")]
        assert pb.objective == "recovery"
        np.testing.assert_array_equal(case["truth"], pb.generating_params)
        assert (
            pb.ref_loss * pb.denom <= case["target_loss"] < pb.loss_at(pb.starts["near"]) * pb.denom
        )


def test_polish_reaches_a_stationary_point_below_the_generator():
    spec = NoiseAuditDataset(
        kind="noise_audit", families=["periodic"], noise_types=["gaussian"], sizes=[128]
    )
    for pb in noise_audit.build(spec, np.random.default_rng(3)):
        generator = np.array(pb.tags["generator"])
        theta, value, converged = noise_audit.polish(pb, generator)
        assert converged and value <= pb.loss_at(generator)
        assert value == pytest.approx(pb.loss_at(theta), rel=1e-12)


def test_diagnostics_accept_native_rosters():
    from bench.noise_diagnostics import diagnostics

    quick = load_config(benchmark_config("quick")).model_dump(mode="json")
    meta = {"config": quick | {"solvers": ["minpack_rs"]}, "schedule": []}
    assert diagnostics(meta, []) is None


def test_gate_images_agree_with_scorer_symmetries():
    """The gate lists equivalent parameter vectors; the scorer aligns by symmetry. Each gate
    image must give the same curve and score as the optimum itself under the scorer."""
    from bench.gate.workload import noise_cases
    from bench.scoring import parameter_error

    cfg = _config()
    problems = {pb.pid: pb for pb in build_problems(cfg, np.random.default_rng(cfg.seed))}
    seen = set()
    for case in noise_cases():
        pb = problems[case["id"].removesuffix("/near")]
        target = Target.model_validate(pb.metadata()["target"])
        for image in case["equivalent_truth"]:
            seen.add(pb.tags["family"])
            np.testing.assert_allclose(
                pb.model.predict(np.array(image)), pb.model.predict(pb.generating_params), atol=1e-9
            )
            assert parameter_error(image, target, 1e-9, 1e-9) <= 1
    assert seen == {"biexponential", "multi", "periodic"}
