import json

import numpy as np
import pytest

from bench.fitter.run import merge_records
from bench.manifest import plan
from bench.reference import Policy, Target
from bench.scoring import parameter_error, rates, score, success_table
from bench.suites.synthetic import make_problem


def problem(p=4):
    return make_problem("exp_mixture", p, np.random.default_rng(42))


def experiment(*problems, solvers=("a",)):
    return dict(plan(problems), config={"solvers": list(solvers), "budgets_ms": [1, 5]})


def fit(pb, solver="a", start="near", budget=5, **kwargs):
    return {
        "problem": pb.pid,
        "start": start,
        "solver": solver,
        "status": "returned",
        "budget_ms": budget,
        "elapsed_ms": 0.5,
        "best_loss": 1.0,
        "best_theta": np.ones(pb.p).tolist()
        if pb.generating_params is None
        else pb.generating_params.tolist(),
        **kwargs,
    }


def test_tolerance_order_and_strict_units():
    with pytest.raises(ValueError):
        Policy(relative=(1e-4, 1e-2))
    with pytest.raises(ValueError):
        Policy(absolute=(1e-3, -1))
    t = Target(
        objective="recovery",
        source="generator",
        truth=(0.0, 1.0),
        scale=(10.0, 1.0),
        policy=Policy(),
    )
    assert parameter_error([2e-12, 1], t, **t.effective()["strict"]) < 1
    assert parameter_error([2e-11, 1], t, **t.effective()["strict"]) > 1


@pytest.mark.parametrize("family", ["sin_mixture", "exp_mixture"])
def test_one_assignment_keeps_roles_and_offset(family):
    t = Target(
        objective="recovery",
        source="generator",
        truth=(1.0, 2.0, 3.0, 4.0, 0.0),
        scale=(1.0,) * 5,
        symmetry=family,
        policy=Policy(),
    )

    def error(x):
        return parameter_error(x, t, **t.effective()["strict"])

    assert error([2, 1, 4, 3, 0]) == 0
    assert error([1, 2, 4, 3, 0]) > 1
    assert error([2, 1, 4, 3, 1]) > 1
    assert (error([-2, 1, -4, 3, 0]) == 0) == (family == "sin_mixture")


def test_phase_symmetry_aligns_sine_images():
    a, b, c, d = 1.2, 8.0, 0.4, 0.7
    t = Target(
        objective="recovery",
        source="generator",
        truth=(a, b, c, d),
        scale=(1.0,) * 4,
        symmetry="phase",
        policy=Policy(),
    )
    x = np.linspace(0, 2, 50)
    for image in (
        (a, b, c + 2 * np.pi, d),
        (-a, b, c + np.pi, d),
        (-a, -b, -c, d),
        (a, -b, np.pi - c, d),
    ):
        np.testing.assert_allclose(
            image[0] * np.sin(image[1] * x + image[2]) + d, a * np.sin(b * x + c) + d
        )
        assert parameter_error(image, t, **t.effective()["strict"]) < 1
    assert parameter_error((a, b, c + np.pi, d), t, **t.effective()["strict"]) > 1


def test_noisy_recovery_can_regress_and_has_no_oracle():
    p = problem()
    p.y += 0.01
    p.ref_loss = None
    records = [
        fit(p, budget=1),
        fit(p, best_loss=0.01, best_theta=(p.generating_params + 1).tolist()),
    ]
    df = score(experiment(p), records)
    near = df[df.start == "near"]
    assert near.strict.tolist() == [True, False]
    assert near.best_loss.tolist() == [1.0, 0.01]


def test_fixed_zero_nonidentifiable_and_improvements():
    p = problem(32)
    assert p.objective == "fixed" and p.metadata()["target"]["truth"] is None
    p.ref_loss = 0.5
    got = score(experiment(p), [fit(p, best_loss=0.3)])
    assert (got.ref == 0.5).all()
    assert got.improved.sum() == got.strict.sum() == 1


def test_competition_order_late_and_missing():
    p = problem()
    p.objective = "competitive"
    p.symmetry = "identity"
    p.generating_params = p.ref_loss = None

    def attempt(s, start, loss, b=5, **kwargs):
        return fit(p, solver=s, start=start, budget=b, best_loss=loss, **kwargs)

    records = [
        attempt("a", "near", 0.3),
        attempt("b", "near", 0.2),
        attempt("a", "far", 0.6),
        attempt("b", "far", 0.01, elapsed_ms=5.01),
        attempt("a", "near", 0.4, 1),
    ]
    for solvers in [("a", "b"), ("b", "a")]:
        meta = experiment(p, solvers=solvers)
        df = score(meta, list(reversed(records)))
        assert (df.ref == 0.2).all() and df.strict.sum() == 1
        assert not df.loc[df.budget_ms == 1, "loose"].any()
        missing = score(meta, records[:3])
        assert len(missing) == 8 and missing.ref.isna().all() and not missing.loose.any()
        assert set(missing.reference_status) == {"incomplete roster"}
        failed = score(meta, [dict(r, status="failure") for r in records])
        assert failed.ref.isna().all() and not failed.loose.any()
        assert set(failed.reference_status) == {"no eligible return"}
        meta["skips"] = {"b": {p.pid: "unsupported model"}}
        partial = score(meta, [r for r in records if r["solver"] == "a"])
        assert (partial.ref == 0.3).all()
        assert partial.strict.sum() == 1 and (partial.outcome == "unsupported").sum() == 4


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "deadline"},
        {"status": "timeout"},
        {"status": "failure"},
        {"best_loss": np.inf},
        {"best_theta": [np.nan] * 32},
        {"elapsed_ms": 5.01},
        {"status": "stalled", "elapsed_ms": 6},
        {"status": "converged", "elapsed_ms": 6},
    ],
)
def test_later_failure_does_not_revoke_an_earlier_pass(fields):
    p = problem(32)
    records = [fit(p, budget=1, best_loss=0, elapsed_ms=1), fit(p, **{"best_loss": 0, **fields})]
    got = score(experiment(p), records)
    assert got.strict.tolist() == [True, False, False, False]


def test_equal_problems_and_separate_bins():
    a, b, c = problem(32), problem(34), problem()
    a.starts.pop("far")
    meta = experiment(a, b, c)
    df = score(meta, [fit(a, best_loss=0)])
    table = rates(df)
    assert table.loc[("fixed", "a", 5), "loose"] == 0.5
    assert table.loc[("recovery", "a", 5), "loose"] == 0
    with pytest.raises(ValueError):
        score(meta, [fit(a), fit(a)])


def test_same_size_mixtures_split_on_conditioning():
    draws = [make_problem("exp_mixture", 8, np.random.default_rng(seed)) for seed in range(10)]
    assert {p.objective for p in draws} == {"recovery", "fixed"}
    for p in draws:
        assert (p.objective == "recovery") == (p.tags["recovery_margin"] > 1)


def test_comparison_aligns_before_running_and_rejects_incompatible_rosters():
    from bench.experiment import ExperimentConfig
    from bench.figure import comparison

    a = ExperimentConfig(
        name="a", solvers=["scipy_lm"], budgets_ms=[1, 5, 25], datasets=[dict(kind="synthetic")]
    )
    b = ExperimentConfig(
        name="b", solvers=["scipy_lm"], budgets_ms=[5, 25, 100], datasets=[dict(kind="shapes")]
    )
    assert comparison([a, b], "both").budgets_ms == [5, 25]
    with pytest.raises(ValueError):
        comparison([a, b.model_copy(update={"budgets_ms": [10]})], "both")
    with pytest.raises(ValueError):
        comparison([a, b.model_copy(update={"solvers": ["scipy_trf"]})], "both")


def test_no_cross_experiment_merge(tmp_path):
    p = problem()
    part = tmp_path / "part"
    part.write_text(json.dumps(dict(experiment(p), type="meta")))
    with pytest.raises(ValueError, match="incompatible"):
        merge_records(experiment(p), [(part, ["a"])], tmp_path / "out")


def test_smaller_cap_beats_frozen_final_reference():
    p = problem()
    p.objective, p.symmetry = "competitive", "identity"
    p.generating_params = p.ref_loss = None
    rows = score(
        experiment(p),
        [
            fit(p, budget=1, best_loss=0.25),
            fit(p, start="far", budget=1, best_loss=0.01, elapsed_ms=2),
            fit(p, best_loss=0.75),
            fit(p, start="far", best_loss=1),
        ],
    )
    assert (rows.ref == 0.75).all()
    assert rows.improved.sum() == 1
    assert rows.improvement.tolist() == [0.5, 0, 0, 0]
    assert rows.strict.tolist() == [True, True, False, False]


def test_supported_rates_keep_timeouts_and_late_calls():
    a, b = problem(32), problem(34)
    meta = experiment(a, b, solvers=("a", "b"))
    meta["skips"] = {"b": {a.pid: "unsupported", b.pid: "unsupported"}}
    rows = score(
        meta,
        [
            fit(a, best_loss=0),
            fit(a, start="far", status="unsupported"),
            fit(b, status="timeout"),
            fit(b, start="far", elapsed_ms=6),
        ],
    )
    table = success_table(rows)
    row = table.loc["fixed", "a", 5]
    assert (row.scheduled, row.supported, row.deadline, row.late) == (4, 3, 1, 1)
    assert row.strict == 0.25 and row.supported_strict == 0.5
    assert np.isnan(table.loc[("fixed", "b", 5), "supported_strict"])


def test_release_and_smoke_configs_share_roster_and_caps():
    from bench.config import CONFIG_DIR, SUITES, benchmark_config
    from bench.experiment import load_config
    from bench.figure import comparison

    release = [benchmark_config(s) for s in SUITES if s != "sagefit_spb"]
    smoke = (CONFIG_DIR / "smoke").glob("*.toml")
    for paths, grid in [(release, [1, 10]), (smoke, [5, 25])]:
        assert comparison([load_config(p) for p in paths], "combined").budgets_ms == grid
