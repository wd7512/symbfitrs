import json

import numpy as np
import pytest

from bench.fitter.run import merge_records
from bench.manifest import plan
from bench.reference import Policy, Target
from bench.scoring import parameter_error, rates, score
from bench.suites.synthetic import make_problem


def problem(p=4):
    return make_problem("exp_mixture", p, np.random.default_rng(42))


def experiment(*problems, solvers=("a",)):
    return dict(plan(problems), config={"solvers": list(solvers), "budgets_ms": [1, 5]})


def fit(pb, solver="a", start="near", loss=1.0, **kwargs):
    return {
        "problem": pb.pid,
        "start": start,
        "solver": solver,
        "status": "returned",
        "hist_t_ms": [0.5, 10],
        "hist_loss": [loss, 0.0],
        "best_theta": pb.generating_params.tolist(),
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


def test_noisy_recovery_can_regress_and_has_no_oracle():
    p = problem()
    p.y += 0.01
    p.ref_loss = None
    truth = p.generating_params
    record = fit(
        p,
        theta_at=[truth.tolist(), (truth + 1).tolist()],
        hist_t_ms=[0.1, 2],
        hist_loss=[0.1, 0.01],
    )
    row = score(experiment(p), [record]).iloc[0]
    assert row.strict_1ms and not row.loose_5ms and row.first_strict == 1
    assert row.best_5ms == 0.01


def test_fixed_zero_nonidentifiable_and_improvements():
    p = problem(32)
    assert p.objective == "fixed" and p.metadata()["target"]["truth"] is None
    p.ref_loss = 0.5
    got = score(experiment(p), [fit(p, loss=0.3)])
    assert got.ref.tolist() == [0.5, 0.5]
    assert got.improved.tolist() == [True, False]
    assert got.strict_1ms.tolist() == [True, False]


def test_competition_order_late_and_missing():
    p = problem()
    p.objective = "competitive"
    p.symmetry = "identity"
    p.generating_params = p.ref_loss = None

    def attempt(s, start, loss):
        return {
            "problem": p.pid,
            "start": start,
            "solver": s,
            "status": "returned",
            "hist_t_ms": [0.5, 4, 6],
            "hist_loss": [1.0, loss, 0.0],
            "best_theta": [1.0] * p.p,
        }

    records = [
        attempt("a", "near", 0.3),
        attempt("b", "near", 0.2),
        attempt("a", "far", 0.6),
        attempt("b", "far", 0.8),
    ]
    for solvers in [("a", "b"), ("b", "a")]:
        meta = experiment(p, solvers=solvers)
        df = score(meta, list(reversed(records)))
        assert (df.ref == 0.2).all() and df.strict_5ms.sum() == 1 and not df.loose_1ms.any()
        missing = score(meta, records[:-1])
        assert len(missing) == 4 and missing.ref.isna().all() and not missing.loose_5ms.any()
        failed = score(meta, [dict(r, status="failure") for r in records])
        assert failed.ref.isna().all() and not failed.loose_5ms.any()


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "deadline"},
        {"status": "failure"},
        {"hist_loss": [np.inf, np.nan]},
        {"best_theta": [np.nan] * 32},
        {"hist_t_ms": [6, 7]},
    ],
)
def test_failures_are_zero(fields):
    p = problem(32)
    assert not score(experiment(p), [fit(p, loss=0, **fields)]).loose_5ms.any()


def test_equal_problems_and_separate_bins():
    a, b, c = problem(32), problem(34), problem()
    a.starts.pop("far")
    meta = experiment(a, b, c)
    df = score(meta, [fit(a, loss=0)])
    table = rates(df)
    assert table.loc[("fixed", "a"), "loose_5ms"] == 0.5
    assert table.loc[("recovery", "a"), "loose_5ms"] == 0
    with pytest.raises(ValueError):
        score(meta, [fit(a), fit(a)])


def test_no_cross_experiment_merge(tmp_path):
    p = problem()
    part = tmp_path / "part"
    part.write_text(json.dumps(dict(experiment(p), type="meta")))
    with pytest.raises(ValueError, match="incompatible"):
        merge_records(experiment(p), [(part, ["a"])], tmp_path / "out")
