"""Each stopping criterion can be driven and reported on its own."""

import dataclasses

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 50)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
MODEL = sf.compile("a*exp(-b*x) + c")
P0 = [1.0, 1.0, 0.0]


def test_gtol_stops_before_any_step():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, gtol=2.0, ftol=1e-300, xtol=1e-300)
    assert r.status == "converged" and r.converged and r.success
    assert r.reason == "gtol" and r.steps == 0


def test_xtol_stops_before_the_trial_step_is_taken():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, xtol=1e6, ftol=1e-300, gtol=1e-300)
    assert r.status == "converged" and r.reason == "xtol" and r.steps == 0


@pytest.mark.parametrize("seed", [56, 80, 110, 112, 136, 399])
def test_noisy_fits_stop_once_the_parameters_settle_not_only_the_loss(seed):
    # Near a nonzero optimum the loss error is the square of the parameter error: stopping
    # on the loss alone left each of these samples 2.8e-6 to 4.9e-6 from its optimum.
    model = sf.compile("a/(1+b*(x-c)**2) + d")
    x, truth = np.linspace(0.05, 2.0, 40), np.array([1.2, 1.5, 0.9, 0.6])
    noise = 0.15 * np.random.default_rng(seed).standard_normal(x.size)
    y = model.predict(x, truth) + noise
    best = model.fit(x, y, p0=1.1 * truth, budget_ms=1000, ftol=0.0)
    fit = model.fit(x, y, p0=1.1 * truth, budget_ms=1000)
    np.testing.assert_allclose(fit.params, best.params, rtol=1.5e-6)


def test_a_loose_ftol_still_stops_early():
    loose = MODEL.fit(X, Y + 0.1 * np.sin(9 * X), p0=P0, budget_ms=1000, ftol=1e-4)
    tight = MODEL.fit(X, Y + 0.1 * np.sin(9 * X), p0=P0, budget_ms=1000)
    assert loose.reason == "ftol" and loose.steps < tight.steps


def test_ftol_stops_after_one_improving_step():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, ftol=2.0, xtol=1e-300, gtol=1e-300)
    assert r.status == "converged" and r.reason == "ftol" and r.steps == 1


def test_exact_fit_and_linear_solve_report_their_reasons():
    exact = sf.compile("exp(a*x)").fit(X, np.ones_like(X), p0=[0.0], budget_ms=100)
    assert exact.status == "converged" and exact.reason == "exact" and exact.steps == 0
    linear = sf.compile("a*x + b").fit(X, 2.0 * X + 1.0, budget_ms=100)
    assert linear.status == "converged" and linear.reason == "linear"


def test_omitted_tolerances_match_the_documented_defaults():
    plain = MODEL.fit(X, Y, p0=P0, budget_ms=100)
    explicit = MODEL.fit(X, Y, p0=P0, budget_ms=100, ftol=1e-12, xtol=1e-12, gtol=1e-15)
    assert plain.status == "converged" and plain.reason in ("ftol", "xtol", "gtol", "exact")
    assert (explicit.status, explicit.reason, explicit.steps, explicit.nfev) == (
        plain.status,
        plain.reason,
        plain.steps,
        plain.nfev,
    )
    np.testing.assert_array_equal(explicit.params, plain.params)


@pytest.mark.parametrize(
    "kw",
    [{"ftol": -1.0}, {"xtol": float("nan")}, {"gtol": float("inf")}, {"ftol": float("-inf")}],
)
def test_invalid_tolerances_are_rejected(kw):
    name = next(iter(kw))
    with pytest.raises(ValueError, match=name):
        MODEL.fit(X, Y, budget_ms=100, **kw)


def test_a_bound_held_parameter_is_excluded_from_the_gtol_cosine():
    # b is clamped to its upper bound at the start, and the unconstrained optimum
    # (b = 0.7) lies beyond it: with b held, the free set is empty, the cosine is 0
    # and the fit converges on gtol without a step, gradient on b notwithstanding.
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, bounds={"b": (None, 0.5)})
    assert r.status == "converged" and r.reason == "gtol" and r.steps == 0
    assert abs(r.params[1] - 0.5) < 1e-12


def test_reason_is_empty_when_the_fit_did_not_converge():
    r = sf.compile("exp(a*x)").fit([1.0, 2.0], [1.0, 1.0], p0=[1000.0], budget_ms=100)
    assert r.status == "failure" and r.reason == "" and r.message


def test_pooled_tolerances_apply_to_every_job():
    jobs = [("a*exp(-b*x) + c", X, Y), ("a*exp(-b*x) + c", X, Y)]
    pool = sf.Pool(threads=2)
    gtol = pool.fit_many(jobs, budget_ms=100, progress=False, gtol=2.0, ftol=1e-300, xtol=1e-300)
    assert [(r.status, r.reason, r.steps) for r in gtol] == [("converged", "gtol", 0)] * 2
    ftol = pool.fit_many(jobs, budget_ms=100, progress=False, ftol=2.0, xtol=1e-300, gtol=1e-300)
    assert [(r.status, r.reason) for r in ftol] == [("converged", "ftol")] * 2


def test_a_pooled_invalid_tolerance_errors_each_job():
    r = sf.Pool(threads=2).fit_many(
        [("a*exp(-b*x) + c", X, Y)], budget_ms=100, progress=False, ftol=-1.0
    )
    assert r[0].status == "error" and r[0].reason == "" and "ftol" in r[0].message


def test_fit_with_history_accepts_tolerances():
    r = MODEL.fit_with_history(X, Y, p0=P0, budget_ms=100, ftol=2.0, xtol=1e-300, gtol=1e-300)
    assert r.status == "converged" and r.reason == "ftol" and r.steps == 1
    assert len(r.history_loss) == 2


def test_result_sets_every_dataclass_field():
    raw = (["a"], [1.5], 0.25, "converged", "", "ftol", (3, 0.1, 2, 0, None))
    built = sf._result(raw)
    expected = sf.FitResult(
        ("a",), np.asarray([1.5]), 0.25, "converged", "", 3, 0.1, 2, 0, None, "ftol"
    )
    assert set(vars(built)) == {f.name for f in dataclasses.fields(sf.FitResult)}
    assert repr(built) == repr(expected) and built.reason == "ftol" and built["a"] == 1.5
