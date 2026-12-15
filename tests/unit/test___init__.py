"""Each stopping criterion can be driven, disabled and reported on its own."""

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 50)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
MODEL = sf.compile("a*exp(-b*x) + c")
P0 = [1.0, 1.0, 0.0]


def test_gtol_stops_before_any_step():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, gtol=2.0, ftol=0, xtol=0)
    assert r.status == "converged" and r.converged and r.success
    assert r.reason == "gtol" and r.steps == 0


def test_xtol_stops_before_the_trial_step_is_taken():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, xtol=1e6, ftol=0, gtol=0)
    assert r.status == "converged" and r.reason == "xtol" and r.steps == 0


def test_ftol_stops_after_one_improving_step():
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, ftol=2.0, xtol=0, gtol=0)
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
    gtol = pool.fit_many(jobs, budget_ms=100, progress=False, gtol=2.0, ftol=0, xtol=0)
    assert [(r.status, r.reason, r.steps) for r in gtol] == [("converged", "gtol", 0)] * 2
    ftol = pool.fit_many(jobs, budget_ms=100, progress=False, ftol=2.0, xtol=0, gtol=0)
    assert [(r.status, r.reason) for r in ftol] == [("converged", "ftol")] * 2


def test_a_pooled_invalid_tolerance_errors_each_job():
    r = sf.Pool(threads=2).fit_many(
        [("a*exp(-b*x) + c", X, Y)], budget_ms=100, progress=False, ftol=-1.0
    )
    assert r[0].status == "error" and r[0].reason == "" and "ftol" in r[0].message


def test_fit_with_history_accepts_tolerances():
    r = MODEL.fit_with_history(X, Y, p0=P0, budget_ms=100, ftol=2.0, xtol=0, gtol=0)
    assert r.status == "converged" and r.reason == "ftol" and r.steps == 1
    assert len(r.history_loss) == 2


def test_zero_tolerances_do_not_fire_on_an_exactly_zero_gradient():
    # a^2 * x has a zero Jacobian column at a = 0, so the gradient cosine and
    # the LM step are both exactly 0. With every tolerance disabled the fit
    # must not report convergence from a test it switched off.
    r = sf.compile("a^2*x").fit(X, Y, p0=[0.0], budget_ms=100, ftol=0, xtol=0, gtol=0)
    assert r.status == "stalled" and r.reason == "" and r.steps == 0
    # Disabling only gtol leaves the default xtol to fire on the zero step.
    r = sf.compile("a^2*x").fit(X, Y, p0=[0.0], budget_ms=100, gtol=0)
    assert r.status == "converged" and r.reason == "xtol" and r.steps == 0


def test_a_bound_held_fit_with_gtol_disabled_reports_xtol_not_gtol():
    # Same bound-held start as the gtol test above: the free set is empty, so
    # with gtol off the empty (zero-norm) step is what an enabled xtol fires
    # on; with xtol also off, nothing may claim convergence.
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, bounds={"b": (None, 0.5)}, gtol=0)
    assert r.status == "converged" and r.reason == "xtol" and r.steps == 0
    r = MODEL.fit(X, Y, p0=P0, budget_ms=100, bounds={"b": (None, 0.5)}, gtol=0, xtol=0, ftol=0)
    assert r.status == "stalled" and r.reason == "" and r.steps == 0
