"""Relative LM step limits (`step_limit`): |Δθᵢ| ≤ r(1 + |θᵢ|) per accepted step.

Exact accepted-step traces are checked in the Rust solver tests; here the public API
checks convergence, route treatment, bounds interaction and validation.
"""

import time

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 60)
Y = 2.0 * np.exp(-0.7 * X) + 0.3


def test_none_matches_default_and_a_never_binding_cap_matches_the_full_fit():
    m = sf.compile("exp(-a*x)*sin(b*x)")  # no linear parameters: always the full route
    y = np.exp(-0.8 * X) * np.sin(2.3 * X)
    base = m.fit(X, y, p0=[0.5, 1.5], budget_ms=200)
    none = m.fit(X, y, p0=[0.5, 1.5], budget_ms=200, step_limit=None)
    wide = m.fit(X, y, p0=[0.5, 1.5], budget_ms=200, step_limit=1e9)
    assert base.success and base.status == "converged"
    for r in (none, wide):
        assert (r.status, r.nfev, r.steps) == (base.status, base.nfev, base.steps)
        np.testing.assert_array_equal(r.params, base.params)


def test_capped_fit_converges_to_the_same_optimum_in_more_steps():
    m = sf.compile("a*exp(-b*x) + c")
    base = m.fit(X, Y, p0=[1, 1, 0], budget_ms=200)
    capped = m.fit(X, Y, p0=[1, 1, 0], budget_ms=200, step_limit=0.1)
    assert base.success and capped.success
    assert capped.steps > base.steps
    np.testing.assert_allclose(capped.params, [2.0, 0.7, 0.3], rtol=1e-9, atol=1e-12)
    assert capped.loss < 1e-20


def test_step_limit_disables_projection_so_linear_parameters_are_capped():
    # Uncapped, a pure-linear model is one exact solve (no LM steps at all). With a
    # step limit — even one that never binds — LM runs over every parameter, linear
    # ones included, instead of variable projection eliminating them.
    x = np.linspace(0, 1, 40)
    m = sf.compile("a*x + b")
    free = m.fit(x, 3 * x + 2, p0=[0, 0], budget_ms=200)
    wide = m.fit_with_history(x, 3 * x + 2, p0=[0, 0], budget_ms=200, step_limit=1e9)
    assert (free.nfev, free.steps) == (1, 0)
    assert wide.steps > 0 and wide.success
    np.testing.assert_allclose(wide.params, [3.0, 2.0], rtol=1e-9, atol=1e-12)
    # The recorded history is the strictly improving accepted trace.
    assert len(wide.history_loss) == wide.steps + 1
    assert np.all(np.diff(wide.history_loss) < 0)
    assert wide.history_loss[-1] == pytest.approx(wide.loss)


def test_step_limit_with_a_fixed_parameter_and_an_active_edge():
    m = sf.compile("a*exp(-b*x) + c")
    fixed = m.fit(X, Y, p0=[1, 0.2, 0], budget_ms=200, bounds={"b": (0.7, 0.7)}, step_limit=0.1)
    assert fixed.success and fixed.params[1] == 0.7
    np.testing.assert_allclose(fixed.params[[0, 2]], [2.0, 0.3], rtol=1e-9, atol=1e-12)
    edge = m.fit(X, Y, p0=[1, 0.2, 0], budget_ms=200, bounds={"b": (None, 0.5)}, step_limit=0.1)
    assert edge.success and edge.params[1] == pytest.approx(0.5)


def test_step_limit_with_a_transform_caps_the_optimised_variable():
    # With transforms the cap bounds steps in z (here z = log b), not in θ;
    # the fit still converges to the same physical optimum.
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(X, Y, p0=[1, 1, 0], budget_ms=200, transforms={"b": "log"}, step_limit=0.1)
    assert r.success and r.loss < 1e-20
    np.testing.assert_allclose(r.params, [2.0, 0.7, 0.3], rtol=1e-9, atol=1e-12)


def test_invalid_step_limits_raise():
    m = sf.compile("a*exp(-b*x) + c")
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="step_limit"):
            m.fit(X, Y, step_limit=bad)


def test_a_tiny_cap_does_not_converge_on_one_clipped_step():
    # Regression: the clipped 1e-12 step's reduction is below ftol, but the fit is
    # nowhere near a minimum (gradient cosine 1); it must crawl, not converge.
    x = np.linspace(0, 1, 40)
    r = sf.compile("a*x").fit(x, 10 * x, p0=[0.0], budget_ms=50, step_limit=1e-12)
    assert r.status != "converged"
    assert r.steps > 1
    assert r.params[0] < 1e-4


def test_damping_retries_do_not_converge_on_a_tiny_xtol_step():
    # Regression: near the stopping point every cap-clipped trial is rejected and
    # damping inflates until the raw step is below xtol; that is not convergence
    # (max gradient cosine there is 0.53), so the status must not be "converged".
    x = np.linspace(0, 5, 80)
    y = 2.0 / (1.0 + 0.5 * x) + 0.3
    m = sf.compile("a/(1+b*x)+c")
    p0 = [-1.47096658468455, 0.4995707431173337, 2.0629061697389446]
    r = m.fit(x, y, p0=p0, budget_ms=500, step_limit=1e-4)
    assert r.status != "converged"


def test_timed_convergence_separable_and_nonlinear_with_and_without_cap():
    # Timed convergence comparison for the capped option (owner review, #271): each fit is
    # timed with a wall clock and the wall time / nfev are printed for the record; no
    # assertion is made on time (it varies by machine and load), only that capped and
    # uncapped fits converge to the same parameters. The separable model ("a*exp(-b*x) + c",
    # linear in a and c) runs its linear parameters as ordinary capped variables because a
    # step limit disables variable projection; the nonlinear model has no linear parameters.
    def timed(label, fit):
        start = time.perf_counter()
        result = fit()
        wall_ms = (time.perf_counter() - start) * 1e3
        print(
            f"{label}: wall={wall_ms:.3f} ms time_ms={result.time_ms:.3f} ms "
            f"nfev={result.nfev} steps={result.steps} status={result.status}"
        )
        return result

    x = np.linspace(0, 5, 600)
    separable = sf.compile("a*exp(-b*x) + c")
    nonlinear = sf.compile("exp(-a*x)*sin(b*x)")
    cases = [
        (
            "separable",
            separable,
            2.0 * np.exp(-0.7 * x) + 0.3,
            [1, 1, 0],
            [2.0, 0.7, 0.3],
        ),
        (
            "nonlinear",
            nonlinear,
            np.exp(-0.8 * x) * np.sin(2.3 * x),
            [0.5, 1.5],
            [0.8, 2.3],
        ),
    ]
    for label, model, y, p0, truth in cases:
        free = timed(
            f"{label} step_limit=None",
            lambda model=model, y=y, p0=p0: model.fit(x, y, p0=p0, budget_ms=500, step_limit=None),
        )
        capped = timed(
            f"{label} step_limit=0.05",
            lambda model=model, y=y, p0=p0: model.fit(x, y, p0=p0, budget_ms=500, step_limit=0.05),
        )
        assert free.success and capped.success, (label, free, capped)
        np.testing.assert_allclose(capped.params, free.params, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(capped.params, truth, rtol=1e-9, atol=1e-12)


def test_pool_and_profile_forward_the_step_limit():
    x = np.linspace(0, 1, 40)
    m = sf.compile("a*x + b")
    (r,) = sf.Pool(threads=2).fit_many(
        [(m, x, 3 * x + 2, [0, 0])], budget_ms=200, progress=False, step_limit=0.5
    )
    assert r.success and r.steps > 0
    np.testing.assert_allclose(r.params, [3.0, 2.0], rtol=1e-9, atol=1e-12)
    (bad,) = sf.Pool(threads=1).fit_many(
        [(m, x, 3 * x + 2)], budget_ms=50, progress=False, step_limit=0.0
    )
    assert bad.status == "error" and "step_limit" in bad.message
    prof = sf.compile("a*exp(-b*x) + c").profile(
        X, Y, fix={"b": [0.5, 0.7]}, p0=[1, 1, 0], budget_ms=200, step_limit=0.2
    )
    assert prof.best()["b"] == 0.7
    assert np.all(np.isfinite(prof.loss))
