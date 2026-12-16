"""Deterministic work budgets: budget_ms=None with max_iterations/max_nfev."""

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 60)
Y = 2.0 * np.exp(-0.7 * X) + 0.3
LOG_X = np.array([0.1 + (4.9 / 59.0) * i for i in range(60)])
LOG_Y = np.array([2.0 * np.log(1.5 * t) + 1.0 for t in LOG_X])


def _same(a, b):
    assert (a.status, a.nfev, a.steps, a.n_nonfinite) == (
        b.status,
        b.nfev,
        b.steps,
        b.n_nonfinite,
    )
    assert a.loss == b.loss
    np.testing.assert_array_equal(a.params, b.params)


def test_single_fit_counts_without_a_deadline():
    m = sf.compile("a*exp(-b*x) + c")
    zero = m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_nfev=0)
    assert (zero.status, zero.nfev, zero.steps) == ("max_nfev", 0, 0)
    assert np.isnan(zero.loss) and not zero.success
    np.testing.assert_array_equal(zero.params, [1.0, 1.0, 0.0])
    one = m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_nfev=1)
    assert (one.status, one.nfev, one.steps) == ("max_nfev", 1, 0)
    assert np.isfinite(one.loss)
    held = m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_iterations=0)
    assert (held.status, held.steps, held.nfev) == ("max_iterations", 0, 1)
    two = m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_iterations=2)
    assert (two.status, two.steps) == ("max_iterations", 2)
    assert two.loss < held.loss
    free = m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_nfev=10000)
    assert free.status == "converged" and free.success
    np.testing.assert_allclose(free.params, [2.0, 0.7, 0.3], rtol=1e-10)


def test_budget_ms_none_requires_a_work_limit():
    m = sf.compile("a*exp(-b*x) + c")
    with pytest.raises(ValueError, match="requires max_iterations, max_nfev or max_steps"):
        m.fit(X, Y, p0=[1, 1, 0], budget_ms=None)
    with pytest.raises(ValueError):
        m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_nfev=-1)
    with pytest.raises(ValueError):
        sf.Pool(2).fit_many([(m, X, Y)], budget_ms=None, progress=False)
    # `max_steps` is the same accepted-step cap, so it counts as the work limit
    assert m.fit(X, Y, p0=[1, 1, 0], budget_ms=None, max_steps=2).steps <= 2


def test_linear_route_counts_its_single_evaluation():
    m = sf.compile("a*x + c")
    y = 3.0 * X + 1.0
    zero = m.fit(X, y, budget_ms=None, max_nfev=0)
    assert (zero.status, zero.nfev, zero.steps) == ("max_nfev", 0, 0)
    assert np.isnan(zero.loss)
    one = m.fit(X, y, budget_ms=None, max_nfev=1)
    assert (one.status, one.nfev, one.steps) == ("converged", 1, 0)
    assert one.loss < 1e-25
    held = m.fit(X, y, budget_ms=None, max_iterations=0)
    assert (held.status, held.steps) == ("converged", 0)


def test_pool_is_reproducible_across_worker_counts_without_a_deadline():
    jobs = [
        ("a*exp(-b*x) + c", X, Y, [1, 1, 0]),
        ("a*log(b*x) + c", LOG_X, LOG_Y, [1, 0.2, 0]),
        ("exp(-a*x)*sin(b*x) + c", X, np.exp(-0.8 * X) * np.sin(2.3 * X) + 0.4, [0.5, 1.5, 0]),
        ("a*x + c", X, 3.0 * X + 1.0, None),
        ("sqrt(a)", X, np.full_like(X, -10.0), [1.0]),
    ]
    one = sf.Pool(1).fit_many(jobs, budget_ms=None, max_nfev=7, progress=False)
    four = sf.Pool(4).fit_many(jobs, budget_ms=None, max_nfev=7, progress=False)
    for a, b in zip(one, four, strict=True):
        _same(a, b)
    # The log job really stopped on the evaluation limit.
    assert (one[1].status, one[1].nfev) == ("max_nfev", 7)
    assert (one[3].status, one[3].nfev, one[3].steps) == ("converged", 1, 0)
    # The sqrt job's first trial is non-finite by construction: from a=1
    # the Gauss-Newton step lands near a=-21, where sqrt is NaN (margin
    # ~21 against the domain edge at 0), so the capped run necessarily
    # spent evaluations on non-finite trials on any rounding path.
    assert (one[4].status, one[4].nfev) == ("max_nfev", 7)
    assert 0 < one[4].n_nonfinite <= one[4].nfev
    assert np.isfinite(one[4].loss)
    one_i = sf.Pool(1).fit_many(jobs, budget_ms=None, max_iterations=2, progress=False)
    four_i = sf.Pool(4).fit_many(jobs, budget_ms=None, max_iterations=2, progress=False)
    for a, b in zip(one_i, four_i, strict=True):
        _same(a, b)
    assert (one_i[1].status, one_i[1].steps) == ("max_iterations", 2)
    # Two accepted steps on the sqrt job necessarily spent non-finite
    # trials before the first acceptance (see above).
    assert (one_i[4].status, one_i[4].steps) == ("max_iterations", 2)
    assert one_i[4].nfev > one_i[4].steps + 1 and one_i[4].n_nonfinite > 0


def test_work_limits_skip_the_staged_estimator():
    # A recognised peak shape (the staged start's work floor is m*p >= 384):
    # the estimator would move the start to about [2.01, 0.50, 0.096, 0.32]
    # before any counted evaluation, so a zero budget must return p0 instead.
    x = 0.01 + 0.99 * np.arange(128) / 127.0
    y = 2.0 / (1.0 + (-0.5 + x) ** 2 / 0.01) + 0.3
    m = sf.compile("a/(1 + (-b + x)**2/c**2) + d")
    zero = m.fit(x, y, p0=[9, 9, 9, 9], budget_ms=None, max_nfev=0)
    assert (zero.status, zero.nfev, zero.steps) == ("max_nfev", 0, 0)
    np.testing.assert_array_equal(zero.params, [9.0, 9.0, 9.0, 9.0])
    assert np.isnan(zero.loss)
    one = m.fit(x, y, p0=[9, 9, 9, 9], budget_ms=None, max_nfev=1)
    assert (one.status, one.nfev, one.steps) == ("max_nfev", 1, 0)
    # The single counted evaluation is the initial projection at the caller's
    # nonlinear start (b, c) = (9, 9), not the estimator's near-fit start.
    np.testing.assert_array_equal(one.params[1:3], [9.0, 9.0])
    held = m.fit(x, y, p0=[9, 9, 9, 9], budget_ms=None, max_iterations=0)
    assert (held.status, held.steps, held.nfev) == ("max_iterations", 0, 1)
    np.testing.assert_array_equal(held.params[1:3], [9.0, 9.0])
    # Deadline-only fits keep the estimator-assisted trajectory.
    free = m.fit(x, y, p0=[9, 9, 9, 9], budget_ms=10000)
    assert free.status == "converged"
    np.testing.assert_allclose(free.params, [2.0, 0.5, 0.1, 0.3], rtol=0, atol=1e-6)
