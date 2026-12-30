"""Large sums of local terms take the sparse solve. Each case is checked against the truth."""

import numpy as np
import pytest

import symbfitrs


def _sum(terms):
    if len(terms) == 1:
        return terms[0]
    half = len(terms) // 2
    return f"({_sum(terms[:half])} + {_sum(terms[half:])})"


def _peaks(shared_width):
    k = 180
    rng = np.random.default_rng(1)
    x = rng.permutation(np.linspace(0.0, k, 8 * k))
    height, centre = rng.uniform(0.6, 1.8, k), np.arange(k) + 0.5
    width = "s" if shared_width else "0.25"
    terms = [f"h{i}*exp(-((x - c{i})/{width})^2)" for i in range(k)]
    names = [f"h{i}" for i in range(k)] + [f"c{i}" for i in range(k)]
    truth, start = np.r_[height, centre], np.r_[height * 0.8, centre + 0.03]
    if shared_width:
        names, truth, start = [*names, "s"], np.r_[truth, 0.25], np.r_[start, 0.27]
    return _sum(terms), names, x, truth, start


def _hats():
    k = 347
    x = np.linspace(0.0, 1.0, 8 * k)
    knots = np.linspace(0.0, 1.0, k)
    terms = [f"a{i}*max(1 - abs(x - {t!r})*{k - 1}, 0)" for i, t in enumerate(knots.tolist())]
    terms.append("c*exp(-((x - m)/s)^2)")
    names = [f"a{i}" for i in range(k)] + ["c", "m", "s"]
    truth = np.r_[1.0 + 0.3 * np.sin(4.0 * knots), 0.8, 0.5, 0.15]
    return _sum(terms), names, x, truth, np.r_[truth[:k] * 0.95, 0.76, 0.51, 0.16]


@pytest.mark.parametrize(
    "case", [_peaks(False), _peaks(True), _hats()], ids=["peaks", "shared_width", "hats"]
)
def test_large_local_model_is_recovered(case):
    expr, names, x, truth, start = case
    model = symbfitrs.compile(expr, params=names)
    y = model.predict(x, truth)
    fit = model.fit(x, y, p0=start, budget_ms=60000)
    assert fit.status == "converged"
    assert fit.loss <= 1e-20
    np.testing.assert_allclose(fit.params, truth, rtol=1e-6, atol=1e-6)


def test_work_limit_is_reported():
    expr, names, x, truth, start = _peaks(False)
    model = symbfitrs.compile(expr, params=names)
    y = model.predict(x, truth)
    assert model.fit(x, y, p0=start, max_nfev=0, budget_ms=60000).status == "max_nfev"
    assert model.fit(x, y, p0=start, max_iterations=1, budget_ms=60000).status == "max_iterations"


def test_nearly_empty_peak_does_not_end_the_fit():
    """A peak that starts just off the data has a tiny column, whose exact linear solve is a
    huge height; every later step then looked small and the fit stopped as converged."""
    expr, names, x, truth, start = _peaks(False)
    off = start.copy()
    off[180], off[360 - 1] = -0.6, 181.0
    width = expr.replace("/0.25)^2", "/0.05)^2")
    narrow = symbfitrs.compile(width, params=names)
    fit = narrow.fit(x, narrow.predict(x, truth), p0=off, max_iterations=3, budget_ms=60000)
    assert fit.status == "max_iterations"
    assert np.abs(np.asarray(fit.params)[:180]).max() < 1e6


def test_fit_out_of_time_still_returns_its_start():
    expr, names, x, truth, start = _peaks(False)
    model = symbfitrs.compile(expr, params=names)
    fit = model.fit(x, model.predict(x, truth), p0=start, budget_ms=1e-3)
    assert fit.status == "deadline"
    assert np.isfinite(fit.loss)
    # The heights are linear, so the start already has them solved.
    np.testing.assert_array_equal(fit.params[180:], start[180:])


def test_large_dense_model_goes_straight_to_the_dense_solve():
    """Every term acts on every point, so the sparse solve leaves it before evaluating it: the
    first result is already the dense solve's, with the heights solved."""
    k = 180
    x = np.linspace(0.0, 2.0 * np.pi, 2 * k + 40, endpoint=False)
    names = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
    model = symbfitrs.compile(_sum([f"a{i}*exp(sin(b{i}*x))" for i in range(k)]), params=names)
    truth = np.r_[np.linspace(0.5, 1.5, k), np.arange(1.0, k + 1.0)]
    y = model.predict(x, truth)
    start = np.r_[np.ones(k), truth[k:]]
    fit = model.fit_with_history(x, y, p0=start, budget_ms=60000)
    assert fit.history_loss[0] <= 1e-18
    out_of_time = model.fit(x, y, p0=start, budget_ms=1e-3)
    assert out_of_time.status == "deadline"
    assert np.isfinite(out_of_time.loss)
