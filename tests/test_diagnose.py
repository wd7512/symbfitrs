"""Model.diagnose: conditioning, identifiability and standard errors, computed only on request."""

import dataclasses

import numpy as np
import pytest
from scipy.optimize import curve_fit

import symbfitrs as sf

RNG = np.random.default_rng(0)
X = np.linspace(0, 5, 100)
Y = 2.0 * np.exp(-0.7 * X) + 0.3 + 0.01 * RNG.standard_normal(X.size)
EXPR = "a*exp(-b*x) + c"


def _f(x, a, b, c):
    return a * np.exp(-b * x) + c


def test_identifiable_model_matches_curve_fit():
    m = sf.compile(EXPR)
    r = m.fit(X, Y, p0=[1, 1, 0], budget_ms=200)
    d = m.diagnose(X, Y, r)
    assert d.identifiable and d.rank == 3 and d.warnings == ()
    assert d.free == ("a", "b", "c") and d.fixed == () and d.at_bound == ()
    assert 1 < d.cond < 100 and d.dof == X.size - 3
    _, pcov = curve_fit(_f, X, Y, p0=r.params)
    np.testing.assert_allclose(d.cov, pcov, rtol=1e-6)
    np.testing.assert_allclose(d.stderr, np.sqrt(np.diag(pcov)), rtol=1e-6)
    np.testing.assert_allclose(np.diag(d.corr), 1.0)
    # a plain parameter vector works too
    np.testing.assert_allclose(m.diagnose(X, Y, r.params).cov, d.cov)


def test_weights_are_one_over_sigma():
    sigma = np.linspace(0.005, 0.02, X.size)
    m = sf.compile(EXPR)
    r = m.fit(X, Y, p0=[1, 1, 0], weights=1 / sigma, budget_ms=200)
    d = m.diagnose(X, Y, r, weights=1 / sigma)
    _, pcov = curve_fit(_f, X, Y, p0=r.params, sigma=sigma, absolute_sigma=True)
    assert d.sigma == 1.0
    np.testing.assert_allclose(d.cov, pcov, rtol=1e-6)


def test_redundant_parameters_are_not_identifiable():
    m = sf.compile("a*exp(-(b + c)*x)")
    y = 2.0 * np.exp(-0.7 * X) + 0.01 * RNG.standard_normal(X.size)
    r = m.fit(X, y, p0=[1, 0.1, 0.1], budget_ms=200)
    assert r.status == "converged"  # the fit itself does not notice
    d = m.diagnose(X, y, r)
    assert not d.identifiable and d.rank == 2 and d.cond == np.inf
    assert d.cov is None and d.stderr is None and d.corr is None
    (direction,) = d.unidentified
    assert set(direction) == {"b", "c"}
    assert direction["b"] == pytest.approx(-direction["c"]) and direction["b"] > 0
    assert any("b and c are not identifiable" in w for w in d.warnings)


def test_parameter_without_effect():
    m = sf.compile("a*exp(-b*x) + c + 0*d")
    r = m.fit(X, Y, p0=[1, 1, 0, 1], budget_ms=200)
    d = m.diagnose(X, Y, r)
    assert d.rank == 3 and d.unidentified == ({"d": 1.0},)
    assert "d has no effect on the model at these parameters" in d.warnings


def test_close_rates_are_flagged_as_correlated():
    x = np.linspace(0, 8, 200)
    y = np.exp(-x) + np.exp(-1.15 * x) + 0.001 * RNG.standard_normal(x.size)
    m = sf.compile("a1*exp(-k1*x) + a2*exp(-k2*x)")
    r = m.fit(x, y, p0=[1, 0.8, 1, 1.4], budget_ms=200)
    d = m.diagnose(x, y, r)
    assert d.identifiable and d.cond > 1e3
    assert len(d.warnings) == 1 and "strongly correlated" in d.warnings[0]
    assert "a1/a2" in d.warnings[0]
    # a lower condition threshold also reports the ill-conditioning itself
    assert any("ill-conditioned" in w for w in m.diagnose(x, y, r, cond_warn=1e3).warnings)


def test_scale_alone_is_not_ill_conditioning():
    x = np.linspace(0, 5000, 200)
    y = 3 * np.exp(-x / 1000) + 0.5 + 0.01 * RNG.standard_normal(x.size)
    m = sf.compile("a*exp(-x/t) + c")
    r = m.fit(x, y, p0=[1, 500, 0], budget_ms=200)
    d = m.diagnose(x, y, r)
    assert d.cond_unscaled > 1e3 and d.cond < 10 and d.warnings == ()


def test_fixed_and_bounded_parameters_are_left_out():
    m = sf.compile(EXPR)
    r = m.fit(X, Y, p0=[1, 1, 0], bounds={"c": (0.3, 0.3)}, budget_ms=200)
    d = m.diagnose(X, Y, r, bounds={"c": (0.3, 0.3)})
    assert d.fixed == ("c",) and d.free == ("a", "b") and d.warnings == ()
    assert np.isnan(d.stderr[2]) and np.all(np.isfinite(d.stderr[:2]))

    r = m.fit(X, Y, p0=[1, 1, 0], bounds={"b": (0.8, None)}, budget_ms=200)
    assert r["b"] == pytest.approx(0.8)
    d = m.diagnose(X, Y, r, bounds={"b": (0.8, None)})
    assert d.at_bound == ("b",) and d.free == ("a", "c")
    assert "b is on a bound: left out of the covariance" in d.warnings


def test_prior_adds_its_precision():
    m = sf.compile("a*exp(-(b + c)*x)")
    y = 2.0 * np.exp(-0.7 * X)
    prior = ([2.0, 0.3, 0.4], np.diag([0.01, 0.01, 0.02]))
    r = m.fit(X, y, p0=[1, 0.1, 0.1], prior=prior, budget_ms=200)
    d = m.diagnose(X, y, r, prior=prior)
    assert d.rank == 2 and d.sigma == 1.0
    jac = m.jacobian(X, r.params)
    np.testing.assert_allclose(d.cov, np.linalg.inv(jac.T @ jac + np.linalg.inv(prior[1])),
                               rtol=1e-8)  # fmt: skip
    assert any("the prior fixes the rest" in w for w in d.warnings)


def test_multi_start_result_is_diagnosed_at_its_best_start():
    m = sf.compile(EXPR)
    r = m.fit(X, Y, p0=[[1, 1, 0], [5, 3, 1]], budget_ms=200)
    np.testing.assert_allclose(m.diagnose(X, Y, r).cov, m.diagnose(X, Y, r.params).cov)


def test_no_degrees_of_freedom():
    x = np.array([0.0, 1.0, 2.0])
    m = sf.compile(EXPR)
    d = m.diagnose(x, _f(x, 2, 0.7, 0.3), [2, 0.7, 0.3])
    assert d.dof == 0 and d.cov is None
    assert "no degrees of freedom left to estimate the noise level" in d.warnings


def test_scaled_redundant_direction_has_no_inactive_parameter():
    m = sf.compile("(a + 0.0001*b)*x")
    d = m.diagnose(X, X, [1, 0])
    assert d.rank == 1
    assert "b is not separately identifiable from the other parameters" in d.warnings


def test_indefinite_prior_is_rejected():
    m = sf.compile(EXPR)
    with pytest.raises(ValueError, match="positive definite"):
        m.diagnose(X, Y, [2, 0.7, 0.3], prior=([2, 0.7, 0.3], np.diag([1, -1, 1])))


@pytest.mark.parametrize("mean,cov", [([np.nan], [[1.0]]), ([0.0], [[np.nan]])])
def test_nonfinite_prior_is_rejected(mean, cov):
    m = sf.compile("a*x")
    with pytest.raises(ValueError, match="finite"):
        m.diagnose([2], [4], [2], prior=(mean, cov))


@pytest.mark.parametrize("v,want", [(1e308, 0.25), (1e-320, 0.0)])
def test_extreme_finite_prior_covariance(v, want):
    m = sf.compile("a*x")
    _, factor = sf._prior(1, ([0], [[v]]))
    assert np.all(np.isfinite(factor))
    d = m.diagnose([2], [4], [2], prior=([0], [[v]]))
    np.testing.assert_allclose(d.cov, [[want]])


def test_nonsymmetric_prior_covariance_is_symmetrised():
    m = sf.compile("a*x + b")
    x, y = np.linspace(0, 1, 20), np.linspace(1, 4, 20)
    w = np.full(x.size, 10.0)
    cov = np.array([[0.25, 0.04], [0.0, 0.04]])  # symmetrisation is positive definite
    r = m.fit(x, y, weights=w, prior=([2.0, 0.0], cov), budget_ms=100)
    a = np.column_stack([x, np.ones_like(x)]) * w[:, None]
    prec = np.linalg.inv(0.5 * (cov + cov.T))
    exact = np.linalg.solve(a.T @ a + prec, a.T @ (w * y) + prec @ [2.0, 0.0])
    np.testing.assert_allclose(r.params, exact, rtol=1e-8)


def test_known_noise_with_no_residual_degrees_of_freedom():
    m = sf.compile("a*x")
    d = m.diagnose([2], [4], [2], weights=[1])
    assert d.dof == 0 and d.warnings == ()
    np.testing.assert_allclose(d.stderr, [0.5])


def test_bad_input():
    m = sf.compile(EXPR)
    with pytest.raises(ValueError):
        m.diagnose(X, Y, [1.0, 2.0])
    with pytest.raises(ValueError):
        m.diagnose(X, Y, [1.0, np.nan, 0.0])
    with pytest.raises(ValueError):
        m.diagnose(X, Y[:-1], [1.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        m.diagnose(X, Y, [1.0, 1.0, 0.0], weights=np.ones(3))


# --- the fitting path never pays for diagnostics -------------------------------------------


def test_fit_paths_never_compute_diagnostics(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("diagnostics ran during a fit")

    monkeypatch.setattr(sf.Model, "diagnose", boom)
    monkeypatch.setattr(sf.Model, "jacobian", boom)
    m = sf.compile(EXPR)
    m.fit(X, Y, budget_ms=20)
    m.fit(X, Y, p0=[[1, 1, 0], [2, 1, 0]], weights=np.ones(X.size), bounds={"c": (0, 1)},
          trace=True, max_steps=50, budget_ms=20)  # fmt: skip
    m.fit(X, Y, prior=([2, 0.7, 0.3], np.eye(3)), budget_ms=20)
    m.fit(X, Y, method="adam", max_steps=20, budget_ms=20)
    sf.Pool(1).fit_many([(m, X, Y), (EXPR, X, Y)], budget_ms=20, progress=False)
    m.profile(X, Y, fix={"b": [0.6, 0.7]}, threads=1, budget_ms=20)


def test_fit_result_gained_no_per_fit_fields():
    # FitResult is built for every fit; diagnostics live in Diagnostics, not here.
    assert [f.name for f in dataclasses.fields(sf.FitResult)] == [
        "names", "params", "loss", "status", "message", "nfev", "time_ms", "n_nonfinite",
        "history_ms", "history_loss", "steps", "trace", "start_losses", "start_params",
    ]  # fmt: skip
