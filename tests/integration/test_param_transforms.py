"""Opt-in `log` / bounded `logit` parameter transforms: physical starts and
results throughout, Jacobians by the chain rule, and the documented
interactions with bounds and variable projection."""

import numpy as np
import pytest

import symbfitrs as sf

X = np.linspace(0, 5, 60)
Y = 2.0 * np.exp(-0.7 * X) + 0.3


def test_log_transform_recovers_a_width_spanning_orders_of_magnitude():
    x = np.linspace(0, 2000, 80)
    y = 2.0 * np.exp(-x / 800.0) + 0.3
    m = sf.compile("a*exp(-x/w) + c")
    r = m.fit(x, y, p0=[1.0, 1.0, 0.0], transforms={"w": "log"}, budget_ms=100)
    assert r.success and r.loss < 1e-20
    np.testing.assert_allclose(r.params, [2.0, 800.0, 0.3], rtol=1e-8)


def test_log_transform_matches_the_explicit_reparameterisation():
    # The named transform must land on the same optimum as rewriting the
    # expression with exp(z) by hand, from the equivalent start.
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(X, Y, p0=[1.0, 1.0, 0.0], transforms={"b": "log"}, budget_ms=100)
    e = sf.compile("a*exp(-exp(z)*x) + c")
    er = e.fit(X, Y, p0=[1.0, 0.0, 0.0], budget_ms=100)  # z = log(1) = 0
    assert r.success and er.success
    assert r.loss == pytest.approx(er.loss, rel=1e-9, abs=1e-25)
    assert r["b"] == pytest.approx(np.exp(er["z"]), rel=1e-7)
    assert r["a"] == pytest.approx(er["a"], rel=1e-7)
    assert r["c"] == pytest.approx(er["c"], rel=1e-7)


def test_logit_transform_matches_the_explicit_reparameterisation():
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(X, Y, p0=[1.0, 1.0, 0.0], transforms={"b": ("logit", 0.0, 2.0)}, budget_ms=100)
    e = sf.compile("a*exp(-(2/(1+exp(-z)))*x) + c")
    # b0 = 1 is the logit midpoint of (0, 2), so z0 = 0.
    er = e.fit(X, Y, p0=[1.0, 0.0, 0.0], budget_ms=100)
    assert r.success and er.success
    assert r.loss == pytest.approx(er.loss, rel=1e-9, abs=1e-25)
    assert r["b"] == pytest.approx(2.0 / (1.0 + np.exp(-er["z"])), rel=1e-7)
    assert 0.0 < r["b"] < 2.0


def test_transformed_fit_stays_positive_with_no_bounds():
    r = sf.compile("a*exp(-b*x) + c").fit(
        X, -Y, p0=[1.0, 1.0, 0.0], transforms={"b": "log"}, budget_ms=100
    )
    assert r["b"] > 0.0  # -Y wants b wherever; positivity is structural


def test_log_bounds_bind_in_physical_units():
    m = sf.compile("a*exp(-b*x) + c")
    r = m.fit(
        X, Y, p0=[1.0, 0.2, 0.0], bounds={"b": (None, 0.5)}, transforms={"b": "log"}, budget_ms=100
    )  # the true b is 0.7
    assert r["b"] == pytest.approx(0.5)
    assert r.success


def test_logit_bounds_are_the_interval_and_narrower_bounds_bind():
    m = sf.compile("a*exp(-b*x) + c")
    same = m.fit(
        X,
        Y,
        p0=[1.0, 1.0, 0.0],
        bounds={"b": (0.0, 2.0)},
        transforms={"b": ("logit", 0.0, 2.0)},
        budget_ms=100,
    )
    plain = m.fit(X, Y, p0=[1.0, 1.0, 0.0], transforms={"b": ("logit", 0.0, 2.0)}, budget_ms=100)
    np.testing.assert_allclose(same.params, plain.params, rtol=1e-10)
    narrow = m.fit(
        X,
        Y,
        p0=[1.0, 0.2, 0.0],
        bounds={"b": (0.0, 0.5)},
        transforms={"b": ("logit", 0.0, 2.0)},
        budget_ms=100,
    )
    assert narrow["b"] == pytest.approx(0.5, abs=1e-12)


def test_invalid_starts_and_specs_are_errors():
    m = sf.compile("a*exp(-b*x) + c")
    for kwargs in (
        {"p0": [1.0, 0.0, 0.0], "transforms": {"b": "log"}},
        {"p0": [1.0, -2.0, 0.0], "transforms": {"b": "log"}},
        {"p0": [1.0, 0.0, 0.0], "transforms": {"b": ("logit", 0.0, 2.0)}},
        {"p0": [1.0, 2.0, 0.0], "transforms": {"b": ("logit", 0.0, 2.0)}},
        {"p0": [1.0, 3.0, 0.0], "transforms": {"b": ("logit", 0.0, 2.0)}},
        {"transforms": {"nope": "log"}},
        {"transforms": {"b": ("logit", 1.0, 1.0)}},
        {"transforms": {"b": ("logit", 2.0, 0.0)}},
        {"transforms": {"b": ("logit", 0.0, np.inf)}},
        {"transforms": {"b": ("logit", -1e308, 1e308)}},  # span overflows f64
        {"transforms": {"b": "sqrt"}},
        {
            "p0": [1.0, 1.0, 0.0],
            "bounds": {"b": (2.0, 3.0)},
            "transforms": {"b": ("logit", 0.0, 2.0)},
        },
        {"bounds": {"b": (None, 0.0)}, "transforms": {"b": "log"}},
    ):
        with pytest.raises(ValueError):
            m.fit(X, Y, budget_ms=50, **kwargs)
    # The default start (all ones) is itself outside (2, 3): named, not silent.
    with pytest.raises(ValueError, match="transform"):
        m.fit(X, Y, transforms={"c": ("logit", 2.0, 3.0)})


def test_transform_on_a_linear_parameter_turns_variable_projection_off():
    # Both parameters are linear; log on `a` makes the problem nonlinear in
    # z = log a, so the fit runs as full LM and still finds the optimum.
    m = sf.compile("a*x + b")
    r = m.fit(X, 2.0 * X + 1.0, p0=[1.0, 0.0], transforms={"a": "log"}, budget_ms=100)
    assert r.success
    np.testing.assert_allclose(r.params, [2.0, 1.0], rtol=1e-9)
    # With a negative true slope the log parameter simply cannot go there:
    # the result stays at a >= 0 rather than crossing to the linear optimum.
    neg = m.fit(X, -2.0 * X + 1.0, p0=[1.0, 0.0], transforms={"a": "log"}, budget_ms=100)
    assert neg["a"] >= 0.0
    assert neg.loss > 1e-6


def test_transform_on_a_nonlinear_parameter_keeps_variable_projection():
    # a and c are linear and eliminated exactly; only b is transformed.
    r = sf.compile("a*exp(-b*x) + c").fit(
        X, Y, p0=[1.0, 1.0, 0.0], transforms={"b": "log"}, budget_ms=100
    )
    assert r.success and r.loss < 1e-20
    np.testing.assert_allclose(r.params, [2.0, 0.7, 0.3], rtol=1e-9)


def test_logit_wide_finite_interval_fit_converges():
    # Span 1e200: (t-lo)*(hi-t) overflows f64, but the derivative and the
    # Jacobian column (x ~ 1e-200) are finite, so the fit must converge.
    x = np.linspace(0, 1, 20) * 1e-200
    r = sf.compile("b*x").fit(
        x, 5e199 * x, p0=[1e199], transforms={"b": ("logit", 0.0, 1e200)}, budget_ms=200
    )
    assert r.success and r.loss < 1e-25
    np.testing.assert_allclose(r.params, [5e199], rtol=1e-12)


def test_no_transforms_is_unchanged_and_history_variant_agrees():
    m = sf.compile("a*exp(-b*x) + c")
    base = m.fit(X, Y, budget_ms=100)
    assert (base.status, base.nfev) == ("converged", 6)
    hist = m.fit_with_history(X, Y, p0=[1.0, 1.0, 0.0], transforms={"b": "log"}, budget_ms=100)
    plain = m.fit(X, Y, p0=[1.0, 1.0, 0.0], transforms={"b": "log"}, budget_ms=100)
    np.testing.assert_array_equal(hist.params, plain.params)
    assert hist.history_loss[-1] == hist.loss
