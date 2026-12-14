"""Piecewise models through the public Python API."""

import numpy as np
import pytest

import symbfitrs


@pytest.mark.parametrize(
    ("op", "values"),
    [("<", [1, 0, 0]), ("<=", [1, 1, 0]), (">", [0, 0, 1]), (">=", [0, 1, 1])],
)
def test_comparison_precedence(op, values):
    model = symbfitrs.compile(f"x + 1 {op} 2 * a")
    assert model.linear == []
    np.testing.assert_array_equal(model.predict([0, 1, 2], [1]), values)
    np.testing.assert_array_equal(model.jacobian([0, 1, 2], [1]), 0)


@pytest.mark.parametrize("expr", ["0 < x < a", "where(x, a)", "clip(x, a, 2, 3)", "x => a"])
def test_invalid_piecewise(expr):
    with pytest.raises(ValueError):
        symbfitrs.compile(expr)


def test_selected_derivatives_and_linear_parameters():
    model = symbfitrs.compile("where(x >= centre, right, left)")
    assert model.linear == ["right", "left"]
    x = [-1, 0, 1]
    np.testing.assert_array_equal(model.predict(x, [0, 2, 3]), [3, 2, 2])
    np.testing.assert_array_equal(model.jacobian(x, [0, 2, 3]), [[0, 0, 1], [0, 1, 0], [0, 1, 0]])
    assert symbfitrs.compile("where(k, a, b)").linear == ["a", "b"]


def test_inactive_domain_errors():
    model = symbfitrs.compile("where(x > 0, log(a*x), where(x < 0, sqrt(-a*x), 0))")
    x = [-2, 0, 2]
    np.testing.assert_allclose(model.predict(x, [2]), [2, 0, np.log(4)])
    np.testing.assert_allclose(model.jacobian(x, [2]), [[0.5], [0], [0.5]])


def test_numeric_switch_and_repeated_operands():
    model = symbfitrs.compile("where(k, x+a, a)")
    np.testing.assert_array_equal(model.predict([1, 2], [-3, 4]), [5, 6])
    np.testing.assert_array_equal(model.predict([1, 2], [0, 4]), [4, 4])
    repeated = symbfitrs.compile("where(x+a, x+a, x+a) + (x+a)**2")
    np.testing.assert_array_equal(repeated.predict([-1, 0, 1], [1]), [0, 2, 6])


def test_nonfinite_comparisons():
    model = symbfitrs.compile("where(log(x) <= log(x), a, -a)")
    np.testing.assert_allclose(model.predict([-1, 0, 1], [2]), [np.nan, 2, 2])


def test_clip_matches_min_max_including_ties():
    x = [-2, -1, 0, 1, 2]
    model = symbfitrs.compile("clip(a*x, -1, 1)")
    expanded = symbfitrs.compile("min(max(a*x, -1), 1)")
    np.testing.assert_array_equal(model.predict(x, [1]), [-1, -1, 0, 1, 1])
    np.testing.assert_array_equal(model.jacobian(x, [1]), expanded.jacobian(x, [1]))


def test_asymmetric_peak_from_symmetric_start():
    model = symbfitrs.compile(
        "a*exp(-0.5*(abs(wrap(x-c))/where(wrap(x-c)>=0, wr, wl))**p)",
        params=["a", "c", "wr", "wl", "p"],
    )
    assert model.linear == ["a"]
    x = np.linspace(-2, 2, 101)
    d = x - 0.15
    y = 3 * np.exp(-0.5 * (np.abs(d) / np.where(d >= 0, 0.8, 0.4)) ** 2.3)
    theta = np.array([3, 0.15, 0.8, 0.4, 2.3])
    for j, delta in enumerate(np.eye(5) * 1e-6):
        diff = (model.predict(x, theta + delta) - model.predict(x, theta - delta)) / 2e-6
        np.testing.assert_allclose(model.jacobian(x, theta)[:, j], diff, atol=1e-8)
    result = model.fit(x, y, p0=[2, 0, 0.6, 0.6, 2], budget_ms=200)
    np.testing.assert_allclose(result.params, theta, rtol=1e-5)
