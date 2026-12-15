"""Output bounds are validated on a caller-supplied grid, after the fit."""

import numpy as np
import pytest

import symbfitrs as sf


def _peak_fit():
    x = np.array([0.0, 0.25, 0.75, 1.0])
    y = 2.0 * np.exp(-20.0 * (x - 0.5) ** 2)
    model = sf.compile("a*exp(-b*(x-c)^2)")
    return model, model.fit(x, y, p0=[1.0, 5.0, 0.4], budget_ms=200), y


def _exp_fit():
    model = sf.compile("a*exp(b*x)")
    grid = np.linspace(0.0, 1.0, 21)
    return model, model.fit(grid, np.exp(grid), p0=[1.0, 1.0], budget_ms=200), grid


def test_report_finds_an_off_sample_peak_without_touching_the_fit():
    model, result, y = _peak_fit()
    grid = np.linspace(0.0, 1.0, 21)
    params, loss = result.params.copy(), result.loss
    report = model.validate_output_bounds(grid, result, lower=0.0, upper=1.0)
    assert y.max() < 1.0  # every sampled point is inside the limits
    assert not report.feasible and report.n_nonfinite == 0
    assert grid[report.worst_index] == 0.5  # the peak sits between samples
    assert report.worst_value == pytest.approx(2.0)
    assert report.worst_violation == pytest.approx(1.0)
    np.testing.assert_array_equal(result.params, params)  # report mode ran no fit
    assert result.loss == loss


def test_reject_raises_with_the_report_attached():
    model, result, _ = _peak_fit()
    with pytest.raises(ValueError, match="output bounds violated at grid index 10") as caught:
        model.validate_output_bounds(np.linspace(0.0, 1.0, 21), result, upper=1.0, mode="reject")
    assert caught.value.report.worst_index == 10
    assert caught.value.report.worst_violation == pytest.approx(1.0)


def test_valid_curve_and_pointwise_limits():
    model, result, grid = _exp_fit()
    values = model.predict(grid, result.params)
    report = model.validate_output_bounds(grid, result, lower=0.0, upper=3.0, mode="reject")
    assert report.feasible and report.worst_index is None and report.worst_violation == 0.0
    assert report.n_nonfinite == 0
    pointwise = model.validate_output_bounds(grid, result.params, upper=values + 0.1)
    assert pointwise.feasible
    limits = values + 0.1
    limits[7] -= 0.5
    report = model.validate_output_bounds(grid, result, upper=limits)
    assert not report.feasible and report.worst_index == 7
    assert report.worst_value == pytest.approx(values[7])
    assert report.worst_violation == pytest.approx(0.4)


def test_nonfinite_predictions_are_counted():
    model, result, _ = _exp_fit()
    report = model.validate_output_bounds([0.0, 1000.0], result, lower=0.0, upper=10.0)
    assert not report.feasible and report.n_nonfinite == 1
    assert report.worst_index == 1 and report.worst_value == np.inf
    assert report.worst_violation == np.inf


def test_reject_surfaces_infeasibility_when_the_fit_itself_failed():
    model = sf.compile("a*exp(b*x)")
    result = model.fit([0.0, 1.0], [1.0, 2.0], p0=[1.0, 1000.0], budget_ms=50)
    assert result.status == "failure"  # the only start overflows before any progress
    report = model.validate_output_bounds([0.0, 1.0], result, upper=10.0)
    assert not report.feasible and report.n_nonfinite == 1 and report.worst_index == 1
    with pytest.raises(ValueError, match="output bounds violated"):
        model.validate_output_bounds([0.0, 1.0], result, upper=10.0, mode="reject")


def test_malformed_modes_limits_and_grids_raise():
    model, result, grid = _exp_fit()
    with pytest.raises(ValueError, match="mode must be"):
        model.validate_output_bounds(grid, result, mode="bogus")
    with pytest.raises(ValueError, match="exceeds"):
        model.validate_output_bounds(grid, result, lower=2.0, upper=1.0)
    with pytest.raises(ValueError, match="NaN"):
        model.validate_output_bounds(grid, result, lower=float("nan"))
    with pytest.raises(ValueError, match="1 or 21"):
        model.validate_output_bounds(grid, result, upper=[1.0, 2.0])
    with pytest.raises(ValueError, match="at least one point"):
        model.validate_output_bounds([], result, upper=1.0)
