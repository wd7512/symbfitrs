"""Regression cases for the 0.3.6 release review."""

import numpy as np
import pytest

import symbfitrs as sf


@pytest.mark.parametrize(("start", "target"), [(0.01, 0.8), (0.99, 0.2)])
def test_logit_recovers_from_a_step_across_the_interval(start, target):
    result = sf.compile("a*x").fit(
        [1.0],
        [target],
        p0=[start],
        transforms={"a": ("logit", 0, 1)},
        budget_ms=None,
        max_nfev=100,
        trace=True,
    )
    assert result["a"] == pytest.approx(target, abs=1e-9)
    assert np.all((result.trace > 0) & (result.trace < 1))


@pytest.mark.parametrize(
    ("transform", "start", "target"),
    [("log", 1.0, -1000.0), (("logit", 0, 1), 0.5, -1000.0)],
)
def test_transform_underflow_cannot_enter_the_trace(transform, start, target):
    result = sf.compile("a*x").fit(
        [1.0],
        [target],
        p0=[start],
        transforms={"a": transform},
        budget_ms=None,
        max_nfev=10,
        trace=True,
    )
    assert np.all(result.trace > 0)


@pytest.mark.parametrize("transform", ["log", ("logit", 0, 1)])
def test_bounds_do_not_hide_invalid_transformed_starts(transform):
    with pytest.raises(ValueError, match="outside a transformed"):
        sf.compile("a*x").fit(
            [1.0],
            [0.8],
            p0=[[0.5], [-1.0]],
            transforms={"a": transform},
            bounds={"a": (0.1, 0.9)},
        )


def test_mod_remains_a_parameter_when_used_without_parentheses():
    model = sf.compile("mod*x + mod(x, 3)")
    assert model.params == ["mod"]
    np.testing.assert_array_equal(model.predict([4.0], [2.0]), [9.0])


def test_logit_step_uses_the_projected_column_order():
    result = sf.compile("offset + a**2*x").fit(
        [-1.0, 1.0],
        [-0.04, 0.04],
        p0=[0.0, 0.99],
        transforms={"a": ("logit", 0, 1)},
        budget_ms=None,
        max_nfev=100,
    )
    assert result["a"] == pytest.approx(0.2, abs=1e-9)


@pytest.mark.parametrize("start", [1e-315, np.nextafter(1.0, 0.0)])
def test_logit_preserves_representable_starts_near_the_boundary(start):
    result = sf.compile("a*x").fit(
        [1.0],
        [start],
        p0=[start],
        transforms={"a": ("logit", 0, 1)},
        budget_ms=None,
        max_nfev=1,
    )
    assert result.loss == 0.0
    assert result["a"] == start
