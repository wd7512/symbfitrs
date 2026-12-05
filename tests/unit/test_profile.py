"""Profiles fit a grid of fixed parameters on request."""

import numpy as np
import pytest

import symbfitrs as sf


def test_profile_exposes_the_grid_and_best_point():
    x = np.linspace(0, 4, 40)
    y = 2.0 * np.exp(-0.7 * x)
    m = sf.compile("a*exp(-b*x)")
    p = m.profile(x, y, fix={"b": [0.5, 0.7]}, p0=[1.0, 1.0], budget_ms=50)
    assert p.fixed == ("b",) and p.loss.shape == (2,) and p.params.shape == (2, 2)
    assert p.best()["b"] == 0.7


def test_profile_without_a_finite_point_raises():
    m = sf.compile("a*x + b")
    with pytest.raises(ValueError, match="finite"):
        m.profile([0.0, 1.0], [0.0, 1.0], fix={"a": []}).best()
