"""Reference kernel tests; synthetic values are not empirical evidence."""

import numpy as np
import pytest

from bench.suites.planetary_rv import design, eccentric_anomaly, jacobian, predict, weighted_residual


def test_kepler_residual():
    m = np.linspace(-np.pi, np.pi, 101, endpoint=False)
    for e in (0.0, 0.5, 0.95, 0.999):
        a = eccentric_anomaly(m, e)
        np.testing.assert_allclose(a - e * np.sin(a), m, atol=2e-14)


def test_orbit_design():
    t = np.arange(20.0)
    ids = np.arange(20) % 7
    for k in (4, 5):
        z = np.tile([np.log(5.0), -1.0, 0.2], k)
        a = design(t, ids, z, 7)
        assert a.shape == (20, 2 * k + 7)
        assert a.shape[1] + z.size == 5 * k + 7
        np.testing.assert_allclose(a[:, -7:].sum(axis=1), 1)
        assert np.isfinite(a).all()


def test_circular_limit():
    t = np.arange(10.0)
    a = design(t, np.zeros(10, dtype=int), [np.log(3.0), -100.0, 0.1], 1)
    np.testing.assert_allclose(a[:, 0], np.cos(2 * np.pi * t / 3 + 0.1))
    np.testing.assert_allclose(a[:, 1], np.sin(2 * np.pi * t / 3 + 0.1))


def test_prediction_jacobian_and_weights():
    rng = np.random.default_rng(42)
    t = np.linspace(-20, 20, 31)
    ids = np.arange(len(t)) % 2
    z = np.array([np.log(5.0), -0.5, 0.2, np.log(17.0), 1.0, -0.6])
    a = rng.normal(size=6)
    theta = np.r_[z, a]
    analytic = jacobian(t, ids, z, a, 2)

    def f(v):
        return predict(t, ids, v[:6], v[6:], 2)

    h = 1e-6
    expected = np.column_stack(
        [
            (f(theta + h * direction) - f(theta - h * direction)) / (2 * h)
            for direction in np.eye(len(theta))
        ]
    )
    np.testing.assert_allclose(analytic, expected, rtol=2e-5, atol=2e-6)
    sigma = np.linspace(1, 3, len(t))
    np.testing.assert_allclose(
        weighted_residual(t, ids, f(theta) + sigma, sigma, z, a, 2), -1
    )
    with pytest.raises(ValueError, match="positive finite"):
        weighted_residual(t, ids, f(theta), np.zeros_like(t), z, a, 2)
