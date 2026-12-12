"""Reference kernel tests; synthetic values are not empirical evidence."""

import numpy as np

from bench.suites.planetary_rv import design, eccentric_anomaly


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
