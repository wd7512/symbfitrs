"""Reference kernel tests using synthetic arrays, not empirical evidence."""

import numpy as np

from bench.suites.pstr_investment import design, within


def test_within_transform():
    groups = np.array([0, 1, 0, 1])
    values = np.array([[1.0, 2.0], [8.0, 1.0], [3.0, 4.0], [4.0, 5.0]])
    out = within(values, groups)
    np.testing.assert_allclose(out, [[-1, -1], [2, -2], [1, 1], [-2, 2]])
    np.testing.assert_allclose(within(out, groups), out)


def test_pstr_design():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(42, 17))
    groups = np.repeat(np.arange(3), 14)
    q = x[:, 13]
    cols = [13, 14, 15, 16]
    a = design(x, groups, q, cols, [])
    b = design(x, groups, q, cols, [np.log(2), 0.5])
    g = 1 / (1 + np.exp(-2 * (q - 0.5)))
    expected = within(x[:, cols] * g[:, None], groups)
    assert a.shape == (42, 17)
    assert b.shape == (42, 21)
    np.testing.assert_allclose(b[:, :17], a)
    np.testing.assert_allclose(b[:, 17:], expected)
    assert b.shape[1] + 2 == 23
    for group in range(3):
        np.testing.assert_allclose(b[groups == group].mean(axis=0), 0, atol=1e-14)
