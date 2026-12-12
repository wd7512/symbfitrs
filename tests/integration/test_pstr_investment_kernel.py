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


def test_exact_contrast_export():
    import symbfitrs

    from bench.fitter.export import symbolic_form
    from bench.suites.pstr_investment import contrast_model

    rng = np.random.default_rng(42)
    x = rng.normal(size=(42, 17))
    groups = np.tile(np.arange(3), 14)
    q = x[:, 13]
    y = rng.normal(size=42)
    cols = [13, 14, 15, 16]
    for nonlinear in (False, True):
        model, target = contrast_model(x, y, groups, q, cols, nonlinear)
        assert model.m == 39
        assert model.p == (23 if nonlinear else 17)
        assert model.n_linear == (21 if nonlinear else 17)
        expr, variables, names, data = symbolic_form(model)
        native = symbfitrs.compile(expr, variables, names)
        for _ in range(3):
            theta = rng.normal(size=model.p)
            z = theta[-2:] if nonlinear else []
            beta = theta[:-2] if nonlinear else theta
            ref = design(x, groups, q, cols, z) @ beta - within(y, groups)
            pred = model.predict(theta)
            np.testing.assert_allclose(
                np.mean((pred - target) ** 2), np.mean(ref**2), rtol=2e-13
            )
            np.testing.assert_allclose(native.predict(data, theta), pred, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(
                native.jacobian(data, theta), model.jacobian(theta), rtol=1e-9, atol=1e-10
            )
