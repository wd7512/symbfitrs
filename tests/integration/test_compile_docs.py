"""The piecewise and circular primitives named in the `compile` docstring."""

import numpy as np

import symbfitrs as sf


def test_compile_docstring_names_the_new_primitives():
    doc = sf.compile.__doc__
    for token in ("atan2(y, x)", "wrap(z)", "< <= > >=", "where(c, a, b)", "clip(x, lo, hi)"):
        assert token in doc


def test_asymmetric_peak_tracks_the_selected_width_on_each_flank():
    model = sf.compile(
        "a*exp(-0.5*(wrap(x-c)/where(wrap(x-c) >= 0, right, left))**2)",
        params=["a", "c", "right", "left"],
    )
    theta = [2.0, 0.3, 0.8, 0.4]  # a, c, right, left
    assert model.params == ["a", "c", "right", "left"]
    x = np.array([-1.0, 0.0, 0.3, 1.0])
    d = np.angle(np.exp(1j * (x - 0.3)))  # wrap(x - c), away from the seam at |d| = pi
    width = np.where(d >= 0, 0.8, 0.4)
    np.testing.assert_allclose(model.predict(x, theta), 2.0 * np.exp(-0.5 * (d / width) ** 2))
    jac = model.jacobian(x, theta)
    # Only the selected width contributes: `right` on the left flank and `left` on the right
    # flank have an exactly zero derivative.
    np.testing.assert_array_equal(jac[:2, 2], 0.0)
    assert jac[3, 3] == 0.0
    # The Jacobian matches central differences on both flanks (not at the kink, x == c).
    flank = np.array([True, True, False, True])
    h = 1e-6
    fd = np.column_stack(
        [
            (model.predict(x, np.array(theta) + h * e) - model.predict(x, np.array(theta) - h * e))
            / (2 * h)
            for e in np.eye(4)
        ]
    )
    np.testing.assert_allclose(jac[flank], fd[flank], atol=1e-7)
    # At the centre the peak is `a` and neither width matters (wrap(x - c) is 0 there).
    np.testing.assert_array_equal(model.predict([0.3], theta), [2.0])
    np.testing.assert_array_equal(model.jacobian([0.3], theta), [[1.0, 0.0, 0.0, 0.0]])


def test_where_boundary_includes_equality_and_the_switch_has_no_gradient():
    switch = sf.compile("where(wrap(x-c) >= 0, right, left)")
    assert switch.params == ["c", "right", "left"]
    theta = [0.3, 0.8, 0.4]
    # x == c gives wrap(x - c) == 0, and >= includes equality, so the `right` branch wins.
    np.testing.assert_array_equal(switch.predict([-1.0, 0.3, 1.0], theta), [0.4, 0.8, 0.8])
    # `c` appears only in the comparison, whose derivative is zero.
    np.testing.assert_array_equal(
        switch.jacobian([-1.0, 0.3, 1.0], theta),
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
    )
