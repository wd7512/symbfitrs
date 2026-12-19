"""R1 experiment contract: grid shape, case fixture, and target-time helper."""

import numpy as np
import pytest

from bench.competitive.experiments import r1_dense as r1


def test_output_columns_are_the_contract():
    assert r1.COLS == [
        "suite",
        "dataset",
        "model",
        "problem",
        "start",
        "p",
        "m",
        "solver",
        "outcome",
        "ttt_loose",
        "ttt_strict",
        "rss_mib",
        "setup_ms",
        "param_err",
    ]
    assert r1.SUITE == "r1_dense"
    assert r1.LOOSE == 1e-8 and r1.STRICT == 1e-12 and r1.CAP_S == 60.0


def test_grid_shapes():
    quick = r1.grid_cases(True)
    assert quick == [
        dict(family="tanh_sin", p=50, n=200, seed=0),
        dict(family="exp_mixture", p=50, n=200, seed=0),
    ]
    full = r1.grid_cases(False)
    assert len(full) == 280  # 4 families x (4 p-values x 3 ratios + 2 x 1) x 5 seeds
    keys = {(c["family"], c["p"], c["n"], c["seed"]) for c in full}
    assert len(keys) == len(full)
    for c in full:
        assert c["n"] == 4 * c["p"] or (c["p"] <= 500 and c["n"] in (16 * c["p"], 64 * c["p"]))


@pytest.mark.parametrize("family", r1.FAMILIES)
def test_build_case_fixture(family):
    case = r1.build_case(family, p=10, n=40, seed=1)
    model, y = case["model"], case["y"]
    assert case["start"] == ("zero" if family == "tanh_sin" else "near")
    assert len(model.params) == 10 and y.shape == (40,)
    assert np.mean((model.predict(case["xarg"], case["truth"]) - y) ** 2) == 0.0
    assert np.mean((model.predict(case["xarg"], case["theta0"]) - y) ** 2) > 0.0
    jac = model.jacobian(case["xarg"], case["theta0"])
    assert jac.shape == (40, 10) and np.all(np.isfinite(jac))
    # One finite-difference column agrees with the symbolic Jacobian.
    j, h = 3, 1e-6
    up, down = case["theta0"].copy(), case["theta0"].copy()
    up[j] += h
    down[j] -= h
    fd = (model.predict(case["xarg"], up) - model.predict(case["xarg"], down)) / (2 * h)
    assert np.max(np.abs(fd - jac[:, j])) < 1e-4


def test_rational_needs_even_p():
    with pytest.raises(ValueError, match="even p"):
        r1.build_case("rational", p=9, n=36, seed=0)


def test_ttt_helper():
    hist = [(10.0, 1.0), (20.0, 1e-9), (30.0, 1e-13)]
    assert r1._ttt(hist, 1e-8) == 20.0
    assert r1._ttt(hist, 1e-12) == 30.0
    assert r1._ttt(hist, 1e-14) is None
    assert r1._ttt([], 1e-8) is None


def test_numpy_derivatives_match_the_compiled_model():
    import numpy as np

    from bench.competitive.experiments.r1_dense import FAMILIES, build_case

    for fam in FAMILIES:
        c, n = build_case(fam, 6, 24, 0), build_case(fam, 6, 24, 0, "numpy")
        assert n["model"] is None
        rows, th = np.arange(0, 24, 5), c["theta0"]
        np.testing.assert_allclose(n["f"](rows, th), c["f"](rows, th), atol=1e-13)
        np.testing.assert_allclose(n["jac"](rows, th), c["jac"](rows, th), atol=1e-13)
        np.testing.assert_allclose(n["y"], c["y"], atol=1e-13)


def test_param_error_respects_family_symmetries():
    import numpy as np

    from bench.competitive.experiments.r1_dense import param_error

    truth = np.array([1.0, 2.0, 0.5, 3.0, 0.1])  # exp_mixture k=2: a, b, c
    swapped = np.array([2.0, 1.0, 3.0, 0.5, 0.1])  # terms permuted
    assert param_error("exp_mixture", swapped, truth) == 0.0
    u_v = np.array([1.0, -2.0, 0.5, 4.0])
    assert param_error("rational", np.r_[u_v[:2], -u_v[2:]], u_v) == 0.0
    assert param_error("tanh_sin", -u_v, u_v) == 2.0  # no symmetry: |-v - v| = 2|v|
    assert param_error("coupled_tanh", None, u_v) is None
