"""Unit checks for bench/competitive/experiments/r3_large_n.py (no fits are run here)."""

import numpy as np

import symbfitrs as sf
from bench.competitive.experiments.r3_large_n import (
    CAP_FULL_MS,
    DENSE,
    JAC_SKIP_BYTES,
    SOLVERS,
    expr_and_params,
    first_hit,
    make_problem,
)


def test_problem_truth_start_independent_of_n_and_consistent_with_expression():
    for family in ("exp_mixture", "coupled_tanh"):
        for p in (4, 32):
            x, y, truth, start = make_problem(family, p, 1000, 0)
            _, _, truth2, start2 = make_problem(family, p, 100, 0)
            assert np.array_equal(truth, truth2) and np.array_equal(start, start2)
            expr, params = expr_and_params(family, p)
            model = sf.compile(expr, variables=["x"], params=params)
            assert float(np.mean((model.predict(x, truth) - y) ** 2)) < 1e-24


def test_first_hit_uses_best_so_far_and_cap_window():
    hist = [(0.0, 1.0), (10.0, 1e-9), (20.0, 1e-13)]
    assert first_hit(hist, 1e-8, CAP_FULL_MS) == 10.0
    assert first_hit(hist, 1e-12, CAP_FULL_MS) == 20.0
    assert first_hit([(CAP_FULL_MS + 10_000.0, 0.0)], 1e-12, CAP_FULL_MS) is None


def test_dense_jacobian_skip_rule_matches_grid():
    assert set(SOLVERS) == {
        "symbfitrs",
        "scipy_lm",
        "scipy_trf",
        "scipy_l_bfgs",
        "ceres_lm",
        "torch_adam",
        "sarah",
    }
    # Largest full-grid Jacobian (32 x 1e7) is below the 4 GiB skip threshold, so nothing is skipped.
    assert JAC_SKIP_BYTES >= 32 * 10**7 * 8
    smaller = [s for s in SOLVERS if s in DENSE]
    assert smaller == ["scipy_lm", "scipy_trf", "scipy_l_bfgs", "ceres_lm"]
