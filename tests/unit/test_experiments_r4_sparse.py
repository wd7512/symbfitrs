import numpy as np

from bench.competitive.experiments.r4_sparse import (
    _local_one,
    jac,
    jac_local,
    make_problem,
    predict,
    shape,
)


def test_shapes_and_exact_truth():
    for fam, pt in [("local_peaks", 50), ("spline", 50)]:
        p, m, _ = shape(fam, pt, 4)
        pr = make_problem(fam, pt, 4, seed=1)
        assert (pr["p"], pr["m"]) == (p, m) and pr["cols"].shape[0] == m
        assert np.max(np.abs(predict(pr, pr["truth"]) - pr["y"])) == 0.0
        assert np.mean((predict(pr, pr["theta0"]) - pr["y"]) ** 2) > 1e-8  # near, not solved


def test_jacobians_match_finite_differences_and_each_other():
    for fam, pt in [("local_peaks", 9), ("spline", 11)]:
        pr = make_problem(fam, pt, 2, seed=2)
        th = pr["theta0"]
        dense = jac(pr, th)
        sparse = jac(pr, th, sparse=True).toarray()
        assert np.allclose(dense, sparse)
        fd = np.empty_like(dense)
        for j in range(pr["p"]):
            h = 1e-6 * max(1.0, abs(th[j]))
            tp = th.copy()
            tp[j] += h
            fd[:, j] = (predict(pr, tp) - predict(pr, th)) / h
        assert np.allclose(dense, fd, rtol=1e-4, atol=1e-5)


def test_local_one_matches_vectorised_rows():
    for fam, pt in [("local_peaks", 9), ("spline", 11)]:
        pr = make_problem(fam, pt, 2, seed=3)
        th = pr["theta0"]
        vals = th[pr["cols"][0]]
        pred, derivs = _local_one(pr, 0, vals)
        assert abs(pred - predict(pr, th)[0]) < 1e-12
        flat = np.concatenate(derivs)
        assert np.allclose(flat, jac_local(pr, th)[0])
