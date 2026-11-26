import numpy as np
import pytest

from nlfit_mde import config
from nlfit_mde.problems import make_benchmark


@pytest.fixture(scope="module")
def problems():
    return make_benchmark(np.random.default_rng(config.SEED))


def test_grid_shape(problems):
    assert len(problems) == 12
    for pb in problems:
        assert pb.model.m == max(64, 4 * pb.p)
        assert set(pb.starts) == {"near", "far"}
        assert np.all(np.isfinite(pb.y))


def test_jacobians_match_finite_differences(problems):
    for pb in problems:
        theta = pb.starts["near"]
        J = pb.model.jacobian(theta)
        h = 1e-6
        Jfd = np.column_stack(
            [
                (pb.model.predict(theta + h * e) - pb.model.predict(theta - h * e)) / (2 * h)
                for e in np.eye(pb.p)
            ]
        )
        np.testing.assert_allclose(J, Jfd, rtol=1e-5, atol=1e-6, err_msg=pb.pid)


def test_true_parameters_give_zero_loss(problems):
    for pb in problems:
        assert np.max(np.abs(pb.model.predict(pb.theta_true) - pb.y)) == 0.0
