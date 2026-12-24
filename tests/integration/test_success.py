import numpy as np
import pytest

from symbfitrs import FitResult


@pytest.mark.parametrize(
    "status, loss, success",
    [
        ("converged", 0.5, True),
        ("converged", np.nan, False),
        ("stalled", 0.0, False),
        ("deadline", 0.0, False),
        ("max_iterations", 0.0, False),
        ("max_nfev", 0.0, False),
        ("failure", 0.0, False),
        ("error", np.nan, False),
    ],
)
def test_success_means_a_stopping_test_was_met(status, loss, success):
    assert FitResult(("a",), np.array([1.0]), loss, status).success is success
