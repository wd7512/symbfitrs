import numpy as np
import pytest

from nlfit_mde import config
from nlfit_mde.problems import make_problem
from nlfit_mde.runner import run_job


@pytest.mark.parametrize("solver", config.SOLVER_NAMES)
def test_solvers_fit_easy_problem_from_near_start(solver):
    pb = make_problem("exp_mixture", 2, np.random.default_rng(0))
    rec = run_job(pb, "near", solver, deadline_ms=200)
    assert rec["status"] != "failure", rec["error"]
    assert rec["best_loss"] < 1e-6
    assert rec["hist_t_ms"] == sorted(rec["hist_t_ms"])


def test_varpro_labels_fallback():
    pb = make_problem("coupled_tanh", 2, np.random.default_rng(0))
    rec = run_job(pb, "near", "varpro_lm")
    assert rec["solver_label"] == "varpro_lm (LM fallback)"
