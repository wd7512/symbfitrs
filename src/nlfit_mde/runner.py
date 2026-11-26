"""Run one fit job: fresh evaluator, solver run, and a self-contained record."""

from __future__ import annotations

import numpy as np

from . import config
from .evaluator import DeadlineExceeded, NumericalFailure, TimedEvaluator, clock_ns
from .problem import Problem
from .solvers import SOLVERS

NUMERICAL_ERRORS = (
    NumericalFailure,
    np.linalg.LinAlgError,
    ValueError,
    FloatingPointError,
    OverflowError,
)


def run_job(
    problem: Problem, start: str, solver_name: str, deadline_ms: float = config.RUN_DEADLINE_MS
) -> dict:
    t_job = clock_ns()  # includes per-fit setup, for end-to-end throughput
    solver = SOLVERS[solver_name]
    theta0 = problem.starts[start].copy()
    ev = TimedEvaluator(problem, deadline_ms)
    status, error = "running", None
    try:
        ev.residual(theta0)  # initial loss, tracked at its actual time
        ev.start_iterations()
        status = solver.run(theta0, ev)
    except DeadlineExceeded:
        status = "deadline"
    except NUMERICAL_ERRORS as exc:
        status, error = "failure", f"{type(exc).__name__}: {exc}"[:200]
    elapsed_ns = ev.elapsed_ns()
    c = ev.counters
    return {
        "type": "fit",
        "problem": problem.pid,
        "dataset": problem.dataset,
        "model": problem.model_name,
        "curve": problem.curve,
        "p": problem.p,
        "m": problem.m,
        "n_linear": problem.model.n_linear,
        "ref_loss": problem.ref_loss,
        "ref_mode": problem.ref_mode,
        **{f"tag_{k}": v for k, v in problem.tags.items()},
        "start": start,
        "solver": solver_name,
        "solver_label": solver.label(problem.model),
        "status": status,
        "error": error,
        "elapsed_ms": elapsed_ns / 1e6,
        "job_wall_ms": (clock_ns() - t_job) / 1e6,
        "best_loss": ev.best_loss,
        "best_theta": None if ev.best_theta is None else ev.best_theta.tolist(),
        "nfev": c.nfev,
        "njev": c.njev,
        "fev_ms": c.fev_ns / 1e6,
        "jev_ms": c.jev_ns / 1e6,
        "n_nonfinite": c.n_nonfinite,
        "n_iter": len(c.iter_ns),
        "iter_ms": [t / 1e6 for t in c.iter_ns],
        # every finite trial loss and the time (ms since run start) it became available
        "hist_t_ms": [t / 1e6 for t in ev.hist_t_ns],
        "hist_loss": ev.hist_loss,
    }
