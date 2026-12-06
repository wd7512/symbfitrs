"""Run the opt-in real-data suite and emit report-only JSON lines."""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from bench.config import RUN_DEADLINE_MS
from bench.fitter.export import symbolic_form
from bench.real_data.cases import HoldoutCase, build_cases


def metrics(y, prediction):
    with np.errstate(all="ignore"):
        residual = prediction - y
        sse = float(residual @ residual)
        tss = float((y - y.mean()) @ (y - y.mean()))
    if not math.isfinite(sse):
        return None
    return {
        "sse": sse,
        "rmse": math.sqrt(sse / len(y)),
        "r2": 1 - sse / tss if tss else None,
    }


def measure(case: HoldoutCase) -> dict:
    import symbfitrs

    pb = case.problem
    expr, variables, names, cols = symbolic_form(pb.model)
    x = np.stack(cols)
    p0 = pb.starts["default"].tolist()
    # As in bench.tiers.worker, wall time includes compile + fit; data loading,
    # symbolic export, array preparation and holdout prediction are excluded.
    start = time.perf_counter_ns()
    model = symbfitrs.compile(expr, variables, names)
    result = model.fit(x, pb.y, p0=p0, budget_ms=RUN_DEADLINE_MS)
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    params = np.asarray(result.params)
    valid_params = params.shape == (pb.p,) and np.isfinite(params).all()
    with np.errstate(all="ignore"):
        train = pb.model.predict(params) if valid_params else None
        test = case.test_model.predict(params) if valid_params else None
    valid = bool(
        valid_params
        and np.isfinite(result.loss)
        and np.isfinite(train).all()
        and np.isfinite(test).all()
    )
    train_metrics = metrics(pb.y, train) if valid else None
    test_metrics = metrics(case.test_y, test) if valid else None
    valid = valid and train_metrics is not None and test_metrics is not None
    # A constant fitted on training observations is an inexpensive comparator.
    baseline = np.full_like(case.test_y, pb.y.mean())
    return {
        "id": pb.pid,
        "expression": expr,
        "parameters": names,
        "start": p0,
        "params": params.tolist() if valid_params else None,
        "status": result.status,
        "finite": valid,
        "n_train": pb.m,
        "n_test": len(case.test_y),
        "unit": case.unit,
        "train": train_metrics if valid else None,
        "held_out": test_metrics if valid else None,
        "held_out_train_mean": metrics(case.test_y, baseline),
        "loss": float(result.loss) if np.isfinite(result.loss) else None,
        "wall_ms": wall_ms,
        "rust_ms": float(result.time_ms) if np.isfinite(result.time_ms) else None,
        "budget_ms": RUN_DEADLINE_MS,
        "package_version": symbfitrs.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["physics", "chemistry", "biology", "geography"])
    args = parser.parse_args()
    for case in build_cases():
        if args.domain is None or args.domain == case.problem.dataset:
            print(json.dumps(measure(case), allow_nan=False))


if __name__ == "__main__":
    main()
