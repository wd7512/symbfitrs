"""Measure public Pool.fit_many latency on a short fit and an exported MGH suite.

Run this script with the Python environment of the build being measured. Pass the
same exported problems file to both builds. Each invocation warms both workloads
once and prints one JSON sample. Compilation and warm-up are outside the timer.
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np

import symbfitrs as sf
from bench.metrics import reaches


def measure(pool, jobs):
    history = (
        {"record_history": True}
        if "record_history" in inspect.signature(pool.fit_many).parameters
        else {}
    )
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    results = pool.fit_many(jobs, budget_ms=25, progress=False, **history)
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    if len(results) != len(jobs) or any(r.status in {"failure", "error"} for r in results):
        raise RuntimeError("batch returned missing or failed fits")
    return results, {"wall_ms": wall_ms, "cpu_ms": cpu_ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problems", type=Path)
    args = parser.parse_args()
    jobs, thresholds = [], []
    for pb in json.loads(args.problems.read_text())["problems"]:
        model = sf.compile(pb["expr"], pb["variables"], pb["params"])
        x, y = np.asarray(pb["x"]), np.asarray(pb["y"])
        for _, p0 in pb["starts"]:
            jobs.append((model, x, y, p0, pb["w"]))
            # MGH has unweighted residuals. Express its published reference in mean-square units.
            target = pb["record"]["target"]
            tol = pb["record"]["tolerances"]["strict"]
            thresholds.append((pb["denom"], target["fixed_loss"], tol["atol"][0], tol["rtol"]))
    order = np.random.default_rng(42).permutation(len(jobs))
    jobs = [jobs[i] for i in order]
    thresholds = np.asarray(thresholds)[order]
    x = np.arange(16.0)
    short = [(sf.compile("a*x+b"), x, 2 * x + 1, [0, 0])]
    pool = sf.Pool(threads=1)
    for batch in (short, jobs):
        measure(pool, batch)
    fits, short_sample = measure(pool, short)
    np.testing.assert_allclose(fits[0].params, [2, 1], rtol=1e-10)
    fits, suite_sample = measure(pool, jobs)
    suite_sample["jobs"] = len(fits)
    suite_sample["strict_hits"] = sum(
        int(
            r.status in ("converged", "stalled")
            and np.isfinite(r.params).all()
            and any(reaches(loss / denom, ref, a, t) for loss in r.history_loss[r.history_ms <= 25])
        )
        for r, (denom, ref, a, t) in zip(fits, thresholds, strict=True)
    )
    print(json.dumps({"short": short_sample, "mgh": suite_sample}))


if __name__ == "__main__":
    main()
