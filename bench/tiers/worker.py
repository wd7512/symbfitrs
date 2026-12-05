"""Measure a block in a venv containing one installed symbfitrs build."""

import hashlib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import symbfitrs


def finite(value):
    return value if math.isfinite(value) else None


def pack(case, result, elapsed):
    params = np.asarray(result.params)
    param_error = None
    if case["truth"] is not None:
        targets = np.array([case["truth"], *case.get("equivalent_truth", [])])
        relative = np.abs(params - targets) / np.maximum(np.abs(targets), 1)
        param_error = finite(float(np.min(np.max(relative, axis=1))))
    loss = float(result.loss)
    history = zip(
        getattr(result, "history_ms", [result.time_ms]),
        getattr(result, "history_loss", [loss]),
        strict=True,
    )
    target_ms = next(
        (finite(float(t)) for t, value in history if value <= case["target_loss"]), None
    )
    minimum_norm = case.get("minimum_norm")
    return {
        "target_ms": target_ms,
        "rank_error": finite(abs(float(np.linalg.norm(params)) - minimum_norm))
        if minimum_norm is not None
        else None,
        "id": case["id"],
        "status": result.status,
        "loss": finite(float(result.loss)),
        "parameter_error": param_error,
        "finite_params": bool(len(params) == len(case["p0"]) and np.all(np.isfinite(params))),
        "nonfinite": getattr(result, "n_nonfinite", None),
        "rust_ms": finite(float(result.time_ms)),
        "wall_ms": elapsed,
    }


def history_options(fit, record_history):
    # Published v0.1.3 always records history. Newer builds can opt in.
    if record_history and "record_history" in inspect.signature(fit).parameters:
        return {"record_history": True}
    return {}


def measure(cases, use_batch, record_history=False):
    single_options = history_options(symbfitrs.Model.fit, record_history)
    prepared = [(case, np.array(case["x"]), np.array(case["y"])) for case in cases]
    records = []
    wall_ns = 0
    for case, x, y in prepared:
        start = time.perf_counter_ns()
        try:
            model = symbfitrs.compile(case["expr"], case["variables"], case["names"])
        except ValueError as exc:
            raise ValueError(f"{case['id']}: {exc}") from exc
        result = model.fit(
            x,
            y,
            p0=case["p0"],
            weights=case["weights"],
            budget_ms=case["budget_ms"],
            **single_options,
        )
        elapsed = time.perf_counter_ns() - start
        wall_ns += elapsed
        records.append(pack(case, result, elapsed / 1e6))
    batch = [(case, x, y) for case, x, y in prepared if case["batch"]] if use_batch else []
    batch_ms = None
    if batch:
        affinity(CPUS)
        jobs = [(case["expr"], x, y, case["p0"]) for case, x, y in batch]
        pool = symbfitrs.Pool(threads=4)
        batch_options = history_options(pool.fit_many, record_history)
        start = time.perf_counter_ns()
        results = pool.fit_many(jobs, budget_ms=10.0, progress=False, **batch_options)
        batch_ms = (time.perf_counter_ns() - start) / 1e6
        affinity(CPUS[:1])
        records.extend(
            pack({**case, "id": "batch/" + case["id"]}, result, 0.0)
            for (case, _, _), result in zip(batch, results, strict=True)
        )
    return {"wall_ms": wall_ns / 1e6, "batch_ms": batch_ms, "cases": records}


CPUS = sorted(os.sched_getaffinity(0))[:4] if hasattr(os, "sched_getaffinity") else []


def affinity(cpus):
    if cpus:
        os.sched_setaffinity(0, cpus)


def respond(cases, command):
    workload, _, history = command.partition(" ")
    if workload == "warm":
        measure(cases[:32], False, bool(history))
        package = Path(symbfitrs.__file__).parent
        digest = hashlib.sha256()
        for path in sorted(package.iterdir()):
            if path.suffix in (".py", ".so", ".pyd"):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
        return {"runtime_sha256": digest.hexdigest()}
    return measure(cases, workload == "batch", bool(history))


if __name__ == "__main__":
    affinity(CPUS[:1])
    cases = json.loads(Path(sys.argv[1]).read_text())
    for command in sys.stdin:
        try:
            result = respond(cases, command.strip())
        except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
            break
        print(json.dumps(result, allow_nan=False), flush=True)
