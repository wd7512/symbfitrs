"""Measure a block in a venv containing one installed symbfitrs build."""

import hashlib
import inspect
import json
import math
import os
import statistics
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
    times = getattr(result, "history_ms", None)
    losses = getattr(result, "history_loss", None)
    times = () if times is None else times
    losses = () if losses is None else losses
    if len(times) != len(losses):
        raise ValueError(f"{case['id']}: fit history times and losses have different lengths")
    target_ms = next(
        (
            finite(float(t))
            for t, value in zip(times, losses, strict=True)
            if value <= case["target_loss"]
        ),
        None,
    )
    # Older installs may expose only the terminal result or an empty optional history.
    if target_ms is None and loss <= case["target_loss"]:
        target_ms = finite(float(result.time_ms))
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


def measure(cases, use_batch, repeats=1, record_history=False):
    prepared = [(case, np.array(case["x"]), np.array(case["y"])) for case in cases]
    # Resolve the fit method once: signature inspection inside the timer costs a few
    # microseconds per fit and differs between builds.
    method = "fit"
    if record_history and hasattr(symbfitrs.Model, "fit_with_history"):
        method = "fit_with_history"
    fit_options = history_options(getattr(symbfitrs.Model, method), record_history)
    records = []
    wall_ns = 0
    for case, x, y in prepared:
        elapsed_runs, rust_runs, compile_runs, result = [], [], [], None
        for _ in range(repeats):
            start = time.perf_counter_ns()
            try:
                model = symbfitrs.compile(case["expr"], case["variables"], case["names"])
            except ValueError as exc:
                raise ValueError(f"{case['id']}: {exc}") from exc
            compile_runs.append(time.perf_counter_ns() - start)
            result = getattr(model, method)(
                x,
                y,
                p0=case["p0"],
                weights=case["weights"],
                budget_ms=case["budget_ms"],
                **fit_options,
            )
            elapsed_runs.append(time.perf_counter_ns() - start)
            rust_runs.append(float(result.time_ms))
        elapsed = statistics.median(elapsed_runs)
        wall_ns += elapsed
        record = pack(case, result, elapsed / 1e6)
        record["rust_ms"] = statistics.median(rust_runs)
        # Report-only: wall_ms still includes the compile, so the gated metric is unchanged.
        record["compile_ms"] = statistics.median(compile_runs) / 1e6
        records.append(record)
    batch = [(case, x, y) for case, x, y in prepared if case["batch"]] if use_batch else []
    batch_ms = None
    if batch:
        affinity(CPUS)
        jobs = [(case["expr"], x, y, case["p0"]) for case, x, y in batch]
        pool = symbfitrs.Pool(threads=4)
        batch_options = history_options(pool.fit_many, record_history)
        times = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            results = pool.fit_many(jobs, budget_ms=10.0, progress=False, **batch_options)
            times.append((time.perf_counter_ns() - start) / 1e6)
        batch_ms = statistics.median(times)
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


def parse_command(command):
    workload, *rest = command.split()
    repeats = int(rest[0]) if rest and rest[0].isdigit() else 1
    return workload, repeats, "history" in rest


def respond(cases, command):
    workload, repeats, record_history = parse_command(command)
    if workload == "warm":
        measure(cases[:32], False, record_history=record_history)
        package = Path(symbfitrs.__file__).parent
        digest = hashlib.sha256()
        for path in sorted(package.iterdir()):
            if path.suffix in (".py", ".so", ".pyd"):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
        return {"runtime_sha256": digest.hexdigest()}
    return measure(cases, workload == "batch", repeats, record_history)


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
