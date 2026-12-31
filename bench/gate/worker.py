"""Gate v2 worker: runs inside one build's venv (``python -I worker.py cases.json``).

It reads one command per line on stdin and answers with one JSON line:

``warm``
    Compile every case and fit it once, untimed. Returns the installed package's
    ``runtime_sha256``.
``fit <deadline_mult>``
    Fit every case once with ``budget_ms * deadline_mult`` and return one record per
    case: status, loss, nfev, steps, parameter error and the fit's own ``time_ms``.
    With a large multiplier a case ends by convergence or stall long before the
    deadline, so the record depends only on the code and the data (the quality run).
``fitone <index> <deadline_mult>``
    The ``fit`` record of one case (lets a caller alternate builds case by case).
``batch <repeats>``
    Median wall time of ``Pool(threads=4).fit_many`` over every case at 10 ms each, on up
    to four cores (report-only throughput, DECISIONS_0_3_0.md §5.2).
``peak <threads> <copies>``
    Fit every case ``copies`` times, then wait, so the caller can read the peak memory.
``time <index> <repeats>``
    Fit case ``index`` ``repeats`` times and return the median wall time of a single
    ``Model.fit`` call in nanoseconds (``perf_counter_ns`` around the call: the cost a
    user sees; the compile is done once at ``warm``).

Self-contained on purpose: ``-I`` keeps the repository off ``sys.path``, so the build
under test is the only ``symbfitrs`` it can import.
"""

import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import symbfitrs


def _finite(value):
    return value if value is not None and math.isfinite(value) else None


# Large single fits for the memory scenarios: the data's x for n points and its clean signal.
# Both are built here with numpy alone: no large file is read into the peak that is measured,
# and the build under test has no hand in its own data.
PEAKS = 400
LARGE = {
    "decay": (
        lambda n: np.linspace(0.0, 5.0, n),
        lambda t: 2.0 * np.exp(-0.9 * t) + 1.0 * np.exp(-4.0 * t) + 0.2,
    ),
    "image": (
        lambda n: _pixels(math.isqrt(n)),
        lambda x: 2.0 * np.exp(-((x[0] - 0.3) ** 2 + (x[1] + 0.4) ** 2) / (2 * 0.8**2)) + 0.1,
    ),
    "sine": (lambda n: np.linspace(0.0, 10.0, n), lambda t: 1.5 * np.sin(6.0 * t + 0.6) + 0.2),
    "dose": (lambda n: np.linspace(-2.0, 6.0, n), lambda x: 1 / (1 + np.exp(-1.7 * (x - 2.0)))),
    "peaks": (lambda n: np.linspace(0.0, PEAKS, n), lambda x: _peaks(x, PEAKS)),
    "few_peaks": (lambda n: np.linspace(0.0, 200.0, n), lambda x: _peaks(x, 200)),
}


def _peaks(x, count):
    """``count`` narrow Gaussians of known centres one apart, each summed only near its own."""
    y = np.zeros_like(x)
    for i in range(count):
        near = slice(*np.searchsorted(x, (i - 1, i + 2)))
        height, width = 0.5 + 1.5 * (i * 0.618 % 1), 0.04 + 0.03 * (i * 0.414 % 1)
        y[near] += height * np.exp(-(((x[near] - i - 0.5) / width) ** 2))
    return y


def _pixels(side):
    axis = np.linspace(-3.0, 3.0, side)
    return np.stack([np.tile(axis, side), np.repeat(axis, side)])


def _data(row):
    if "make" not in row:
        return np.array(row["x"]), np.array(row["y"])
    grid, signal = LARGE[row["make"]]
    x = grid(row["n"])
    clean = signal(x)
    return x, clean + 1e-3 * np.random.default_rng(0).standard_normal(clean.shape)


class Cases:
    def __init__(self, rows):
        self.rows = rows
        self.data = [_data(r) for r in rows]
        self.models = [None] * len(rows)

    def model(self, i):
        if self.models[i] is None:
            row = self.rows[i]
            try:
                self.models[i] = symbfitrs.compile(row["expr"], row["variables"], row["names"])
            except ValueError as exc:
                raise ValueError(f"{row['id']}: {exc}") from exc
        return self.models[i]

    def call(self, i, budget_ms):
        """The case's fit, ready to run. Area cases add ``bounds``, ``default_start`` (no p0),
        ``compile`` (the formula is compiled inside the call) and ``queue`` (that many fits of
        the model through ``fit_many`` on ``threads``)."""
        row, (x, y) = self.rows[i], self.data[i]
        model = self.model(i)
        start = None if row.get("default_start") else row["p0"]
        options = {"weights": row["weights"], "budget_ms": budget_ms}
        if row.get("bounds"):
            options["bounds"] = row["bounds"]
        if row.get("compile"):
            return lambda: symbfitrs.compile(row["expr"], row["variables"], row["names"]).fit(
                x, y, p0=start, **options
            )
        if not row.get("queue"):
            return lambda: model.fit(x, y, p0=start, **options)
        pool = symbfitrs.Pool(threads=row.get("threads", 1))
        jobs = [
            (model, x, y, [v * (1 + 0.05 * math.sin(k + j)) for j, v in enumerate(start)])
            for k in range(row["queue"])
        ]

        def run():
            fits = pool.fit_many(jobs, budget_ms=budget_ms, progress=False)
            # The queue is as good as its worst fit.
            return max(fits, key=lambda fit: fit.loss if math.isfinite(fit.loss) else math.inf)

        return run

    def fit(self, i, budget_ms):
        started = time.perf_counter()
        try:
            run = self.call(i, budget_ms)
        except ValueError:
            # A build that cannot compile the expression cannot solve the case:
            # record it unsolved instead of aborting the whole run (panel v5, #264).
            return _CompileFailure((time.perf_counter() - started) * 1e3)
        return run()


class _CompileFailure:
    """The recordable shape of a fit that never started (expression did not compile)."""

    def __init__(self, time_ms):
        self.params = []
        self.status = "failure"
        self.loss = math.inf
        self.nfev = 0
        self.steps = 0
        self.n_nonfinite = 0
        self.time_ms = time_ms


def record(row, result):
    params = np.asarray(result.params, dtype=float)
    finite_params = bool(len(params) == len(row["p0"]) and np.all(np.isfinite(params)))
    parameter_error = None
    if row["truth"] is not None and finite_params:
        targets = np.array([row["truth"], *row.get("equivalent_truth", [])])
        relative = np.abs(params - targets) / np.maximum(np.abs(targets), 1)
        parameter_error = _finite(float(np.min(np.max(relative, axis=1))))
    minimum_norm = row.get("minimum_norm")
    rank_error = None
    if minimum_norm is not None and finite_params:
        rank_error = _finite(abs(float(np.linalg.norm(params)) - minimum_norm))
    return {
        "id": row["id"],
        "status": result.status,
        "loss": _finite(float(result.loss)),
        "nfev": int(result.nfev),
        "steps": int(result.steps),
        "nonfinite": getattr(result, "n_nonfinite", None),
        "finite_params": finite_params,
        "parameter_error": parameter_error,
        "rank_error": rank_error,
        "time_ms": _finite(float(result.time_ms)),
    }


def runtime_sha256():
    package = Path(symbfitrs.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.iterdir()):
        if path.suffix in (".py", ".so", ".pyd"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def batch_ms(cases, repeats):
    """Median wall time of one ``Pool(4).fit_many`` over every case (10 ms budget each)."""
    jobs = [
        (row["expr"], x, y, row["p0"]) for row, (x, y) in zip(cases.rows, cases.data, strict=True)
    ]
    pinned = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if pinned is not None:
        os.sched_setaffinity(0, ALL_CPUS[:4])
    try:
        pool = symbfitrs.Pool(threads=4)
        times = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            pool.fit_many(jobs, budget_ms=10.0, progress=False)
            times.append((time.perf_counter_ns() - start) / 1e6)
    finally:
        if pinned is not None:
            os.sched_setaffinity(0, pinned)
    return statistics.median(times)


def peak(cases, threads, copies):
    """Every case ``copies`` times, through ``fit_many`` when ``threads`` > 1 (memory.py).
    Returns each fit's status and loss."""
    if threads > 1 and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, ALL_CPUS[:4])
    jobs = [
        (cases.model(i), *cases.data[i], None if row.get("default_start") else row["p0"])
        for i, row in enumerate(cases.rows)
    ] * copies
    # Single fits that name ``options`` (issue 427's bounds) are fitted with them.
    options = [row.get("options", {}) for row in cases.rows] * copies
    if threads > 1:
        pool = symbfitrs.Pool(threads=threads)
        return [_end(f) for f in pool.fit_many(jobs, budget_ms=60_000, progress=False)]
    # One result at a time: holding them all would add to the peak.
    return [
        _end(model.fit(x, y, p0=p0, budget_ms=60_000, **more))
        for (model, x, y, p0), more in zip(jobs, options, strict=True)
    ]


def _end(fit):
    return [fit.status, _finite(float(fit.loss))]


def respond(cases, command):
    name, *args = command.split()
    if name == "warm":
        for i, row in enumerate(cases.rows):
            cases.fit(i, row["budget_ms"])
        return {"runtime_sha256": runtime_sha256()}
    if name == "fit":
        mult = float(args[0])
        return {
            "records": [
                record(row, cases.fit(i, row["budget_ms"] * mult))
                for i, row in enumerate(cases.rows)
            ]
        }
    if name == "fitone":
        i, mult = int(args[0]), float(args[1])
        row = cases.rows[i]
        return record(row, cases.fit(i, row["budget_ms"] * mult))
    if name == "ready":
        return {}
    if name == "peak":
        return {"fits": peak(cases, int(args[0]), int(args[1]))}
    if name == "batch":
        return {"ms": batch_ms(cases, int(args[0]))}
    if name == "time":
        i, repeats = int(args[0]), int(args[1])
        row = cases.rows[i]
        run = cases.call(i, row["budget_ms"])
        # A queue on several threads needs them; the worker is otherwise pinned to one core.
        wide = row.get("threads", 1) > 1 and hasattr(os, "sched_setaffinity")
        if wide:
            pinned = os.sched_getaffinity(0)
            os.sched_setaffinity(0, ALL_CPUS[:4])
        runs = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            run()
            runs.append(time.perf_counter_ns() - start)
        if wide:
            os.sched_setaffinity(0, pinned)
        return {"ns": statistics.median(runs)}
    raise ValueError(f"unknown command {command!r}")


ALL_CPUS = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


def main():
    # One core, the same one for both builds: they never run at the same time.
    if ALL_CPUS:
        os.sched_setaffinity(0, ALL_CPUS[:1])
    cases = Cases(json.loads(Path(sys.argv[1]).read_text()))
    for line in sys.stdin:
        try:
            answer = respond(cases, line.strip())
        except (RuntimeError, TypeError, ValueError, OverflowError, IndexError) as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
            break
        print(json.dumps(answer, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
