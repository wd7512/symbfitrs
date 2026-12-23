"""The structured cells above 32 parameters under the parameter-recovery rule of #236.

R1 ran coupled tanh at p above 32 against loss targets and without the structured row's
native rivals. This reruns those exact problems (same data, truth and start, from
``r1_dense.build_case``) with Ceres, MINPACK and GSL (native, exact derivatives) and SciPy
L-BFGS-B (NumPy gradient), and scores parameter recovery with ``bench.scoring``.

A fit solves a level when its returned parameters are within that level's tolerance of the
truth within 60 s. Two times are recorded, each under one rule for every solver:

- ``ttt_loose`` and ``ttt_strict`` are the whole call, the #236 rule for recovery, as in the
  release sweep. These are what the map reads.
- ``first_loose`` and ``first_strict`` are the time to first reach R1's loss target (1e-8 and
  1e-12), for comparison with the loss-target cells. R1 did not measure this for symbfitrs: it
  added everything outside the fit's history clock to each history time, including the work
  after the last improvement.

A rival's first-hit time comes from its own evaluation history. symbfitrs' history clock
starts after its start estimators, so its first-hit time is instead the duration of the call
with the smallest ``budget_ms`` that still returns a fit at the target, found by bisection.
That call includes data binding and the estimators, which the rivals' clocks leave out. Above
1,000 parameters each bisection step takes too long, so symbfitrs has no first-hit time.

The native solvers come from ``bench/native`` (``--features ceres,gsl``); set
``SYMBFITRS_BENCH_BIN`` to use a prebuilt one. One fit per fresh process, one at a time.
An interrupted run resumes: fits already in ``cases.csv`` are skipped.

    uv run python -m bench.competitive.experiments.structured_recovery --out DIR [--max-p P]
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from bench.competitive.experiments import CASE_COLS  # noqa: E402
from bench.competitive.experiments.r1_dense import LOOSE, STRICT, balanced, build_case  # noqa: E402
from bench.fitter.run import ensure_binary  # noqa: E402
from bench.reference import Policy, Target  # noqa: E402
from bench.scoring import parameter_error  # noqa: E402

FAMILY = "coupled_tanh"
CAP_S = 60.0
KILL_S = CAP_S + 180.0  # setup at p = 5,200 takes a while and is not timed
NATIVE = ["ceres_rs_tight", "minpack_rs", "gslrs_lm"]
SOLVERS = ["symbfitrs", *NATIVE, "scipy_l_bfgs"]
COLS = [*CASE_COLS[:3], "objective", *CASE_COLS[3:], "elapsed_ms", "first_loose", "first_strict",
        "err_loose", "err_strict"]  # fmt: skip


def grid():
    """R1's coupled tanh problems with more than 32 parameters."""
    sizes = [(50, (4, 16, 64), 5), (100, (4, 16, 64), 5), (250, (4, 16, 64), 5), (500, (4, 16, 64), 5), (1000, (4,), 10), (2000, (4,), 10),
             (5200, (4,), 3)]  # fmt: skip
    return [(p, r * p, s) for p, ratios, seeds in sizes for r in ratios for s in range(seeds)]


def target(truth):
    """The synthetic suite's recovery target: coordinate scale 1.5, default tolerances."""
    return Target(objective="recovery", source="Seeded synthetic generator", truth=tuple(truth),
                  scale=(1.5,) * len(truth), policy=Policy())  # fmt: skip


def first_hit(times, losses, goal):
    return next((t for t, v in zip(times, losses, strict=True) if v <= goal), None)


def fit_symbfitrs(case, expr, params, bisect):
    import symbfitrs as sf

    model = sf.compile(expr, variables=["x"], params=params)

    def call(budget_ms):
        t0 = time.perf_counter()
        res = model.fit(case["xarg"], case["y"], p0=case["theta0"], budget_ms=budget_ms)
        return (time.perf_counter() - t0) * 1e3, res

    elapsed, full = call(CAP_S * 1e3)
    ms, loss = [], []
    for goal in (LOOSE, STRICT) if bisect else ():
        if full.loss <= goal:
            ms.append(first_solving_call(call, goal, elapsed))
            loss.append(goal)
    if len(ms) == 2:  # a call that reached the strict target reached the loose one too
        ms[0] = min(ms)
    return dict(theta=full.params, elapsed=elapsed, ms=ms, loss=loss)


def first_solving_call(call, goal, elapsed, within=0.03):
    """Duration of the shortest-budget call that still reaches ``goal``. An evaluation in
    flight at the deadline completes, so this is when the solving evaluation ends."""
    low, high, best = 0.0, elapsed, elapsed
    while high - low > within * high:
        mid = (low + high) / 2
        took, res = call(mid)
        if res.loss <= goal:
            high, best = mid, min(best, took)
        else:
            low = mid
    return best


def fit_l_bfgs(case):
    from scipy.optimize import minimize

    fwd, jac, y, n = case["f"], case["jac"], case["y"], case["n"]
    ms, losses, best = [], [], [np.inf, case["theta0"]]
    t0 = time.perf_counter()

    class Deadline(Exception):
        pass

    def fg(th):
        if time.perf_counter() - t0 > CAP_S:
            raise Deadline
        r = fwd(slice(None), th) - y
        mse = float(np.mean(r * r))
        if mse < best[0]:
            best[:] = mse, th.copy()
            ms.append((time.perf_counter() - t0) * 1e3)
            losses.append(mse)
        return 0.5 * mse, jac(slice(None), th).T @ r / n

    try:
        options = dict(maxiter=10000, maxfun=100000, ftol=0.0, gtol=1e-15)  # as R1
        minimize(fg, case["theta0"], jac=True, method="L-BFGS-B", options=options)
    except Deadline:
        pass
    return dict(theta=best[1], elapsed=(time.perf_counter() - t0) * 1e3, ms=ms, loss=losses)


def fit_native(case, expr, params, solver):
    """One problem through ``symbfitrs-bench``, with the plain mean squared error as the loss."""
    record = dict(problem="case", curve="case", model=FAMILY)
    pb = dict(pid="case", expr=expr, variables=["x"], params=params, x=[case["xarg"].tolist()],
              y=case["y"].tolist(), w=None, denom=1.0, record=record,
              starts=[["near", case["theta0"].tolist()]])  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "problems.json", Path(tmp) / "records.jsonl"
        src.write_text(json.dumps(dict(meta={}, problems=[pb])))
        cmd = [str(ensure_binary()), "bench", "--problems", str(src), "--out", str(out),
               "--solver", solver, "--budgets", str(int(CAP_S * 1e3))]  # fmt: skip
        subprocess.run(cmd, check=True, capture_output=True)
        (rec,) = [r for r in map(json.loads, out.read_text().splitlines()) if r["type"] == "fit"]
    if rec["best_theta"] is None:
        raise RuntimeError(rec.get("error") or "no finite evaluation")
    return dict(theta=rec["best_theta"], elapsed=rec["elapsed_ms"], ms=rec["hist_t_ms"],
                loss=rec["hist_loss"])  # fmt: skip


def child(p, n, seed, solver):
    case = build_case(FAMILY, p, n, seed, "numpy")
    params = [f"t{i}" for i in range(p)]
    total = balanced([f"t{i}*cos({i}*pi*x)" for i in range(p)])
    expr = f"tanh(({total})/{np.sqrt(p):.17g})"
    if solver == "symbfitrs":
        fit = fit_symbfitrs(case, expr, params, bisect=p <= 1000)
    elif solver in NATIVE:
        fit = fit_native(case, expr, params, solver)
    else:
        fit = fit_l_bfgs(case)
    tol = target(case["truth"])
    out = dict(elapsed_ms=fit["elapsed"])
    for (level, t), goal in zip(tol.effective().items(), (LOOSE, STRICT), strict=True):
        err = parameter_error(fit["theta"], tol, **t)
        hit = first_hit(fit["ms"], fit["loss"], goal)
        solved = err <= 1
        out[f"err_{level}"] = float(err)
        out[f"ttt_{level}"] = fit["elapsed"] if solved and fit["elapsed"] <= CAP_S * 1e3 else None
        out[f"first_{level}"] = hit if solved and hit is not None and hit <= CAP_S * 1e3 else None
    print("RESULT_JSON=" + json.dumps(out), flush=True)


def run_one(p, n, seed, solver):
    row = dict(suite="r1_dense", dataset="r1_dense", model=FAMILY, objective="recovery",
               problem=f"{FAMILY}/p{p}/m{n}/s{seed}", start="near", p=p, m=n, solver=solver,
               outcome="ran")  # fmt: skip
    cmd = [sys.executable, "-m", __spec__.name, "--child", str(p), str(n), str(seed), solver]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=KILL_S)
    except subprocess.TimeoutExpired:  # no answer in time: not solved
        return row, "timeout"
    line = next((x for x in proc.stdout.splitlines() if x.startswith("RESULT_JSON=")), None)
    if line is None:
        row["outcome"] = "error"
        return row, proc.stderr[-800:]
    res = json.loads(line.partition("=")[2])
    row |= {k: "" if v is None else f"{v:.4g}" for k, v in res.items()}
    return row, f"first={row['first_strict'] or '-'} call={row['ttt_strict'] or '-'}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-p", type=int, default=5200)
    ap.add_argument("--child", nargs=4, metavar=("P", "N", "SEED", "SOLVER"))
    a = ap.parse_args(argv)
    if a.child:
        child(*map(int, a.child[:3]), a.child[3])
        return 0
    if not a.out:
        ap.error("--out is required")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "cases.csv"
    done = set()
    if path.exists():
        with path.open() as fh:
            done = {(r["problem"], r["solver"]) for r in csv.DictReader(fh)}
    ensure_binary()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, COLS, restval="", lineterminator="\n")
        if not done:
            writer.writeheader()
        for p, n, seed in grid():
            if p > a.max_p:
                continue
            # Rotate the order so no solver always runs first on a problem.
            for solver in SOLVERS[seed % len(SOLVERS) :] + SOLVERS[: seed % len(SOLVERS)]:
                if (f"{FAMILY}/p{p}/m{n}/s{seed}", solver) in done:
                    continue
                row, note = run_one(p, n, seed, solver)
                writer.writerow(row)
                fh.flush()
                print(f"{row['problem']} {solver} {row['outcome']} {note}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
