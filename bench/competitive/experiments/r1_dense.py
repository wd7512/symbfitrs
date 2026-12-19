"""R1: is the large-dense loss to L-BFGS structural? (docs/competitive/methodology.md, #291)

Four dense families x p in {50,100,250,500,1000,2000} (n=4p, plus 16p/64p for
p<=500) x 5 seeds, six solvers, absolute-MSE targets loose 1e-8 / strict 1e-12,
60 s cap per fit. Every baseline gets residuals and derivatives from the *same*
compiled symbfitrs model (model.predict / model.jacobian), so no baseline gets
a hand-vectorised advantage. With --deriv numpy the baselines instead use closed-form
NumPy residuals and Jacobians (`numpy_fj`) and never load the symbfitrs model, so their
time and RSS are their own (the 0.3.4 pilot's setup). Each fit runs in a fresh subprocess under
/usr/bin/time for peak RSS (child ru_maxrss fallback where that binary absent).

  uv run --no-sync python -m bench.competitive.experiments.r1_dense --out DIR [--quick] [--deriv numpy]
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import symbfitrs as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SUITE = "r1_dense"
CAP_S = 60.0
CHILD_AS_BYTES = 13 * 1024**3  # per-fit address-space cap on the 16 GB hosted runner
PARENT_GRACE_S = 60.0  # parent kill window past the fit cap: setup + flush time
LOOSE, STRICT = 1e-8, 1e-12
FAMILIES = ["tanh_sin", "exp_mixture", "rational", "coupled_tanh"]
SOLVERS = ["symbfitrs", "scipy_l_bfgs", "scipy_lm", "scipy_trf", "ceres_lm", "sarah"]
COLS = [
    "suite",
    "dataset",
    "model",
    "problem",
    "start",
    "p",
    "m",
    "solver",
    "outcome",
    "ttt_loose",
    "ttt_strict",
    "rss_mib",
    "setup_ms",
    "param_err",
]
# Fallback RSS wrapper, used only where /usr/bin/time is missing: run the child
# and report its own peak RSS in the same "peak_rss_kib=N" stderr format.
_WRAP = (
    "import runpy,sys; from bench.competitive.experiments import peak_rss_kib\n"
    "sys.argv=['r1_dense','--child',sys.argv[1]]\n"
    "try:\n"
    "    runpy.run_module('bench.competitive.experiments.r1_dense',run_name='__main__')\n"
    "except SystemExit:\n"
    "    pass\n"
    'print(f"peak_rss_kib={peak_rss_kib()}",'
    "file=sys.stderr)\n"
)


def balanced(terms):
    """Parenthesised sum tree (keeps expression depth logarithmic, as in the pilot)."""
    if len(terms) == 1:
        return terms[0]
    h = len(terms) // 2
    return "(" + balanced(terms[:h]) + "+" + balanced(terms[h:]) + ")"


def _rows(cols, rows):
    sub = [c[rows] for c in cols]
    return sub[0] if len(sub) == 1 else sub


def numpy_fj(family, cols, p):
    """Closed-form NumPy residual model and Jacobian for one family: f(rows, th), J(rows, th).

    Mirrors the expressions built in `build_case` (same parameter order)."""
    if family in ("tanh_sin", "rational"):
        A = np.column_stack(cols)
    if family == "tanh_sin":

        def f(rows, th):
            z = A[rows] @ th
            return np.tanh(z) + 0.1 * np.sin(z)

        def jac(rows, th):
            z = A[rows] @ th
            return (1.0 - np.tanh(z) ** 2 + 0.1 * np.cos(z))[:, None] * A[rows]

    elif family == "rational":
        h = p // 2

        def f(rows, th):
            return (A[rows] @ th[:h]) / (1.0 + (A[rows] @ th[h:]) ** 2)

        def jac(rows, th):
            z1, z2 = A[rows] @ th[:h], A[rows] @ th[h:]
            d = 1.0 + z2 * z2
            return np.hstack([A[rows] / d[:, None], (-2.0 * z1 * z2 / (d * d))[:, None] * A[rows]])

    elif family == "exp_mixture":
        x, k, odd = cols[0], p // 2, p % 2

        def f(rows, th):
            return np.exp(-np.outer(x[rows], th[k : 2 * k])) @ th[:k] + (th[-1] if odd else 0.0)

        def jac(rows, th):
            e = np.exp(-np.outer(x[rows], th[k : 2 * k]))
            parts = [e, -th[:k] * x[rows][:, None] * e]
            return np.hstack(parts + ([np.ones((len(e), 1))] if odd else []))

    elif family == "coupled_tanh":
        C, s = np.cos(np.outer(cols[0], np.arange(p) * np.pi)), float(f"{np.sqrt(p):.17g}")

        def f(rows, th):
            return np.tanh(C[rows] @ th / s)

        def jac(rows, th):
            return ((1.0 - np.tanh(C[rows] @ th / s) ** 2) / s)[:, None] * C[rows]

    else:
        raise ValueError(f"unknown family {family!r}")
    return f, jac


def param_error(family, theta, truth):
    """Relative parameter error ||theta - truth||_inf / ||truth||_inf under the family's
    symmetries: exp-mixture terms are permutable (compared sorted by rate) and the rational
    family is even in v (both signs tried). None when there is no final point."""
    if theta is None or not np.all(np.isfinite(theta)):
        return None
    th, tr = np.asarray(theta, float), np.asarray(truth, float)
    if family == "exp_mixture":
        k = len(tr) // 2

        def order(v):
            ix = np.argsort(v[k : 2 * k])
            return np.r_[v[:k][ix], v[k : 2 * k][ix], v[2 * k :]]

        th, tr = order(th), order(tr)
    cands = [th]
    if family == "rational":
        h = len(tr) // 2
        cands.append(np.r_[th[:h], -th[h:]])
    scale = max(float(np.max(np.abs(tr))), 1e-300)
    return min(float(np.max(np.abs(c - tr))) / scale for c in cands)


def build_case(family, p, n, seed, deriv="compiled"):
    """Deterministic noise-free case: compiled model, data cols, y, truth, start.

    y is model.predict(truth), so the reference MSE is exactly zero for every
    solver. RNG order per family is fixed by the branches below.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, p, n, FAMILIES.index(family)]))
    if family == "tanh_sin":  # pilot family: tanh(A th)+0.1 sin(A th), A~N(0,1)/sqrt(p)
        A = rng.standard_normal((n, p)) / np.sqrt(p)
        truth = rng.standard_normal(p)
        cols, variables = list(A.T), [f"x{i}" for i in range(p)]
        params = [f"a{i}" for i in range(p)]
        z = balanced([f"{x}*{a}" for x, a in zip(variables, params, strict=True)])
        expr, theta0, start = f"tanh({z})+0.1*sin({z})", np.zeros(p), "zero"
    elif family == "exp_mixture":  # sum_k a_k exp(-b_k x) [+c]; synthetic.py near start
        k, odd = p // 2, p % 2
        x = np.linspace(0.0, 1.0, n)
        a = rng.uniform(0.5, 1.5, size=k)
        u = (np.arange(k) + rng.uniform(size=k)) / k  # stratified log-uniform rates in [0.3, 6]
        b = np.exp(np.log(0.3) + u * (np.log(6.0) - np.log(0.3)))
        truth = np.r_[a, b, rng.uniform(-0.5, 0.5, size=odd)]
        lo = np.r_[np.full(k, 0.5), np.full(k, 0.3), np.full(odd, -0.5)]
        hi = np.r_[np.full(k, 1.5), np.full(k, 6.0), np.full(odd, 0.5)]
        theta0 = truth + 0.05 * (hi - lo) * rng.standard_normal(p)
        cols, variables = [x], ["x"]
        params = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
        if odd:
            params.append("c")
        expr = balanced([f"a{i}*exp(-b{i}*x)" for i in range(k)]) + ("+c" if odd else "")
        start = "near"
    elif family == "rational":  # (A u)/(1+(A v)^2), A (n,p/2) ~ N(0,1)/sqrt(p/2); params [u.., v..]
        if p % 2:
            raise ValueError("rational family needs even p")
        h = p // 2
        A = rng.standard_normal((n, h)) / np.sqrt(h)
        truth = rng.standard_normal(p)
        theta0 = truth + 0.3 * rng.standard_normal(p)  # zero start is a saddle (all derivs 0)
        cols, variables = list(A.T), [f"x{i}" for i in range(h)]
        params = [f"u{i}" for i in range(h)] + [f"v{i}" for i in range(h)]
        z1 = balanced([f"{x}*u{i}" for i, x in enumerate(variables)])
        z2 = balanced([f"{x}*v{i}" for i, x in enumerate(variables)])
        expr, start = f"({z1})/(1.0+({z2})*({z2}))", "near"
    elif family == "coupled_tanh":  # tanh(sum_k t_k cos(k pi x)/sqrt(p)); near start (width 3)
        x = np.linspace(0.0, 1.0, n)
        truth = rng.uniform(-1.5, 1.5, size=p)
        theta0 = truth + 0.05 * 3.0 * rng.standard_normal(p)
        cols, variables = [x], ["x"]
        params = [f"t{i}" for i in range(p)]
        z = balanced([f"t{i}*cos({i}*pi*x)" for i in range(p)])
        expr, start = f"tanh(({z})/{np.sqrt(p):.17g})", "near"
    else:
        raise ValueError(f"unknown family {family!r}")
    xarg = cols[0] if len(cols) == 1 else cols
    if deriv == "numpy":  # the symbfitrs model is never compiled in this process
        model, (fn, jn) = None, numpy_fj(family, cols, p)
        y = fn(slice(None), truth)
    else:
        model = sf.compile(expr, variables=variables, params=params)
        y = np.asarray(model.predict(xarg, truth), dtype=float)
        fn = lambda rows, th: np.asarray(model.predict(_rows(cols, rows), th), float)  # noqa: E731
        jn = lambda rows, th: np.asarray(model.jacobian(_rows(cols, rows), th), float)  # noqa: E731
    if not np.all(np.isfinite(y)):
        raise RuntimeError(f"non-finite fixture for {family} p={p}")
    return dict(
        family=family,
        p=p,
        n=n,
        seed=seed,
        model=model,
        f=fn,
        jac=jn,
        cols=cols,
        xarg=xarg,
        y=y,
        truth=truth,
        theta0=np.asarray(theta0, float),
        start=start,
    )


def _ttt(hist, target):
    """Ms from fit start to first best-so-far loss <= target, or None."""
    return next((t for t, loss in hist if loss <= target), None)


class _Deadline(Exception):
    pass


def run_child(spec):  # noqa: C901 - one branch per solver, by design
    """One fit in a fresh process; prints one RESULT_JSON= line for the parent."""
    t_setup = time.perf_counter()
    import resource  # a case too big for the machine raises MemoryError instead of starving it

    resource.setrlimit(resource.RLIMIT_AS, (CHILD_AS_BYTES, CHILD_AS_BYTES))
    deriv = "compiled" if spec["solver"] == "symbfitrs" else spec.get("deriv", "compiled")
    case = build_case(spec["family"], spec["p"], spec["n"], spec["seed"], deriv)
    model, y, theta0, fwd, jfwd = case["model"], case["y"], case["theta0"], case["f"], case["jac"]
    p, n = case["p"], case["n"]

    # Solver imports are setup, not fit time: import before the timing origin
    # (and inside setup_ms) so scipy/pyceres baselines are not charged ~100 ms
    # of import time that the native symbfitrs branch never pays.
    minimize = least_squares = pyceres = None
    if spec["solver"].startswith("scipy"):
        from scipy.optimize import least_squares, minimize
    elif spec["solver"] == "ceres_lm":
        import pyceres

    setup_ms = (time.perf_counter() - t_setup) * 1000.0
    origin = time.perf_counter()
    hist, best = [], float("inf")

    def record(mse):
        nonlocal best
        if np.isfinite(mse) and mse < best:
            best = float(mse)
            hist.append(((time.perf_counter() - origin) * 1000.0, best))

    def check():
        if time.perf_counter() - origin > CAP_S:
            raise _Deadline()

    def resid(theta, rows=slice(None)):
        check()
        r = fwd(rows, theta) - y[rows]
        record(float(np.mean(r * r)))
        return r

    def jac(theta, rows=slice(None)):
        check()
        return jfwd(rows, theta)

    outcome, error, theta = "ran", "", None
    try:
        if spec["solver"] == "symbfitrs":
            res = model.fit_with_history(case["xarg"], y, p0=theta0, budget_ms=CAP_S * 1000.0)
            theta = np.asarray(res.params, float)
            elapsed_ms = (time.perf_counter() - origin) * 1000.0
            ht = np.asarray(res.history_ms, float) / 1000.0
            hl = np.asarray(res.history_loss, float)
            shift = max(0.0, float(elapsed_ms) / 1000.0 - float(ht[-1])) if len(ht) else 0.0
            hist = [
                (float(t + shift) * 1000.0, float(loss)) for t, loss in zip(ht, hl, strict=True)
            ]
            if not hist and np.isfinite(res.loss):
                hist, best = [(elapsed_ms, float(res.loss))], float(res.loss)
            elif hist:
                best = hist[-1][1]
        elif spec["solver"] == "scipy_l_bfgs":

            def fg(th):
                r = resid(th)
                return 0.5 * float(np.mean(r * r)), jac(th).T @ r / n

            # scipy's minimise spells the gradient tol "gtol" (the Fortran pgtol);
            # "pgtol" is silently ignored and the 1e-5 default stops far too early.
            out = minimize(
                fg,
                theta0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 10000, "maxfun": 100000, "ftol": 0.0, "gtol": 1e-15},
            )
            theta = np.asarray(out.x, float)
        elif spec["solver"] in ("scipy_lm", "scipy_trf"):
            method = {"scipy_lm": "lm", "scipy_trf": "trf"}[spec["solver"]]
            out = least_squares(
                resid, theta0, jac=jac, method=method, ftol=1e-15, xtol=1e-15, gtol=1e-15
            )
            theta = np.asarray(out.x, float)
        elif spec["solver"] == "ceres_lm":

            class Cost(pyceres.CostFunction):
                def __init__(self):
                    super().__init__()
                    self.set_num_residuals(n)
                    self.set_parameter_block_sizes([p])

                def Evaluate(self, parameters, residuals, jacobians):  # noqa: N802
                    th = np.array(parameters[0], dtype=float)
                    r = fwd(slice(None), th) - y
                    if not np.all(np.isfinite(r)):
                        return False
                    record(float(np.mean(r * r)))
                    residuals[:] = r
                    if jacobians is not None and len(jacobians) and jacobians[0] is not None:
                        jac_arr = jfwd(slice(None), th)
                        jacobians[0][:] = jac_arr.ravel()
                    return True

            theta = theta0.copy()
            problem = pyceres.Problem()
            problem.add_residual_block(Cost(), None, [theta])
            opts = pyceres.SolverOptions()
            opts.linear_solver_type = pyceres.LinearSolverType.DENSE_QR
            opts.trust_region_strategy_type = pyceres.TrustRegionStrategyType.LEVENBERG_MARQUARDT
            tol = 1e-15
            opts.function_tolerance = opts.gradient_tolerance = opts.parameter_tolerance = tol
            opts.max_num_iterations, opts.num_threads = 1000, 1
            opts.max_solver_time_in_seconds = CAP_S
            opts.logging_type = pyceres.LoggingType.SILENT
            pyceres.solve(opts, problem, pyceres.SolverSummary())
        elif spec["solver"] == "sarah":  # pilot port: lr=0.05p, batch 128, seed 42, 2000 epochs

            def grad(th, rows):
                r = fwd(rows, th) - y[rows]
                return jfwd(rows, th).T @ r / len(r)

            rng_s = np.random.default_rng(42)
            batch, lr, theta = 128, 0.05 * p, theta0.copy()
            resid(theta)  # initial point, as every other solver logs it
            with np.errstate(all="ignore"):
                for _epoch in range(2000):
                    check()
                    v = grad(theta, slice(None))
                    old, theta = theta.copy(), theta - lr * v
                    for _ in range(max(1, n // batch)):
                        check()
                        ix = rng_s.integers(0, n, size=batch)
                        v = v + grad(theta, ix) - grad(old, ix)
                        old, theta = theta, theta - lr * v
                        if not (np.all(np.isfinite(v)) and np.all(np.isfinite(theta))):
                            break
                    pred = fwd(slice(None), theta)
                    mse = float(np.mean((pred - y) ** 2))
                    record(mse)
                    if not np.isfinite(mse) or mse <= STRICT:
                        break
        else:
            raise NotImplementedError(spec["solver"])
        if theta is not None and spec["solver"] != "symbfitrs":
            resid(theta)
    except _Deadline:
        outcome, error = "timeout", "fit cap exceeded"
    except NotImplementedError as exc:
        outcome, error = "unsupported", f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - recorded as the fit outcome
        outcome, error = "error", f"{type(exc).__name__}: {exc}"
    print(
        "RESULT_JSON="
        + json.dumps(
            dict(
                outcome=outcome,
                error=error,
                setup_ms=setup_ms,
                start=case["start"],
                ttt_loose=_ttt(hist, LOOSE),
                ttt_strict=_ttt(hist, STRICT),
                best_mse=best,
                param_err=param_error(case["family"], theta, case["truth"]),
            )
        ),
        flush=True,
    )


def grid_cases(quick, grid="full"):
    if grid == "gaps":  # map cells the full grid leaves unverified (see r1_dense.md)
        fams, seeds = FAMILIES, range(3)
        small = [dict(family=f, p=p, n=4 * p, seed=s, suite="r1_small")
                 for f in fams for p in (2, 4, 8, 16, 32) for s in seeds]  # fmt: skip
        tall = [
            dict(family=f, p=p, n=128 * p, seed=s) for f in fams for p in (50, 100) for s in seeds
        ]
        return small + tall
    if grid == "seeds":  # p 1,000/2,000: seeds 5-9 bring each bin to 10 cases per family
        return [
            dict(family=f, p=p, n=4 * p, seed=s)
            for f in FAMILIES
            for p in (1000, 2000)
            for s in range(5, 10)
        ]
    if grid == "huge":  # p > 5,000: building one p=8,000 case alone peaks near 10 GB, so 5,200
        return [dict(family=f, p=5200, n=4 * 5200, seed=s) for f in FAMILIES for s in range(3)]
    if quick:
        return [dict(family=fam, p=50, n=200, seed=0) for fam in FAMILIES[:2]]
    cases = []
    for fam in FAMILIES:
        for p in (50, 100, 250, 500, 1000, 2000):
            ratios = [4, 16, 64] if p <= 500 else [4]
            for ratio in ratios:
                cases += [dict(family=fam, p=p, n=ratio * p, seed=s) for s in range(5)]
    return cases


def _parse_rss(text):
    m = re.search(r"peak_rss_kib=(\d+)", text or "")
    return f"{int(m.group(1)) / 1024.0:.2f}" if m else ""


def _group_peak_mib(pgid):
    """Largest VmHWM in a process group, read before a kill takes /usr/bin/time's report with it."""
    peak = 0
    for d in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            if int((d / "stat").read_text().rsplit(")", 1)[1].split()[2]) == pgid:
                hwm = re.search(r"VmHWM:\s+(\d+)", (d / "status").read_text())
                peak = max(peak, int(hwm.group(1)) if hwm else 0)
    return f"{peak / 1024.0:.2f}" if peak else ""


def run_one(case, solver, prefix=()):
    """One fresh-process fit; ``prefix`` wraps the command (R5 uses it for a RAM cap)."""
    spec = dict(case, solver=solver)
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if Path("/usr/bin/time").exists():
        cmd = [
            "/usr/bin/time",
            "-f",
            "peak_rss_kib=%M",
            sys.executable,
            "-m",
            "bench.competitive.experiments.r1_dense",
            "--child",
            json.dumps(spec),
        ]
    else:  # measured here: /usr/bin/time may be absent on some machines
        cmd = [sys.executable, "-c", _WRAP, json.dumps(spec)]
    cmd = [*prefix, *cmd]
    row = dict(
        suite=case.get("suite", SUITE),
        dataset=case.get("suite", SUITE),
        model=case["family"],
        problem=f"{case['family']}/p{case['p']}/m{case['n']}/s{case['seed']}",
        start="zero" if case["family"] == "tanh_sin" else "near",
        p=case["p"],
        m=case["n"],
        solver=solver,
        outcome="error",
        ttt_loose="",
        ttt_strict="",
        rss_mib="",
        param_err="",
        setup_ms="",
    )
    # own session, so a timeout kills the whole tree: killing only /usr/bin/time leaves a
    # multi-GB worker behind, and at p = 5,200 those orphans exhausted the runner
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            cwd=ROOT, env=env, start_new_session=True)  # fmt: skip
    try:
        out, err = proc.communicate(timeout=CAP_S + PARENT_GRACE_S)
    except subprocess.TimeoutExpired:
        peak = _group_peak_mib(proc.pid)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        _, err = proc.communicate()
        row.update(outcome="timeout", rss_mib=_parse_rss(err) or peak)
        print(f"{row['problem']} {solver} timeout (parent kill)", flush=True)
        return row, "parent timeout past cap+grace"
    row["rss_mib"] = _parse_rss(err)
    res = next(
        (json.loads(line[12:]) for line in out.splitlines() if line.startswith("RESULT_JSON=")),
        None,
    )
    if res is None:
        print(
            f"{row['problem']} {solver} error: no child result; stderr tail: {err[-500:]}",
            file=sys.stderr,
            flush=True,
        )
        return row, "no child result"
    fmt = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
    row.update(
        outcome=res["outcome"],
        start=res.get("start", row["start"]),
        ttt_loose=fmt(res["ttt_loose"]),
        ttt_strict=fmt(res["ttt_strict"]),
        setup_ms=f"{res['setup_ms']:.3f}",
        param_err="" if res.get("param_err") is None else f"{res['param_err']:.3e}",
    )
    print(
        f"{row['problem']} {solver} {row['outcome']} loose={row['ttt_loose'] or '-'} "
        f"strict={row['ttt_strict'] or '-'} rss={row['rss_mib']} "
        f"setup_ms={row['setup_ms']}",
        flush=True,
    )
    return row, res.get("error", "")


def select(quick, grid="full", family=None):
    """The cases one invocation runs: ``--family`` splits a grid across machines."""
    return [c for c in grid_cases(quick, grid) if not family or c["family"] == family]


def run_info(cases, quick, grid="full", family=None, deriv="compiled"):
    """The command and the cases this invocation ran."""
    flags = " --quick" * quick + f" --grid {grid}" + f" --family {family}" * bool(family)
    return dict(
        command=f"uv run --no-sync python -m bench.competitive.experiments.r1_dense --out DIR{flags} --deriv {deriv}",
        seeds=sorted({c["seed"] for c in cases}),
        this_run=dict(grid=grid, family=family, deriv=deriv, cases=len(cases),
                      p=sorted({c["p"] for c in cases}), families=sorted({c["family"] for c in cases})),
    )  # fmt: skip


def _meta(quick, rows, errors, wall_s, cases, deriv_mode="compiled", grid="full", family=None):
    from importlib.metadata import version

    def ver(name):
        try:
            return version(name)
        except Exception:
            return "unknown"

    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        cpu = {
            k.strip(): v.strip()
            for k, v in (line.split(":", 1) for line in out.splitlines() if ":" in line)
        }
    except Exception:
        cpu = {}
    deriv = {
        "compiled": "Python, symbfitrs-compiled derivatives (model.predict/model.jacobian)",
        "numpy": "Python, closed-form NumPy derivatives (numpy_fj); symbfitrs model not loaded",
    }[deriv_mode]
    full, ref = grid_cases(False), grid_cases(quick)
    full_fits = len(full) * len(SOLVERS)
    est = wall_s * full_fits / max(1, len(rows)) if quick else wall_s
    method = (
        "count-scaled extrapolation of this run's wall time to the full grid "
        "(lower bound: large-p fits cost more per fit than the p=50 smoke)"
        if quick
        else "measured wall time of this full run"
    )
    lscpu = {
        k: cpu[k]
        for k in (
            "Architecture",
            "Model name",
            "CPU(s)",
            "Thread(s) per core",
            "Core(s) per socket",
            "Socket(s)",
        )
        if k in cpu
    }
    native = "native Rust via Python bindings"
    spec_rows = [
        (
            "symbfitrs",
            "symbfitrs (fit_with_history)",
            native,
            "budget_ms=60000; history shifted by elapsed-last_history (pilot)",
        ),
        (
            "scipy_l_bfgs",
            "SciPy L-BFGS-B",
            deriv,
            "minimize jac=True on 0.5*MSE; ftol=0, gtol=1e-15, maxiter=10000",
        ),
        (
            "scipy_lm",
            "SciPy LM (MINPACK)",
            deriv,
            "least_squares lm, analytic jac, ftol=xtol=gtol=1e-15",
        ),
        ("scipy_trf", "SciPy TRF", deriv, "least_squares trf, analytic jac, ftol=xtol=gtol=1e-15"),
        (
            "ceres_lm",
            "Ceres LM via pyceres",
            deriv,
            "DENSE_QR, LM, tol 1e-15, max_iter=1000, time=cap, threads=1",
        ),
        (
            "sarah",
            "SARAH (port of pilot scale_pilot.py)",
            deriv,
            "lr=0.05*p, batch=128, rng seed 42, <=2000 epochs, grad of 0.5*MSE",
        ),
    ]
    solvers = {k: dict(label=x, interface=i, settings=s) for k, x, i, s in spec_rows}
    return dict(
        experiment_id="R1",
        suite=SUITE,
        hypothesis="At p>=250, L-BFGS-B reaches MSE<=1e-12 at least 5x faster than "
        "symbfitrs on at least 3 of 4 dense families, seeds pooled.",
        targets=dict(loose=LOOSE, strict=STRICT, kind="absolute MSE"),
        cap_per_fit_s=CAP_S,
        parent_timeout_s=CAP_S + PARENT_GRACE_S,
        **run_info(cases, quick, grid, family, deriv_mode),
        grid=dict(  # the default grid, for reference; this_run is what ran
            quick=quick,
            families=[f for f in FAMILIES if any(c["family"] == f for c in ref)],
            p=sorted({c["p"] for c in ref}),
            n_over_p=sorted({c["n"] // c["p"] for c in ref}),
            full_problems=len(full),
            full_fits=full_fits,
        ),
        family_notes=dict(
            tanh_sin="tanh(A th)+0.1 sin(A th), A~N(0,1)/sqrt(p), start zero",
            exp_mixture="sum a_k exp(-b_k x) (+c if odd p), synthetic.py near start",
            rational="(A u)/(1+(A v)^2), A~N(0,1)/sqrt(p/2), near start (sd 0.3)",
            coupled_tanh="tanh(sum t_k cos(k pi x)/sqrt(p)), near start",
        ),
        solvers=solvers,
        library_versions=dict(
            python=sys.version.split()[0],
            symbfitrs=ver("symbfitrs"),
            numpy=ver("numpy"),
            scipy=ver("scipy"),
            pyceres=ver("pyceres"),
        ),
        lscpu=lscpu,
        rss_method="/usr/bin/time -f peak_rss_kib=%M where available, else "
        "child-process ru_maxrss wrapper printing the same format",
        wall_time_s=round(wall_s, 3),
        estimated_full_run_wall_time_s=round(est, 1),
        estimation_method=method,
        worst_case_cap_wall_time_s=full_fits * CAP_S,
        fit_errors=errors,
        notes="Data generated noise-free from a random truth per (family,p,n,seed); "
        "y=model.predict(truth). Timing starts at the fit call; setup excluded and "
        "recorded per row (compile + data + solver imports). Threads pinned to 1.",
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m bench.competitive.experiments.r1_dense", description=__doc__
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grid", choices=["full", "gaps", "huge", "seeds"], default="full")
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--deriv", choices=["compiled", "numpy"], default="compiled")
    ap.add_argument("--child", metavar="JSON")  # internal: one fresh-process fit
    a = ap.parse_args(argv)
    if a.child:
        run_child(json.loads(a.child))
        return 0
    if not a.out:
        ap.error("--out is required (unless --child is given)")
    t0 = time.perf_counter()
    rows, errors = [], []
    cases = select(a.quick, a.grid, a.family)
    for case in cases:
        for solver in SOLVERS:
            row, err = run_one(dict(case, deriv=a.deriv), solver)
            rows.append(row)
            if err and row["outcome"] in ("error", "timeout", "unsupported"):
                errors.append(
                    dict(problem=row["problem"], solver=solver, outcome=row["outcome"], message=err)
                )
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "cases.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    wall = time.perf_counter() - t0
    (a.out / "meta.json").write_text(
        json.dumps(_meta(a.quick, rows, errors, wall, cases, a.deriv, a.grid, a.family), indent=2)
        + "\n"
    )
    print(
        f"\n{'solver':<14} {'ran':>4} {'err':>4} {'tout':>4} {'unsup':>5} "
        f"{'strict hits':>11} {'median ttt_strict ms':>21} {'median rss MiB':>15}"
    )
    for s in SOLVERS:
        r = [x for x in rows if x["solver"] == s]
        tt = [float(x["ttt_strict"]) for x in r if x["ttt_strict"] != ""]
        rss = [float(x["rss_mib"]) for x in r if x["rss_mib"] != ""]

        def med(v):
            return f"{statistics.median(v):.1f}" if v else "-"

        def cnt(o, r=r):
            return sum(x["outcome"] == o for x in r)

        print(
            f"{s:<14} {cnt('ran'):>4} {cnt('error'):>4} {cnt('timeout'):>4} "
            f"{cnt('unsupported'):>5} {len(tt):>11} {med(tt):>21} {med(rss):>15}"
        )
    print(
        f"\nwrote {a.out / 'cases.csv'} and {a.out / 'meta.json'} in {wall:.1f} s "
        f"({len(rows)} fits)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
