# ruff: noqa: E701, E702, E402  (compact experiment script; E402: thread pinning must precede numpy)
"""R4: is there a sparse/local-dependency class where symbolic sparsity wins? Hypothesis (backlog
R4): on block-structured problems Ceres sparse Cholesky beats symbfitrs' dense path by >=10x from
p>=500. This script only measures. Fixtures (noise-free truth, "near" 5% starts, same for all):
local_peaks = sum_k h_k*exp(-((x-c_k)/w_k)^2), centres 1 apart on [0,K], widths 0.04..0.07, so the
nearest two peaks carry each obs. to <1e-30 (p=3K); spline = piecewise-linear hat basis (J free
coefficients, two hats per obs.) plus 3 global nonlinear shape params (C,mu,sigma) (p=J+3). All
solvers get exact analytic derivatives (symbfitrs symbolic; others hand-written from the same local
formulas). Each fit is a fresh subprocess under /usr/bin/time; setup (data, compile, problem
building) is separate and excluded from time-to-target (best-so-far history in the child).
Dense solvers are skipped (meta.json) when n*p*8 bytes exceeds 4 GiB."""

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
import csv
import json
import re
import resource
import statistics
import subprocess
import sys
import time
from contextlib import suppress  # noqa: E402
from importlib.metadata import version as _ver  # noqa: E402

import numpy as np  # noqa: E402

CHILD_AS_BYTES = 12 << 30  # 4 vCPU / 16 GB runner: leave room for the parent and the OS
SUITE, LOOSE, STRICT, CAP_S, GRACE_S = "r4_sparse", 1e-8, 1e-12, 60.0, 180.0
DENSE_LIMIT = 4 * 1024**3
P_GRID, RATIOS, SEEDS = [50, 100, 250, 500, 1000, 2000, 5000], [2, 4, 16, 64], [1, 2, 3]
FAMILIES = ["local_peaks", "spline"]
SOLVERS = ["symbfitrs", "ceres_sparse", "ceres_lm", "scipy_trf_sparse", "scipy_lm"]
DENSE = {"symbfitrs", "ceres_lm", "scipy_lm"}


def shape(family, p_target, ratio):
    """(p, m, aux): aux=K peaks (p=3K) or J knots (p=J+3)."""
    if family == "local_peaks":
        k = max(2, round(p_target / 3))
        return 3 * k, ratio * 3 * k, k
    j = max(4, p_target - 3)
    return j + 3, ratio * (j + 3), j


def make_problem(family, p_target, ratio, seed):
    p, m, aux = shape(family, p_target, ratio)
    rng = np.random.default_rng(
        20261218 + 7919 * seed + p_target + (0 if family == "local_peaks" else 104729)
    )
    if family == "local_peaks":
        k = aux
        x = np.linspace(0.0, k, m)
        truth = np.column_stack(
            [rng.uniform(0.5, 2.0, k), np.arange(k) + 0.5, rng.uniform(0.04, 0.07, k)]
        )
        st = truth.copy()
        st[:, 0] *= 0.95
        st[:, 1] += 0.05 * truth[:, 2]
        st[:, 2] *= 1.05
        lo = np.clip(np.floor(x).astype(int), 0, k - 2)
        ids = np.column_stack([lo, lo + 1])
        cols = (ids[:, :, None] * 3 + np.arange(3)).reshape(m, 6)
        pr = dict(
            family=family,
            p=p,
            m=m,
            x=x,
            truth=truth.ravel(),
            theta0=st.ravel(),
            ids=ids,
            cols=cols,
            k=k,
        )
    else:
        j = aux
        knots = np.linspace(0.0, 1.0, j)
        dx = 1.0 / (j - 1)
        x = np.linspace(0.0, 1.0, m)
        ph = rng.uniform(0, 2 * np.pi)
        a = 1 + 0.3 * np.sin(4 * knots + ph) + 0.2 * np.cos(9 * knots + ph / 2)
        truth = np.concatenate([a, [rng.uniform(0.5, 1.0), 0.5, 0.15]])
        st = truth.copy()
        st[:j] *= 0.95
        st[j:] = [truth[j] * 0.95, truth[j + 1] + 0.0075, truth[j + 2] * 1.05]
        idx = np.clip(np.floor(x / dx).astype(int), 0, j - 2)
        t = (x - knots[idx]) / dx
        cols = np.column_stack([idx, idx + 1, np.full(m, j), np.full(m, j + 1), np.full(m, j + 2)])
        pr = dict(
            family=family,
            p=p,
            m=m,
            x=x,
            truth=truth,
            theta0=st,
            idx=idx,
            t=t,
            cols=cols,
            j=j,
            knots=knots,
            dx=dx,
        )
    pr["y"] = predict(pr, pr["truth"])
    return pr


def predict(pr, th):
    if pr["family"] == "local_peaks":
        hcw = th.reshape(-1, 3)[pr["ids"]]
        d = pr["x"][:, None] - hcw[:, :, 1]
        return np.sum(hcw[:, :, 0] * np.exp(-((d / hcw[:, :, 2]) ** 2)), axis=1)
    j = pr["j"]
    C, mu, sig = th[j:]
    return (
        (1 - pr["t"]) * th[pr["idx"]]
        + pr["t"] * th[pr["idx"] + 1]
        + C * np.exp(-(((pr["x"] - mu) / sig) ** 2))
    )


def jac_local(pr, th):
    """Exact analytic derivatives at each observation's local params (cols order)."""
    if pr["family"] == "local_peaks":
        hcw = th.reshape(-1, 3)[pr["ids"]]
        h, c, w = hcw[:, :, 0], hcw[:, :, 1], hcw[:, :, 2]
        d = pr["x"][:, None] - c
        e = np.exp(-((d / w) ** 2))
        return np.stack([e, h * e * 2 * d / w**2, h * e * 2 * d**2 / w**3], axis=-1).reshape(
            pr["m"], -1
        )
    j = pr["j"]
    C, mu, sig = th[j:]
    d = pr["x"] - mu
    g = np.exp(-((d / sig) ** 2))
    return np.column_stack(
        [1 - pr["t"], pr["t"], g, C * g * 2 * d / sig**2, C * g * 2 * d**2 / sig**3]
    )


def jac(pr, th, sparse=False):
    rows = np.repeat(np.arange(pr["m"]), pr["cols"].shape[1])
    vals = jac_local(pr, th).ravel()
    if sparse:
        from scipy import sparse as sp

        return sp.coo_matrix((vals, (rows, pr["cols"].ravel())), shape=(pr["m"], pr["p"])).tocsc()
    J = np.zeros((pr["m"], pr["p"]))
    J[rows, pr["cols"].ravel()] = vals
    return J


def _ttt(hist, target):
    return next((t * 1000 for t, mse in hist if mse <= target), None)


def _record(hist, t0, mse):
    if not hist or mse < hist[-1][1]:
        hist.append((time.perf_counter() - t0, float(mse)))


def _finish(hist, outcome, error, setup_ms, fit_s):
    try:
        import resource

        rss_self = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )  # KiB on Linux; fallback if no GNU time
    except Exception:
        rss_self = None
    return dict(
        outcome=outcome,
        error=error[:500],
        setup_ms=round(float(setup_ms), 3),
        fit_s=round(float(fit_s), 6),
        rss_mib_self=rss_self,
        ttt_loose_ms=_ttt(hist, LOOSE),
        ttt_strict_ms=_ttt(hist, STRICT),
        final_mse=min((m for _, m in hist), default=float("nan")),
    )


def _bal(terms):
    if len(terms) == 1:
        return terms[0]
    h = len(terms) // 2
    return f"({_bal(terms[:h])}+{_bal(terms[h:])})"


def _sym_expr(pr):
    if pr["family"] == "local_peaks":
        terms = [f"h{k}*exp(-((x-c{k})/w{k})**2)" for k in range(pr["k"])]
        params = [n for k in range(pr["k"]) for n in (f"h{k}", f"c{k}", f"w{k}")]
    else:
        terms = [
            f"a{j}*max(1-abs(x-{float(k)!r})/{float(pr['dx'])!r},0)"
            for j, k in enumerate(pr["knots"])
        ]
        terms.append("C*exp(-((x-mu)/sigma)**2)")
        params = [f"a{j}" for j in range(pr["j"])] + ["C", "mu", "sigma"]
    return _bal(terms), params


class _Timeout(Exception):
    pass


def _local_one(pr, i, vals):
    """(prediction, [block derivatives]) for one obs. from local values in cols order."""
    if pr["family"] == "local_peaks":
        pred, derivs = 0.0, []
        for b in range(2):
            h, c, w = vals[3 * b : 3 * b + 3]
            d = pr["x"][i] - c
            e = np.exp(-((d / w) ** 2))
            pred += h * e
            derivs.append([e, h * e * 2 * d / w**2, h * e * 2 * d**2 / w**3])
        return pred, derivs
    t = pr["t"][i]
    d = pr["x"][i] - vals[3]
    g = np.exp(-((d / vals[4]) ** 2))  # vals: aL,aR,C,mu,sigma
    return (1 - t) * vals[0] + t * vals[1] + vals[2] * g, [
        [1 - t],
        [t],
        [g, vals[2] * g * 2 * d / vals[4] ** 2, vals[2] * g * 2 * d**2 / vals[4] ** 3],
    ]


def _ceres_problem(pyceres, pr, sparse):
    prob = pyceres.Problem()
    if not sparse:
        theta = pr["theta0"].copy()

        class DenseCost(pyceres.CostFunction):
            def __init__(self):
                super().__init__()
                self.set_num_residuals(pr["m"])
                self.set_parameter_block_sizes([pr["p"]])

            def Evaluate(self, parameters, residuals, jacobians):  # noqa: N802
                th = np.array(parameters[0])
                r = predict(pr, th) - pr["y"]
                if not np.all(np.isfinite(r)):
                    return False
                residuals[:] = r
                if jacobians is not None and jacobians[0] is not None:
                    jacobians[0][:] = jac(pr, th).ravel()
                return True

        prob.add_residual_block(DenseCost(), None, [theta])
        return prob, [theta]
    blocks = (
        [pr["theta0"][3 * k : 3 * k + 3].copy() for k in range(pr["k"])]
        if pr["family"] == "local_peaks"
        else [pr["theta0"][j : j + 1].copy() for j in range(pr["j"])]
        + [pr["theta0"][pr["j"] :].copy()]
    )

    class LocalCost(pyceres.CostFunction):
        def __init__(self, i):
            super().__init__()
            self.i = i
            self.set_num_residuals(1)
            self.set_parameter_block_sizes([3, 3] if pr["family"] == "local_peaks" else [1, 1, 3])

        def Evaluate(self, parameters, residuals, jacobians):  # noqa: N802
            vals = np.concatenate(
                [np.asarray(parameters[b], float) for b in range(len(parameters))]
            )
            pred, derivs = _local_one(pr, self.i, vals)
            r = pred - pr["y"][self.i]
            if not np.isfinite(r):
                return False
            residuals[:] = [r]
            if jacobians is not None:
                for b in range(len(parameters)):
                    if jacobians[b] is not None:
                        jacobians[b][:] = np.asarray(derivs[b]).ravel()
            return True

    for i in range(pr["m"]):
        pars = (
            [blocks[q] for q in pr["ids"][i]]
            if pr["family"] == "local_peaks"
            else [blocks[pr["idx"][i]], blocks[pr["idx"][i] + 1], blocks[-1]]
        )
        prob.add_residual_block(LocalCost(i), None, pars)
    return prob, blocks


def _run_child(a):
    """One fit in this fresh process. Setup excluded from ttt; prints RESULT<tab>{json}."""
    hist, outcome, error, setup_ms, fit_s, t_setup = [], "ran", "", 0.0, 0.0, time.perf_counter()
    # Cap the address space so an oversized case fails as MemoryError instead of the runner OOMing.
    resource.setrlimit(resource.RLIMIT_AS, (CHILD_AS_BYTES, CHILD_AS_BYTES))
    try:
        if a.solver == "symbfitrs":
            import symbfitrs as sf
        elif a.solver.startswith("scipy"):
            from scipy import sparse
            from scipy.optimize import least_squares
        else:
            import pyceres
        t_setup = time.perf_counter()
        pr = make_problem(a.family, a.p_target, a.ratio, a.seed)
        x, y, th0 = pr["x"], pr["y"], pr["theta0"]
        if a.solver == "symbfitrs":
            expr, params = _sym_expr(pr)
            model = sf.compile(expr, variables=["x"], params=params)
            setup_ms = (time.perf_counter() - t_setup) * 1000
            t0 = time.perf_counter()
            res = model.fit_with_history(x, y, p0=th0, budget_ms=CAP_S * 1000)
            fit_s = time.perf_counter() - t0
            ht = np.asarray(res.history_ms) / 1000
            shift = max(0.0, fit_s - float(ht[-1])) if len(ht) else 0.0  # pilot convention
            hist = [
                (float(t + shift), float(loss))
                for t, loss in zip(ht, np.asarray(res.history_loss), strict=True)
            ]
            if res.status == "deadline":
                outcome = "timeout"
            elif res.status in ("error", "failure"):
                outcome, error = "error", res.message
        elif a.solver.startswith("scipy"):
            pattern = None
            if a.solver == "scipy_trf_sparse":
                rows = np.repeat(np.arange(pr["m"]), pr["cols"].shape[1])
                pattern = sparse.coo_matrix(
                    (np.ones(rows.size), (rows, pr["cols"].ravel())), shape=(pr["m"], pr["p"])
                ).tocsr()
            setup_ms = (time.perf_counter() - t_setup) * 1000
            t0 = [time.perf_counter()]

            def fun(th):
                r = predict(pr, th) - y
                _record(hist, t0[0], float(np.mean(r * r)))
                if time.perf_counter() - t0[0] > CAP_S:
                    raise _Timeout()
                return r

            def jacf(th):
                if time.perf_counter() - t0[0] > CAP_S:
                    raise _Timeout()
                return jac(pr, th, sparse=pattern is not None)

            kw = dict(ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=10000)
            kw.update(
                dict(method="lm")
                if pattern is None
                else dict(method="trf", tr_solver="lsmr", jac_sparsity=pattern)
            )
            try:
                sol = least_squares(fun, th0, jac=jacf, **kw)
                _record(hist, t0[0], float(np.mean((predict(pr, sol.x) - y) ** 2)))
            except _Timeout:
                outcome = "timeout"
            fit_s = time.perf_counter() - t0[0]
        else:  # Ceres ttt: per-iteration accepted-cost callbacks (see meta.json)
            t0 = [0.0]

            class CB(pyceres.IterationCallback):
                def __call__(self, summary):
                    hist.append((time.perf_counter() - t0[0], 2 * summary.cost / pr["m"]))
                    return pyceres.CallbackReturnType.SOLVER_CONTINUE

            prob, blocks = _ceres_problem(pyceres, pr, a.solver == "ceres_sparse")
            setup_ms = (time.perf_counter() - t_setup) * 1000
            t0[0] = time.perf_counter()
            _record(hist, t0[0], float(np.mean((y - predict(pr, th0)) ** 2)))
            opts = pyceres.SolverOptions()
            opts.num_threads = 1
            opts.minimizer_progress_to_stdout = False
            opts.logging_type = pyceres.LoggingType.SILENT
            opts.max_solver_time_in_seconds = CAP_S
            opts.function_tolerance = opts.gradient_tolerance = opts.parameter_tolerance = 1e-15
            opts.max_num_iterations = 100
            opts.callbacks = [CB()]
            opts.linear_solver_type = (
                pyceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
                if a.solver == "ceres_sparse"
                else pyceres.LinearSolverType.DENSE_NORMAL_CHOLESKY
            )
            summ = pyceres.SolverSummary()
            pyceres.solve(opts, prob, summ)
            fit_s = time.perf_counter() - t0[0]
            theta = blocks[0] if a.solver == "ceres_lm" else np.concatenate(blocks)
            _record(hist, t0[0], float(np.mean((predict(pr, theta) - y) ** 2)))
            if fit_s >= 0.95 * CAP_S:
                outcome = "timeout"
            if "FAILURE" in str(summ.termination_type):
                outcome, error = "error", summ.message
    except _Timeout:
        outcome, fit_s = "timeout", CAP_S
        setup_ms = (time.perf_counter() - t_setup) * 1000
    except Exception as e:
        outcome, error, setup_ms = (
            "error",
            f"{type(e).__name__}: {e}",
            (time.perf_counter() - t_setup) * 1000,
        )
    return _finish(hist, outcome, error, setup_ms, fit_s)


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
]


def _write_cases(out, rows):
    with open(os.path.join(out, "cases.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def _spawn(cmd):
    t0 = time.perf_counter()
    full = (
        ["/usr/bin/time", "-f", "peak_rss_kib=%M", *cmd] if os.path.exists("/usr/bin/time") else cmd
    )
    proc = subprocess.Popen(
        full,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ),
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=CAP_S + GRACE_S)
        killed = False
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), 9)
        out, err = proc.communicate()
        killed = True
    return dict(killed=killed, wall=time.perf_counter() - t0, out=out or "", err=err or "")


SOLVER_META = {
    "symbfitrs": dict(
        label="symbfitrs dense symbolic LM",
        interface="compile(full expression); fit_with_history(budget=cap)",
        derivatives="exact (symbolic)",
        settings=f"budget_ms={CAP_S * 1000:.0f}",
    ),
    "ceres_sparse": dict(
        label="Ceres LM sparse (pyceres)",
        interface="one residual block/obs. touching only local parameter blocks",
        derivatives="exact analytic",
        settings=f"SPARSE_NORMAL_CHOLESKY tol=1e-15 max_iter=100 max_time={CAP_S}s threads=1",
    ),
    "ceres_lm": dict(
        label="Ceres LM dense (pyceres)",
        interface="single residual block over all parameters",
        derivatives="exact analytic",
        settings=f"DENSE_NORMAL_CHOLESKY tol=1e-15 max_iter=100 max_time={CAP_S}s threads=1",
    ),
    "scipy_trf_sparse": dict(
        label="SciPy TRF+LSMR sparse",
        interface="least_squares(trf, tr_solver='lsmr', jac_sparsity=local pattern)",
        derivatives="exact analytic sparse",
        settings="tol=1e-15 max_nfev=10000",
    ),
    "scipy_lm": dict(
        label="SciPy LM dense",
        interface="least_squares(method='lm')",
        derivatives="exact analytic dense",
        settings="tol=1e-15 max_nfev=10000",
    ),
}


def _meta(quick, skipped, errors, wall, est):
    def v(n):
        try:
            return _ver(n)
        except Exception:
            return None

    cpu = {}
    try:
        for line in subprocess.run(
            ["lscpu"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines():
            if ":" in line:
                cpu[line.split(":")[0].strip()] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    return dict(
        experiment_id="R4",
        suite=SUITE,
        quick=quick,
        command="uv run --no-sync python -m bench.experiments.r4_sparse --out DIR"
        + (" --quick" if quick else ""),
        targets=dict(loose=LOOSE, strict=STRICT, kind="absolute MSE"),
        cap_per_fit_s=CAP_S,
        external_timeout_s=CAP_S + GRACE_S,
        seeds=[1] if quick else SEEDS,
        grid=dict(
            p=[50, 100] if quick else P_GRID,
            n_over_p=[4] if quick else RATIOS,
            families=FAMILIES,
            solvers=SOLVERS,
        ),
        solvers=SOLVER_META,
        library_versions=dict(
            python=sys.version.split()[0],
            numpy=v("numpy"),
            scipy=v("scipy"),
            pyceres=v("pyceres"),
            symbfitrs=v("symbfitrs"),
        ),
        machine=dict(
            model=cpu.get("Model name"),
            cpus=cpu.get("CPU(s)"),
            threads_per_core=cpu.get("Thread(s) per core"),
            cores_per_socket=cpu.get("Core(s) per socket"),
        ),
        dense_jacobian_limit_bytes=DENSE_LIMIT,
        skipped_dense=skipped,
        child_errors=errors,
        rss_note="/usr/bin/time -f peak_rss_kib preferred; child ru_maxrss fallback where GNU time absent",
        dense_rule="dense solvers skipped (no row) when n*p*8 > limit; sparse solvers still run",
        ttt_note="ms from fit start to first best-so-far loss <= target; symbfitrs shifted per pilot; Ceres per-iteration accepted-cost callbacks",
        wall_time_s=round(wall, 3),
        estimated_full_run_wall_s=est,
        estimate_method="lower bound: per planned fit, median smoke overhead + min(cap, median smoke fit_s for solver/family scaled by n*p (dense) or n (sparse))",
        starts="near: heights/coefficients*0.95, centres+0.05*width, widths*1.05; spline globals C*0.95, mu+0.0075, sigma*1.05",
    )


def _estimate(fits):
    if not fits:
        return None
    over = statistics.median(f["overhead"] for f in fits)
    med = {}
    for f in fits:
        med.setdefault((f["solver"], f["family"]), []).append(f)
    total = 0.0
    for fam in FAMILIES:
        for pt in P_GRID:
            for ratio in RATIOS:
                for _seed in SEEDS:
                    p, m, _ = shape(fam, pt, ratio)
                    for s in SOLVERS:
                        if s in DENSE and m * p * 8 > DENSE_LIMIT:
                            continue
                        grp = med.get((s, fam)) or fits
                        dense = s in DENSE
                        base = statistics.median(g["m"] * g["p"] if dense else g["m"] for g in grp)
                        total += over + min(
                            CAP_S,
                            statistics.median(g["fit_s"] for g in grp)
                            * max(1.0, (m * p if dense else m) / max(base, 1)),
                        )
    return round(total, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grid", choices=["full", "gaps"], default="full")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--family")
    ap.add_argument("--p-target", type=int)
    ap.add_argument("--ratio", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--solver")
    a = ap.parse_args(argv)
    if a.child:
        print("RESULT\t" + json.dumps(_run_child(a)), flush=True)
        return 0
    if not a.out:
        ap.error("--out is required")
    os.makedirs(a.out, exist_ok=True)
    t_start = time.perf_counter()
    rows, skipped, errors, fits = [], [], {}, []
    # gaps: p > 5,000 and n:p > 64, which the full grid leaves unverified
    grid = [
        (pt, r) for pt in ([50, 100] if a.quick else P_GRID) for r in ([4] if a.quick else RATIOS)
    ]
    if a.grid == "gaps":
        grid = [(10000, 4)] + [(pt, 128) for pt in (50, 100, 250)]
    for fam in [a.family] if a.family else FAMILIES:  # --family splits a run across machines
        for pt, ratio in grid:
            for seed in [1] if a.quick else SEEDS:
                p, m, _ = shape(fam, pt, ratio)
                problem = f"{fam}/p{p}/m{m}/s{seed}"
                for solver in SOLVERS:
                    if solver in DENSE and m * p * 8 > DENSE_LIMIT:
                        skipped.append(
                            dict(problem=problem, solver=solver, dense_jacobian_bytes=m * p * 8)
                        )
                        continue
                    cmd = [
                        sys.executable,
                        "-m",
                        "bench.experiments.r4_sparse",
                        "--child",
                        "--family",
                        fam,
                        "--p-target",
                        str(pt),
                        "--ratio",
                        str(ratio),
                        "--seed",
                        str(seed),
                        "--solver",
                        solver,
                    ]
                    got = _spawn(cmd)
                    wall = got["wall"]
                    res, rss = None, None
                    mm = re.search(r"peak_rss_kib=(\d+)", got["err"])
                    if mm:
                        rss = round(int(mm.group(1)) / 1024, 3)
                    for line in got["out"].splitlines():
                        if line.startswith("RESULT\t"):
                            try:
                                res = json.loads(line[7:])
                            except Exception:
                                res = None
                    if got["killed"] or res is None:
                        outcome = "timeout" if got["killed"] else "error"
                        ttt_l = ttt_s = setup = ""
                        if not got["killed"]:
                            errors[f"{problem}|{solver}"] = (got["err"] or got["out"])[-500:]
                    else:
                        outcome, ttt_l, ttt_s, setup = (
                            res["outcome"],
                            res["ttt_loose_ms"],
                            res["ttt_strict_ms"],
                            res["setup_ms"],
                        )
                        if rss is None and res.get("rss_mib_self") is not None:
                            rss = round(float(res["rss_mib_self"]), 3)
                        if res.get("error"):
                            errors[f"{problem}|{solver}"] = res["error"]
                        fits.append(
                            dict(
                                solver=solver,
                                family=fam,
                                p=p,
                                m=m,
                                fit_s=res.get("fit_s") or 0.0,
                                overhead=max(
                                    0.0,
                                    wall
                                    - (res.get("fit_s") or 0)
                                    - (res.get("setup_ms") or 0) / 1000,
                                ),
                            )
                        )
                    rows.append(
                        dict(
                            suite=SUITE,
                            dataset=SUITE,
                            model=fam,
                            problem=problem,
                            start="near",
                            p=p,
                            m=m,
                            solver=solver,
                            outcome=outcome,
                            ttt_loose="" if ttt_l in (None, "") else round(float(ttt_l), 3),
                            ttt_strict="" if ttt_s in (None, "") else round(float(ttt_s), 3),
                            rss_mib="" if rss is None else rss,
                            setup_ms=setup,
                        )
                    )
                    _write_cases(a.out, rows)  # after every fit, so a lost runner keeps its rows
                    print(
                        f"{problem} {solver}: {outcome} ttt_strict_ms={ttt_s} wall={wall:.2f}s",
                        flush=True,
                    )
    _write_cases(a.out, rows)
    wall = time.perf_counter() - t_start
    est = _estimate(fits)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(_meta(a.quick, skipped, errors, wall, est), f, indent=2)
    print(
        f"\n{'problem':28} {'solver':18} {'outcome':9} {'ttt_loose':>10} {'ttt_strict':>10} {'rss_mib':>8}"
    )
    for r in rows:
        print(
            f"{r['problem']:28} {r['solver']:18} {r['outcome']:9} {str(r['ttt_loose']):>10} {str(r['ttt_strict']):>10} {str(r['rss_mib']):>8}"
        )
    print(f"\nn={len(rows)} fits, wall={wall:.1f}s, estimated full-run wall={est}s (see meta.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
