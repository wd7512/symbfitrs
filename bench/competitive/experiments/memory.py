# ruff: noqa: E402 -- thread env vars are pinned before numpy is imported
"""Peak memory of a fit, symbfitrs against the strong rivals, one fresh process per measurement.

Each child imports its solver and runs a tiny warm-up fit, then loads the data. What it holds then
is the *footprint* (interpreter and libraries) plus the data. The peak counter is reset there, so
``extra`` is what compiling the model and fitting it added on top. Rivals get exact derivatives
from C kernels generated without symbfitrs (``native_kernel``); building them happens in the
parent and is never counted. Queues run many fits on several threads in one process
(``scipy_pool`` uses forked workers and sums their proportional set size).

Run: python -m bench.competitive.experiments.memory --out DIR [--only SCENARIO...] [--reps N]
Needs libceres-dev, gcc, cargo, scipy, sympy and pyceres.
"""

from __future__ import annotations

import os

for _v in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
    os.environ[f"{_v}_NUM_THREADS"] = "1"

import argparse
import ctypes as ct
import json
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if __name__ == "__main__" and "--child" in sys.argv:
    # The map's package imports pandas, which would count in every child's footprint.
    sys.path.insert(0, str(ROOT))
    _package = sys.modules["bench.competitive"] = ModuleType("bench.competitive")
    _package.__path__ = [str(ROOT / "bench" / "competitive")]

from bench.competitive.experiments import native_kernel as nk  # noqa: E402

CAP_S, SMALL_QUEUE_MS, THREADS = 60.0, 100.0, 4
NATIVE = ("ceres_rs_tight", "ceres_rs_chol", "minpack_rs")
SCIPY = ("scipy_lm", "scipy_trf", "scipy_l_bfgs")
DENSE = ("symbfitrs", *NATIVE, *SCIPY)
MIXTURE = ("symbfitrs", "vp_lapack", *NATIVE, "scipy_lm", "scipy_l_bfgs")
SPARSE = ("symbfitrs", "ceres_sparse", "scipy_trf_sparse")
QUEUE = ("symbfitrs", *NATIVE, "scipy_pool")


def scenarios() -> dict:
    """name -> (kind, solvers, threads, list of problem specs)."""
    out = {}

    def one(name, solvers, **spec):
        out[name] = ("single", solvers, 1, [spec])

    one("small/exp_mixture/p4/n100", DENSE, src="dense", family="exp_mixture", p=4, n=100)
    one("small/tanh_sin/p8/n32", DENSE, src="dense", family="tanh_sin", p=8, n=32)
    for family in ("tanh_sin", "rational", "coupled_tanh"):
        for p in (100, 500, 1000, 2000):
            one(f"large_dense/{family}/p{p}/n{4 * p}", DENSE,
                src="dense", family=family, p=p, n=4 * p)  # fmt: skip
    one("large_dense/tanh_sin/p500/n32000", DENSE, src="dense", family="tanh_sin", p=500, n=32000)
    for family, width in (("exp_mixture", 2), ("sin_lines", 2), ("lorentz_lines", 3)):
        for terms in (50, 250, 500):
            p = width * terms if family != "lorentz_lines" else {50: 99, 250: 501, 500: 999}[terms]
            one(f"mixture/{family}/p{p}/n{4 * p}", MIXTURE,
                src="mixture", family=family, p=p, n=4 * p)  # fmt: skip
    for family, p, n in (
        ("exp_mixture", 4, 100_000), ("exp_mixture", 4, 1_000_000), ("exp_mixture", 4, 10_000_000),
        ("coupled_tanh", 4, 1_000_000), ("coupled_tanh", 32, 100_000),
        ("coupled_tanh", 32, 1_000_000),
    ):  # fmt: skip
        one(f"large_n/{family}/p{p}/n{n}", DENSE, src="large_n", family=family, p=p, n=n)
    for family in ("local_peaks", "spline"):
        for p in (500, 2000, 5000):
            one(f"sparse/{family}/p{p}", SPARSE, src="sparse", family=family, p=p, ratio=8)
    out["queue/small_500_fits/1_thread"] = ("queue", QUEUE, 1, "r6")
    out["queue/small_500_fits/4_threads"] = ("queue", QUEUE, THREADS, "r6")
    for p, count in ((100, 64), (500, 16)):
        jobs = [dict(src="dense", family="tanh_sin", p=p, n=4 * p, seed=s) for s in range(count)]
        out[f"queue/dense_p{p}_{count}_fits/4_threads"] = ("queue", QUEUE, THREADS, jobs)
    return out


# ---------------- parent: problems and kernels ----------------


def problem(spec: dict) -> dict:
    src, family, p, seed = spec["src"], spec["family"], spec["p"], spec.get("seed", 0)
    if src == "dense":
        from bench.competitive.experiments.r1_dense import build_case

        c = build_case(family, p, spec["n"], seed, "numpy")
        return dict(expr=c["expr"], variables=c["variables"], params=c["params"],
                    x=np.array(c["cols"]), y=c["y"], p0=c["theta0"])  # fmt: skip
    if src == "mixture":
        from bench.competitive.experiments import r10_mixtures as r10

        case = dict(family=family, p=p, n=spec["n"], seed=seed)
        x, y, _, p0 = r10.problem(case)
        expr, params = r10.expression(family, p)
        return dict(expr=expr, variables=["x"], params=params, x=x[None], y=y, p0=p0)
    if src == "large_n":
        from bench.competitive.experiments import r3_large_n as r3

        x, y, _, p0 = r3.make_problem(family, p, spec["n"], seed)
        expr, params = r3.expr_and_params(family, p)
        return dict(expr=expr, variables=["x"], params=params, x=x[None], y=y, p0=p0)
    from bench.competitive.experiments import r4_sparse as r4

    pr = r4.make_problem(family, p, spec["ratio"], seed)
    expr, params = r4._sym_expr(pr)
    return dict(expr=expr, variables=["x"], params=params, x=pr["x"][None], y=pr["y"],
                p0=pr["theta0"], sparse={k: v for k, v in pr.items()})  # fmt: skip


def jobs_for(source) -> list[dict]:
    if source == "r6":
        from bench.competitive.experiments.r6_batched import _build_queue

        return [dict(j) for j in _build_queue(False)]
    return [problem(s) for s in source]


def build_payload(path: Path, kind: str, source, solvers) -> dict:
    """Write the problems and their kernels; return what the child needs to load them."""
    jobs = jobs_for(source)
    if source != "r6":
        for job, spec in zip(jobs, source, strict=True):
            job["family"] = spec["family"]  # the VarPro binary reads it
    kernels, models = [], {}
    needs_kernel = any(s in NATIVE or s in SCIPY or s == "scipy_pool" for s in solvers)
    for j in jobs:
        key = (j["expr"], tuple(j["variables"]), tuple(j["params"]))
        if key not in models:
            models[key] = len(models)
            if needs_kernel:
                k = nk.kernel_for(j["expr"], j["variables"], j["params"], j["y"].size)
                kernels.append(dict(lib=k._lib._name, p=k.p, table_len=k.table_len))
        j["model"] = models[key]
    with path.open("wb") as fh:
        budget = SMALL_QUEUE_MS if source == "r6" else CAP_S * 1e3
        pickle.dump(dict(kind=kind, jobs=jobs, kernels=kernels, budget_ms=budget), fh, protocol=5)
    return dict(path=str(path))


# ---------------- child ----------------


def status(key: str, pid="self") -> float:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(key):
            return int(line.split()[1]) / 1024
    return 0.0


def load_kernel(meta: dict):
    lib = ct.CDLL(meta["lib"])
    lib.eval.restype = ct.c_double
    lib.eval.argtypes = [ct.c_long, *[ct.c_void_p] * 6, ct.c_int, ct.c_void_p]
    return SimpleNamespace(_lib=lib, _eval=lib.eval, p=meta["p"], table_len=meta["table_len"])


def load_solver(solver: str):
    """Import the solver and fit a two-parameter problem, so its code is resident."""
    x = np.linspace(0, 1, 16)
    y, p0 = 2 * x + 1, np.zeros(2)
    if solver == "symbfitrs":
        import symbfitrs as sf

        sf.compile("a*tanh(x)+b", variables=["x"], params=["a", "b"]).fit(x, y, p0=p0)
        return sf
    if solver in NATIVE:
        nk._rivals = ct.CDLL(str(nk.CRATE / "target" / "release" / "libcompetitive_rivals.so"))
        nk._rivals.rival_queue.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t]
        nk._rivals.rival_queue.restype = None
        return None
    from scipy.optimize import least_squares, minimize

    for method in ("lm", "trf"):
        least_squares(lambda t: t[0] * x + t[1] - y, p0, method=method)
    minimize(lambda t: float(np.sum((t[0] * x + t[1] - y) ** 2)), p0, method="L-BFGS-B")
    if solver == "ceres_sparse":
        import pyceres  # noqa: F401
    if solver == "scipy_trf_sparse":
        from scipy import sparse

        least_squares(lambda t: t[0] * x + t[1] - y, p0, tr_solver="lsmr",
                      jac=lambda t: sparse.csr_matrix(np.column_stack([x, x**0])))  # fmt: skip
    return None


def scipy_fit(solver: str, bound, p0, stop_s: float) -> float:
    from scipy.optimize import least_squares, minimize

    t0, best = time.perf_counter(), [np.inf]

    class Late(Exception):
        pass

    def resid(th):
        if time.perf_counter() - t0 > stop_s:
            raise Late
        r = bound.residual(th)
        best[0] = min(best[0], float(np.mean(r * r)))
        return r

    def value(th):
        if time.perf_counter() - t0 > stop_s:
            raise Late
        mse, g = bound.value_and_gradient(th)
        best[0] = min(best[0], mse)
        return 0.5 * mse, g

    try:
        if solver == "scipy_l_bfgs":
            minimize(value, p0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=10000, maxfun=100000, ftol=0.0, gtol=1e-15))  # fmt: skip
        else:
            least_squares(resid, p0, jac=bound.jacobian, method=solver.split("_")[1],
                          ftol=1e-15, xtol=1e-15, gtol=1e-15)  # fmt: skip
    except Late:
        pass
    return best[0]


def sparse_fit(solver: str, pr: dict) -> float:
    from bench.competitive.experiments import r4_sparse as r4

    if solver == "ceres_sparse":
        import pyceres

        prob, blocks = r4._ceres_problem(pyceres, pr, True)
        opts = pyceres.SolverOptions()
        opts.num_threads, opts.max_num_iterations = 1, 100
        opts.logging_type = pyceres.LoggingType.SILENT
        opts.minimizer_progress_to_stdout = False
        opts.function_tolerance = opts.gradient_tolerance = opts.parameter_tolerance = 1e-15
        opts.max_solver_time_in_seconds = CAP_S
        opts.linear_solver_type = pyceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
        pyceres.solve(opts, prob, pyceres.SolverSummary())
        theta = np.concatenate(blocks)
    else:
        from scipy.optimize import least_squares

        theta = least_squares(
            lambda th: r4.predict(pr, th) - pr["y"], pr["theta0"],
            jac=lambda th: r4.jac(pr, th, sparse=True), method="trf", tr_solver="lsmr",
            ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=100,
        ).x  # fmt: skip
    return float(np.mean((r4.predict(pr, theta) - pr["y"]) ** 2))


def tree_pss(root: int) -> float:
    total, todo = 0, [root]
    while todo:
        pid = todo.pop()
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1])
            todo += map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
        except OSError:
            pass
    return total / 1024


_POOL: dict = {}


def _pool_fit(i: int) -> float:
    j, k = _POOL["jobs"][i], _POOL["kernels"]
    bound = nk.Bound(load_kernel(k[j["model"]]), j["x"], j["y"]).prepare()
    return scipy_fit("scipy_lm", bound, j["p0"], _POOL["budget_ms"] / 1e3)


def run_queue(solver, sf, jobs, kernels, threads, history, budget_ms) -> list[float]:
    if solver == "symbfitrs":
        models = {}
        for j in jobs:
            if j["model"] not in models:
                models[j["model"]] = sf.compile(j["expr"], list(j["variables"]), list(j["params"]))
        work = [(models[j["model"]], j["x"].squeeze() if len(j["x"]) == 1 else j["x"], j["y"],
                 j["p0"]) for j in jobs]  # fmt: skip
        results = sf.Pool(threads=threads).fit_many(work, budget_ms=budget_ms, progress=False)
        return [r.loss for r in results]
    loaded = [load_kernel(k) for k in kernels]
    built = [nk.Bound(loaded[j["model"]], j["x"], j["y"]).job(solver, j["p0"], budget_ms, 0.0, h)
             for j, h in zip(jobs, history, strict=True)]  # fmt: skip
    done = nk.run_jobs([job for job, _ in built], threads)
    return [float(h[d.history_len - 1, 1]) if d.history_len else np.inf
            for d, h in zip(done, history, strict=True)]  # fmt: skip


def child(solver: str, path: str, threads: int) -> None:
    sf = load_solver("scipy_lm" if solver == "scipy_pool" else solver)
    footprint = status("VmRSS:")
    with open(path, "rb") as fh:
        payload = pickle.load(fh)
    jobs, kernels = payload["jobs"], payload["kernels"]
    history = np.full((len(jobs), 256, 2), 0.0) if solver in NATIVE else None
    if history is not None:
        history += 1.0  # touch the pages before the baseline
    Path("/proc/self/clear_refs").write_text("5")  # reset the peak counter
    base = status("VmRSS:")
    out = dict(footprint=footprint, data=base - footprint)
    t0 = time.perf_counter()
    if solver == "scipy_pool":
        import multiprocessing as mp

        _POOL.update(jobs=jobs, kernels=kernels, budget_ms=payload["budget_ms"])
        base, peak, done = tree_pss(os.getpid()), [0.0], threading.Event()
        pool = mp.get_context("fork").Pool(threads)

        def poll():
            while not done.is_set():
                peak[0] = max(peak[0], tree_pss(os.getpid()))
                time.sleep(0.005)

        watcher = threading.Thread(target=poll)
        watcher.start()
        losses = pool.map(_pool_fit, range(len(jobs)), chunksize=1)
        done.set()
        watcher.join()
        pool.close()
        out.update(extra=peak[0] - base, total=peak[0])
    else:
        if payload["kind"] == "queue":
            losses = run_queue(solver, sf, jobs, kernels, threads, history, payload["budget_ms"])
        else:
            j = jobs[0]
            x = j["x"][0] if len(j["x"]) == 1 else j["x"]
            if solver == "symbfitrs":
                model = sf.compile(j["expr"], list(j["variables"]), list(j["params"]))
                losses = [model.fit(x, j["y"], p0=j["p0"], budget_ms=CAP_S * 1e3).loss]
            elif solver in NATIVE:
                bound = nk.Bound(load_kernel(kernels[0]), j["x"], j["y"])
                job, keep = bound.job(solver, j["p0"], CAP_S * 1e3, 0.0, history[0])
                d = nk.run_jobs([job])[0]
                losses = [float(history[0][d.history_len - 1, 1]) if d.history_len else np.inf]
            elif solver in SCIPY:
                bound = nk.Bound(load_kernel(kernels[0]), j["x"], j["y"]).prepare()
                losses = [scipy_fit(solver, bound, j["p0"], CAP_S)]
            else:
                losses = [sparse_fit(solver, j["sparse"])]
        peak = status("VmHWM:")
        out.update(extra=peak - base, total=peak)
    out["seconds"] = time.perf_counter() - t0
    out["mse"] = [float(v) for v in losses]
    out["relative"] = [
        float(v / (np.var(j["y"]) or 1.0)) for v, j in zip(losses, jobs, strict=True)
    ]
    print("MEM=" + json.dumps(out), flush=True)


def vp_child(exe: Path, path: str) -> dict:
    """Our VarPro is a bare binary: its footprint is its peak on a two-term problem."""
    from bench.competitive.experiments import r10_mixtures as r10

    with open(path, "rb") as fh:
        j = pickle.load(fh)["jobs"][0]
    family = j["family"]

    def peak(case, x, y, p0):
        data = np.r_[case["n"], case["p"] // (3 if family == "lorentz_lines" else 2), x, y, p0]
        done = subprocess.run([str(exe), r10.NATIVE_NAME[family], "vp_lapack", str(CAP_S)],
                              input=data.astype("<f8").tobytes(), capture_output=True,
                              check=True)  # fmt: skip
        return r10.parse_native(done.stdout.decode())

    tiny = dict(family=family, p=6, n=24, seed=0)
    x, y, _, p0 = r10.problem(tiny)
    floor = peak(tiny, x, y, p0)["rss_mib"]
    res = peak(dict(p=j["p0"].size, n=j["y"].size), j["x"][0], j["y"], j["p0"])
    data = (j["x"].nbytes + j["y"].nbytes) / 2**20
    mse = min(v for _, v in res["hist"])
    return dict(footprint=floor, data=data, extra=max(res["rss_mib"] - floor - data, 0.0),
                total=res["rss_mib"], seconds=res["elapsed_ms"] / 1e3, mse=[mse],
                relative=[mse / float(np.var(j["y"]))])  # fmt: skip


def measure(solver: str, path: str, threads: int, vp: Path | None) -> dict:
    if solver == "vp_lapack":
        return vp_child(vp, path)
    cmd = [sys.executable, __file__, "--child", solver, path, str(threads)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    except subprocess.TimeoutExpired:
        return dict(error="timeout")
    hit = [ln for ln in done.stdout.splitlines() if ln.startswith("MEM=")]
    return json.loads(hit[-1][4:]) if hit else dict(error=done.stderr[-600:] or "no output")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:
        child(argv[1], argv[2], int(argv[3]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="substrings of scenario names")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.setdefault("NATIVE_KERNEL_DIR", "/tmp/memory-kernels"))
    work.mkdir(parents=True, exist_ok=True)
    nk.rivals()
    from bench.competitive.experiments import r10_mixtures as r10

    vp = r10.build_binary()
    for name, (kind, solvers, threads, source) in scenarios().items():
        dest = a.out / (name.replace("/", "-") + ".json")
        if (a.only and not any(s in name for s in a.only)) or dest.exists():
            continue
        t0 = time.perf_counter()
        source = source if isinstance(source, str) else [dict(s) for s in source]
        payload = work / "payload.pkl"
        build_payload(payload, kind, source, solvers)
        built = time.perf_counter() - t0
        rows = {s: [measure(s, str(payload), threads, vp) for _ in range(a.reps)] for s in solvers}
        dest.write_text(json.dumps(dict(scenario=name, threads=threads, solvers=rows)))
        summary = " ".join(
            f"{s}={r[0]['extra']:.0f}" if "extra" in r[0] else f"{s}=ERR" for s, r in rows.items()
        )
        print(f"{name} build {built:.0f}s run {time.perf_counter() - t0 - built:.0f}s {summary}",
              flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
