"""R6: does compile-once/fit-many beat process pools end to end on a queue of small fits?
H: symbfitrs Pool clears the queue >=5x faster than Ceres/SciPy in an equal-size process
pool, compile/setup included. Queue: documented substitute for the README 1,123-fit
queue (prepared external suites unavailable offline) -- compact synthetic_scale via
bench.suites.synthetic (3 families x p{2,8,32,64,99} x 10 curves) + bench.suites.shapes
(10 x 10), near+far starts, exported by bench.fitter.export.symbolic_form as in
package_run; 500 fits / 25 distinct models full, first 40 of the seed-42 permutation
quick. 100 ms per fit. Solvers: symbfitrs Pool(threads=w).fit_many; scipy_lm =
least_squares(method='lm') defaults (FD Jacobian) in multiprocessing.Pool(w) on a
per-worker SymPy-lambdified residual (function only, numpy modules); ceres_lm =
bench.baselines.ceres_lm (pyceres defaults, FD Jacobian) in Pool(w) on the same
residual. Modes: unamortised = compile inside timed queue (symbfitrs: expr jobs grouped
by variables; mp: compile on first encounter per worker); amortised = distinct models
precompiled before the timer (barrier map for mp pools). setup_s = total compile work
(symbfitrs unamortised: parent proxy compile of distinct models, fit_many does not
report it). Throughput peak RSS: /proc VmRSS summed over the process tree, sampled
20 ms during the timed wall. cases.csv (w=1) runs each fit in a fresh subprocess under
/usr/bin/time -f peak_rss_kib=%M (20 s timeout), separate from the pooled measurement.
Run: uv run --no-sync python -m bench.competitive.experiments.r6_batched --out DIR [--quick]"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "1"
import numpy as np  # noqa: E402 - after the thread-env pin above

ROOT = Path(__file__).resolve().parents[3]
SUITE = "r6_batched"
SEED = 42
BUDGET_MS = 100.0
LOOSE, STRICT = 1e-6, 1e-10  # absolute targets on normalised MSE (ref loss 0)
SOLVERS = ("symbfitrs", "scipy_lm", "ceres_lm")
CHILD_TIMEOUT_S = 20.0
FAMILIES = ("exp_mixture", "sin_mixture", "coupled_tanh")
PARAM_COUNTS = (2, 8, 32, 64, 99)


class _Deadline(BaseException):
    pass


class _Tracker:
    """Residual wrapper: 100 ms cooperative deadline + best-so-far history (normalised loss)."""

    def __init__(self, f, cols, y, denom):
        self.f, self.cols, self.y = f, cols, np.asarray(y, float)
        self.m, self.denom = self.y.size, denom
        self.t0 = time.perf_counter()
        self.best = float("inf")
        self.hist_t = []
        self.hist_l = []

    def resid(self, theta):
        if (time.perf_counter() - self.t0) * 1e3 >= BUDGET_MS:
            raise _Deadline
        with np.errstate(all="ignore"):
            r = np.asarray(np.broadcast_to(self.f(*self.cols, *theta), (self.m,)), float) - self.y
            loss = float(r @ r) / self.m / self.denom
        if np.isfinite(loss) and loss < self.best:
            self.best = loss
            self.hist_t.append((time.perf_counter() - self.t0) * 1e3)
            self.hist_l.append(loss)
        return r


def _compile_f(expr, params, variables):
    import sympy as sp

    ps = [sp.Symbol(s, real=True) for s in params]
    vs = [sp.Symbol(s, real=True) for s in variables]
    local = {s.name: s for s in (*vs, *ps)} | {"pi": sp.pi, "e": sp.E}
    return sp.lambdify([*vs, *ps], sp.parse_expr(expr, local_dict=local), modules="numpy", cse=True)


def _fit_py(solver, f, cols, y, p0, denom):
    """One SciPy/Ceres fit on a precompiled lambdified residual."""
    if solver == "scipy_lm":  # import before the tracker starts its 100 ms clock
        from scipy.optimize import least_squares
    else:
        import pyceres  # noqa: F401

        from bench.baselines import ceres_lm
    tr = _Tracker(f, cols, y, denom)
    outcome, message = "ran", ""
    try:
        if solver == "scipy_lm":
            least_squares(tr.resid, np.asarray(p0, float), method="lm")
        else:
            ceres_lm(SimpleNamespace(residual=tr.resid, p0=np.asarray(p0, float).copy()))
    except _Deadline:
        pass
    except Exception as exc:  # noqa: BLE001 - recorded as this fit's outcome
        outcome, message = "error", f"{type(exc).__name__}: {exc}"[:200]
    return {
        "outcome": outcome,
        "message": message,
        "loss_norm": tr.best,
        "hist_t_ms": tr.hist_t,
        "hist_loss_norm": tr.hist_l,
    }


_CACHE = {}
_PRELOAD_S = 0.0


def _compile_cached(expr, params, variables):
    key = (expr, tuple(variables), tuple(params))
    if key not in _CACHE:
        t0 = time.perf_counter()
        _CACHE[key] = _compile_f(expr, params, variables)
        return _CACHE[key], time.perf_counter() - t0
    return _CACHE[key], 0.0


def _winit(solver, distinct, preload):
    global _PRELOAD_S
    if not preload:
        return
    if solver == "scipy_lm":
        import scipy.optimize  # noqa: F401
    else:
        import bench.baselines  # noqa: F401
    _PRELOAD_S = sum(_compile_cached(e, p, v)[1] for e, v, p in distinct)


def _noop(_):
    return _PRELOAD_S


def _wfit(job):
    solver, expr, variables, params, x, y, p0, denom = job
    f, setup_s = _compile_cached(expr, params, variables)
    r = _fit_py(solver, f, list(x), y, p0, denom)
    return r["loss_norm"], setup_s, r["outcome"]


def _tree_rss_mib(root):
    ppid, rss = {}, {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            txt = Path(f"/proc/{name}/status").read_text()
        except OSError:
            continue
        m1, m2 = re.search(r"^PPid:\s+(\d+)", txt, re.M), re.search(r"^VmRSS:\s+(\d+)", txt, re.M)
        if m1 and m2:
            ppid[int(name)], rss[int(name)] = int(m1.group(1)), int(m2.group(1)) / 1024.0
    total, stack = 0.0, [root]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0.0)
        stack += [p for p, par in ppid.items() if par == pid]
    return total


class _Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev, self.peak = threading.Event(), 0.0

    def run(self):
        while not self.stop_ev.is_set():
            self.peak = max(self.peak, _tree_rss_mib(os.getpid()))
            self.stop_ev.wait(0.02)


def _build_queue(quick, grid="full"):
    from bench.experiment import ShapesDataset, SyntheticDataset
    from bench.fitter.export import symbolic_form
    from bench.suites import shapes, synthetic

    rng = np.random.default_rng(SEED)
    probs = synthetic.build(
        SyntheticDataset(
            kind="synthetic",
            name="compact_scale",
            families=list(FAMILIES),
            param_counts=list(PARAM_COUNTS),
            n_curves=10,
        ),
        rng,
    )
    probs += shapes.build(ShapesDataset(kind="shapes", n_curves=10), rng)
    if grid == "gaps":  # n:p > 64, which the queue's own point counts never reach
        probs = [synthetic.make_problem(f, p, rng, "r6_tall", curve=c, n_points=512)
                 for f in FAMILIES for p in (2, 3, 4) for c in range(10)]  # fmt: skip
    jobs = []
    for pb in probs:
        expr, variables, params, cols = symbolic_form(pb.model)
        for start, p0 in pb.starts.items():
            jobs.append(
                {
                    "pid": f"{pb.model_name}/p{pb.p}/m{pb.m}/s{SEED}/{pb.curve}",
                    "family": pb.model_name,
                    "start": start,
                    "expr": expr,
                    "variables": tuple(variables),
                    "params": tuple(params),
                    "x": np.asarray(cols, float),
                    "y": np.asarray(pb.y, float),
                    "p0": np.asarray(p0, float),
                    "denom": float(pb.denom),
                    "p": pb.p,
                    "m": pb.m,
                }
            )
    jobs = [jobs[i] for i in np.random.default_rng(SEED).permutation(len(jobs))]
    return jobs[:40] if quick else jobs


def _distinct(jobs):
    return list(dict.fromkeys((j["expr"], j["variables"], j["params"]) for j in jobs))


def _run_queue_sf(w, mode, jobs, distinct, sampler):
    import symbfitrs as sf

    pool = sf.Pool(threads=w)
    if mode == "amortised":
        t0 = time.perf_counter()
        models = {k: sf.compile(k[0], list(k[1]), list(k[2])) for k in distinct}
        setup_s = time.perf_counter() - t0
        spec = [
            (models[(j["expr"], j["variables"], j["params"])], j["x"], j["y"], j["p0"])
            for j in jobs
        ]
        sampler.start()
        t0 = time.perf_counter()
        res = pool.fit_many(spec, budget_ms=BUDGET_MS, progress=False)
        wall = time.perf_counter() - t0
    else:  # proxy setup (fit_many compiles inside but does not report it)
        setup_s = 0.0
        for expr, variables, params in distinct:
            t0 = time.perf_counter()
            sf.compile(expr, list(variables), list(params))
            setup_s += time.perf_counter() - t0
        sampler.start()
        t0 = time.perf_counter()
        res = [None] * len(jobs)
        for variables in dict.fromkeys(
            j["variables"] for j in jobs
        ):  # expr jobs share one variables list per call
            idx = [i for i, j in enumerate(jobs) if j["variables"] == variables]
            got = pool.fit_many(
                [(jobs[i]["expr"], jobs[i]["x"], jobs[i]["y"], jobs[i]["p0"]) for i in idx],
                variables=list(variables),
                budget_ms=BUDGET_MS,
                progress=False,
            )
            for i, r in zip(idx, got, strict=True):
                res[i] = r
        wall = time.perf_counter() - t0
    losses = [
        float(r.loss) / jobs[i]["denom"] if np.isfinite(r.loss) else float("inf")
        for i, r in enumerate(res)
    ]
    return wall, setup_s, losses


def _run_queue_mp(solver, w, mode, jobs, distinct, sampler):
    ctx = mp.get_context("fork")
    payloads = [
        (solver, j["expr"], j["variables"], j["params"], j["x"], j["y"], j["p0"], j["denom"])
        for j in jobs
    ]
    pool = ctx.Pool(
        processes=w, initializer=_winit, initargs=(solver, distinct, mode == "amortised")
    )
    try:
        if mode == "amortised":
            setup_s = float(sum(pool.map(_noop, range(w))))  # barrier: workers through initializer
        sampler.start()
        t0 = time.perf_counter()
        results = pool.map(_wfit, payloads)
        wall = time.perf_counter() - t0
    finally:
        pool.close()
        pool.join()
    if mode != "amortised":
        setup_s = float(sum(r[1] for r in results))
    return wall, setup_s, [float(r[0]) for r in results]


def _run_queue(solver, w, mode, jobs):
    sampler = _Sampler()
    if solver == "symbfitrs":
        wall, setup_s, losses = _run_queue_sf(w, mode, jobs, _distinct(jobs), sampler)
    else:
        wall, setup_s, losses = _run_queue_mp(solver, w, mode, jobs, _distinct(jobs), sampler)
    sampler.stop_ev.set()
    sampler.join(timeout=2)
    return {
        "solver": solver,
        "workers": w,
        "mode": mode,
        "wall_s": wall,
        "fits": len(jobs),
        "solved_loose": sum(v <= LOOSE for v in losses),
        "solved_strict": sum(v <= STRICT for v in losses),
        "setup_s": setup_s,
        "peak_rss_mib": sampler.peak,
    }


def _fit_single(solver, spec):
    """Fresh-child fit: compile (timed as setup, incl. first library import) then fit."""
    out = {
        "outcome": "ran",
        "message": "",
        "loss_norm": None,
        "hist_t_ms": [],
        "hist_loss_norm": [],
        "setup_ms": 0.0,
    }
    cols = [np.asarray(c, float) for c in spec["x"]]
    y, p0, denom = np.asarray(spec["y"], float), np.asarray(spec["p0"], float), float(spec["denom"])
    t0 = time.perf_counter()
    try:
        if solver == "symbfitrs":
            import symbfitrs as sf

            model = sf.compile(spec["expr"], list(spec["variables"]), list(spec["params"]))
        elif solver == "scipy_lm":
            import scipy.optimize  # noqa: F401

            f = _compile_f(spec["expr"], spec["params"], spec["variables"])
        else:
            import bench.baselines  # noqa: F401

            f = _compile_f(spec["expr"], spec["params"], spec["variables"])
    except Exception as exc:  # noqa: BLE001 - solver cannot express/compile this expression
        out.update(
            outcome="unsupported",
            message=f"{type(exc).__name__}: {exc}"[:200],
            setup_ms=(time.perf_counter() - t0) * 1e3,
        )
        return out
    out["setup_ms"] = (time.perf_counter() - t0) * 1e3
    if solver == "symbfitrs":
        try:
            t1 = time.perf_counter()
            r = model.fit_with_history(np.asarray(spec["x"], float), y, p0=p0, budget_ms=BUDGET_MS)
            elapsed_ms = (time.perf_counter() - t1) * 1e3
        except Exception as exc:  # noqa: BLE001
            out.update(outcome="error", message=f"{type(exc).__name__}: {exc}"[:200])
            return out
        if r.status in ("failure", "error"):
            out.update(outcome="error", message=r.message[:200])
            return out
        ht = np.asarray(r.history_ms, float)
        shift = max(0.0, elapsed_ms - float(ht[-1])) if ht.size else 0.0
        out["hist_t_ms"] = (ht + shift).tolist()
        out["hist_loss_norm"] = (np.asarray(r.history_loss, float) / denom).tolist()
        out["loss_norm"] = float(r.loss) / denom if np.isfinite(r.loss) else None
        return out
    r = _fit_py(solver, f, cols, y, p0, denom)
    out.update(
        outcome=r["outcome"],
        message=r["message"],
        hist_t_ms=r["hist_t_ms"],
        hist_loss_norm=r["hist_loss_norm"],
        loss_norm=r["loss_norm"] if np.isfinite(r["loss_norm"]) else None,
    )
    return out


def _ttt(hist_t, hist_l, target):
    return next((float(t) for t, loss in zip(hist_t, hist_l, strict=False) if loss <= target), None)


def _run_cases(jobs, solvers=SOLVERS):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    rows = []
    for solver in solvers:
        for job in jobs:
            spec = {
                "expr": job["expr"],
                "variables": list(job["variables"]),
                "params": list(job["params"]),
                "x": job["x"].tolist(),
                "y": job["y"].tolist(),
                "p0": job["p0"].tolist(),
                "denom": job["denom"],
            }
            row = {
                "suite": SUITE,
                "dataset": SUITE,
                "model": job["family"],
                "problem": job["pid"],
                "start": job["start"],
                "p": job["p"],
                "m": job["m"],
                "solver": solver,
                "outcome": "timeout",
                "ttt_loose": "",
                "ttt_strict": "",
                "rss_mib": "",
                "setup_ms": "",
            }
            cmd = [
                "/usr/bin/time",
                "-f",
                "peak_rss_kib=%M",
                sys.executable,
                "-m",
                "bench.competitive.experiments.r6_batched",
                "--child",
                solver,
            ]
            if not os.path.exists("/usr/bin/time"):
                cmd = cmd[3:]
            try:
                cp = subprocess.run(
                    cmd,
                    input=json.dumps(spec),
                    capture_output=True,
                    text=True,
                    timeout=CHILD_TIMEOUT_S,
                    cwd=ROOT,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                rows.append(row)
                continue
            m = re.search(r"peak_rss_kib=(\d+)", cp.stderr)
            if m:
                row["rss_mib"] = f"{int(m.group(1)) / 1024:.1f}"
            try:
                got = json.loads(cp.stdout.strip().splitlines()[-1])
            except Exception:  # noqa: BLE001 - child died; record as error
                row.update(outcome="error")
                rows.append(row)
                continue
            tl, ts = (
                _ttt(got["hist_t_ms"], got["hist_loss_norm"], LOOSE),
                _ttt(got["hist_t_ms"], got["hist_loss_norm"], STRICT),
            )
            row.update(
                outcome=got["outcome"],
                ttt_loose="" if tl is None else f"{tl:.3f}",
                ttt_strict="" if ts is None else f"{ts:.3f}",
                setup_ms=f"{got['setup_ms']:.3f}",
            )
            rows.append(row)
    return rows


def _machine_meta():
    from importlib.metadata import version

    vers = {}
    for dist in ("symbfitrs", "numpy", "scipy", "sympy", "pyceres"):
        try:
            vers[dist] = version(dist)
        except Exception:  # noqa: BLE001
            vers[dist] = "unknown"
    cpu = {}
    try:
        txt = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        for line in txt.splitlines():
            for key in ("Model name:", "CPU(s):", "Thread(s) per core:", "Core(s) per socket:"):
                if line.startswith(key):
                    cpu[key.rstrip(":")] = line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return vers, cpu


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grid", choices=["full", "gaps"], default="full")
    ap.add_argument("--child", choices=SOLVERS)
    a = ap.parse_args(argv)
    if a.child:
        print(json.dumps(_fit_single(a.child, json.load(sys.stdin))))
        if not os.path.exists("/usr/bin/time"):
            from bench.competitive.experiments import peak_rss_kib

            peak = peak_rss_kib()
            print(f"peak_rss_kib={peak}", file=sys.stderr)
        return
    if a.out is None:
        ap.error("--out is required (unless --child)")
    t_start = time.perf_counter()
    jobs = _build_queue(a.quick, a.grid)
    workers = () if a.grid == "gaps" else (1, 2) if a.quick else (1, 2, 4)  # gaps: cases only
    rows = []
    for solver in SOLVERS:
        for w in workers:
            for mode in ("unamortised", "amortised"):
                rows.append(_run_queue(solver, w, mode, jobs))
    cases = _run_cases(jobs)
    elapsed = time.perf_counter() - t_start
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "throughput.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "solver",
                "workers",
                "mode",
                "wall_s",
                "fits",
                "solved_loose",
                "solved_strict",
                "setup_s",
                "peak_rss_mib",
            ]
        )
        for r in rows:
            wr.writerow(
                [
                    r["solver"],
                    r["workers"],
                    r["mode"],
                    f"{r['wall_s']:.3f}",
                    r["fits"],
                    r["solved_loose"],
                    r["solved_strict"],
                    f"{r['setup_s']:.3f}",
                    f"{r['peak_rss_mib']:.1f}",
                ]
            )
    cols = [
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
    with open(a.out / "cases.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(cases)
    est_full = elapsed if not a.quick else elapsed * (500 / 40) * 1.3
    vers, cpu = _machine_meta()
    meta = {
        "experiment": "r6_batched",
        "command": " ".join(
            [sys.executable, "-m", "bench.competitive.experiments.r6_batched", "--out", str(a.out)]
            + (["--quick"] if a.quick else [])
        ),
        "hypothesis": "symbfitrs Pool clears the queue >=5x faster than Ceres/SciPy in an equal-size process pool, compile/setup included",
        "targets": {
            "loose": LOOSE,
            "strict": STRICT,
            "kind": "absolute normalised MSE (mean(y^2) denom, ref 0)",
        },
        "cap_per_fit_ms": BUDGET_MS,
        "child_timeout_s": CHILD_TIMEOUT_S,
        "seeds": SEED,
        "grid": {
            "queue": "compact synthetic_scale + shapes (see module docstring)",
            "full_fits": 500,
            "quick_fits": 40,
            "fits_this_run": len(jobs),
            "distinct_models_full": 25,
            "workers": list(workers),
            "modes": ["unamortised", "amortised"],
            "note": "Substitute for README 1,123-fit queue; prepared external suites not built offline",
        },
        "solvers": {
            "symbfitrs": {
                "label": "symbfitrs Pool",
                "interface": "Pool(threads=w).fit_many budget_ms=100",
                "settings": "unamortised expr jobs grouped by variables; amortised precompiled Models",
            },
            "scipy_lm": {
                "label": "SciPy LM lambdify FD",
                "interface": "fork Pool(w); least_squares(method='lm') defaults",
                "settings": "2-point FD Jacobian; 100 ms tracked deadline",
            },
            "ceres_lm": {
                "label": "pyceres LM lambdify FD",
                "interface": "fork Pool(w); bench.baselines.ceres_lm defaults",
                "settings": "forward FD Jacobian; 100 ms tracked deadline",
            },
        },
        "library_versions": vers,
        "python": sys.version.split()[0],
        "lscpu": cpu,
        "rss": {
            "throughput": "/proc VmRSS summed over process tree every 20 ms during timed wall (shared pages counted per process; amortised excludes prebuild)",
            "cases": "whole-process peak from /usr/bin/time -f peak_rss_kib=%M per fresh child",
        },
        "setup_s_note": "Total compile work; symbfitrs unamortised is a parent proxy (fit_many does not report compile time); mp amortised is summed per-worker preload reported via barrier",
        "caveats": [
            "Synthetic+shapes substitute queue, not README 1,123 fits",
            "Lambdify builds the function only (no Jacobian); SciPy/Ceres use FD Jacobians like README Python baselines",
            "FD perturbation evaluations enter best-so-far history, as in bench.runner",
            "cases.csv fresh subprocesses are separate from pooled throughput runs",
            "Child setup_ms includes first library import (sympy/scipy/pyceres) in that fresh process",
        ],
        "smoke_elapsed_s": elapsed,
        "quick": a.quick,
        "estimated_full_run_wall_time_s": est_full,
        "estimate_method": "full run measured directly"
        if not a.quick
        else "smoke elapsed x (500/40 fits) x 1.3 for the extra worker count; rough",
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"{'solver':<10} {'w':>2} {'mode':<12} {'wall_s':>8} {'fits':>5} {'loose':>6} {'strict':>7} {'setup_s':>8} {'rss_mib':>8}"
    )
    for r in rows:
        print(
            f"{r['solver']:<10} {r['workers']:>2} {r['mode']:<12} {r['wall_s']:>8.2f} {r['fits']:>5} {r['solved_loose']:>6} {r['solved_strict']:>7} {r['setup_s']:>8.2f} {r['peak_rss_mib']:>8.0f}"
        )
    for solver in SOLVERS:
        cs = [c for c in cases if c["solver"] == solver]
        print(
            f"cases {solver}: n={len(cs)} loose={sum(c['ttt_loose'] != '' for c in cs)} strict={sum(c['ttt_strict'] != '' for c in cs)} outcomes={ {o: sum(c['outcome'] == o for c in cs) for o in sorted({c['outcome'] for c in cs})} }"
        )
    print(
        f"elapsed {elapsed:.1f} s; estimated full run {est_full:.0f} s; wrote {a.out}/throughput.csv, cases.csv, meta.json"
    )


if __name__ == "__main__":
    main()
