# ruff: noqa: E402 -- thread env vars are pinned before numpy is imported
"""R3: does time scale linearly in n at fixed p? (issue #291, docs/competitive/methodology.md R3)

exp_mixture (separable) + coupled_tanh, noise-free y from a random truth on x in [0,1],
"near" start (near_scale 0.05, cf. bench/suites/synthetic.py). Each fit runs in a fresh
subprocess (/usr/bin/time-wrapped when present) for whole-process peak RSS; the worker
records every objective evaluation (time, MSE) to a history file as it goes.

``--deriv native`` gives every rival derivatives that owe nothing to symbfitrs (SymPy + gcc,
``native_kernel``) and adds native Ceres and MINPACK; the default keeps the published setup.
"""

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"
import argparse
import contextlib
import csv
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
import time

from bench.competitive.experiments import EXPERIMENT_COLS  # noqa: E402

SUITE = "r3_large_n"
FAMILIES = ["exp_mixture", "coupled_tanh"]
SOLVERS = ["symbfitrs", "scipy_lm", "scipy_trf", "scipy_l_bfgs", "ceres_lm", "torch_adam", "sarah"]
NATIVE = ["ceres_rs_tight", "ceres_rs_chol", "minpack_rs"]  # --deriv native only
# torch_adam already has its own autograd, so the native rerun leaves it out.
NATIVE_RUN = ["symbfitrs", *NATIVE, "scipy_lm", "scipy_trf", "scipy_l_bfgs", "ceres_lm", "sarah"]
DENSE = {
    "scipy_lm",
    "scipy_trf",
    "scipy_l_bfgs",
    "ceres_lm",
}  # solvers forming a dense n x p Jacobian
FULL_P, FULL_N, FULL_SEEDS = [4, 32], [10**2, 10**3, 10**4, 10**5, 10**6, 10**7], [0, 1, 2]
QUICK_P, QUICK_N, QUICK_SEEDS = [4], [10**2, 10**3, 10**4], [0]
CAP_FULL_MS, CAP_QUICK_MS = 30_000, 10_000
TARGET_LOOSE, TARGET_STRICT = 1e-8, 1e-12  # absolute MSE (noise-free; reference loss 0)
HIT_GRACE_MS, PARENT_GRACE_S, JAC_SKIP_BYTES = 500.0, 5.0, 4 * 1024**3
# Per-worker address-space cap: a fit that would exhaust the 16 GB runner raises MemoryError
# (recorded as an error row) instead of starving the machine, which lost the first full run.
WORKER_AS_BYTES = 10 * 1024**3
# The native rivals also keep a data-only table (2.4 GiB at p=32, n=10^7) beside the Jacobian.
NATIVE_AS_BYTES = 13 * 1024**3
COLUMNS = EXPERIMENT_COLS


class FitTimeout(Exception):
    pass


def expr_and_params(family, p):
    if family == "exp_mixture":
        k = p // 2
        odd = ["c"] if p % 2 else []
        return "+".join(f"a{i}*exp(-b{i}*x)" for i in range(k)) + ("+c" if odd else ""), [
            f"a{i}" for i in range(k)
        ] + [f"b{i}" for i in range(k)] + odd
    return "tanh((" + "+".join(
        ["t0"] + [f"t{i}*cos({i}*pi*x)" for i in range(1, p)]
    ) + f")/sqrt({p}))", [f"t{i}" for i in range(p)]


def predict_np(np, family, x, theta):  # chunked; never materialises an n x p design
    p, out, ks, k = (
        len(theta),
        np.empty(len(x)),
        np.arange(len(theta), dtype=float),
        len(theta) // 2,
    )
    for s in range(0, len(x), 131072):
        xc = x[s : s + 131072]
        out[s : s + len(xc)] = (
            np.exp(-np.outer(xc, theta[k : 2 * k])) @ theta[:k] + (theta[2 * k] if p % 2 else 0.0)
            if family == "exp_mixture"
            else np.tanh(np.cos(np.pi * np.outer(xc, ks)) @ theta / math.sqrt(p))
        )
    return out


def make_problem(
    family, p, n, seed
):  # truth/start depend only on (family, p, seed): same for all n
    import numpy as np

    rng = np.random.default_rng(np.random.SeedSequence([20261218, seed, p, FAMILIES.index(family)]))
    if family == "exp_mixture":  # boxes/stratified rates from bench/suites/synthetic.py
        k = p // 2
        u = (np.arange(k) + rng.uniform(size=k)) / k
        truth = np.r_[
            rng.uniform(0.5, 1.5, k),
            np.exp(np.log(0.3) + u * (np.log(6.0) - np.log(0.3))),
            rng.uniform(-0.5, 0.5, size=p % 2),
        ]
        width = np.r_[np.full(k, 1.0), np.full(k, 5.7), np.ones(p % 2)]
    else:
        truth, width = rng.uniform(-1.5, 1.5, p), np.full(p, 3.0)
    x = np.linspace(0.0, 1.0, n)
    return (
        x,
        predict_np(np, family, x, truth),
        truth,
        truth + 0.05 * width * rng.standard_normal(p),
    )  # near start


def first_hit(history, target, cap_ms):
    best = math.inf
    for t, loss in history:
        best = min(best, loss)
        if best <= target and t <= cap_ms + HIT_GRACE_MS:
            return float(t)
    return None


def _mse_np(np, family, x, y, theta):
    r = predict_np(np, family, x, theta) - y
    return float(r @ r / len(r))


class Recorder:
    def __init__(self, origin, fh):
        self.origin, self.fh, self.hist = origin, fh, []

    def elapsed_ms(self):
        return (time.perf_counter() - self.origin) * 1000.0

    def __call__(self, mse):
        t = self.elapsed_ms()
        self.hist.append((t, float(mse)))
        if self.fh:
            self.fh.write(f"{t:.3f} {float(mse):.17g}\n")
            self.fh.flush()


def _write_json(path, outcome, setup_ms, elapsed_ms, hist, final, msg):
    from bench.competitive.experiments import peak_rss_kib

    try:
        rss = peak_rss_kib() / 1024.0
    except Exception:
        rss = None
    json.dump(
        {
            "outcome": outcome,
            "setup_ms": setup_ms,
            "elapsed_ms": elapsed_ms,
            "history": hist,
            "final_loss": final,
            "message": msg,
            "rss_mib_self": rss,
        },
        open(path, "w"),  # noqa: SIM115 (handle outlives this scope)
    )


class NativeModel:
    """``predict`` / ``jacobian`` of a model, from the native kernel instead of symbfitrs."""

    def __init__(self, family, p, x):
        from bench.competitive.experiments import native_kernel as nk

        expr, params = expr_and_params(family, p)
        self.x, self.full = x, nk.kernel_for(expr, ["x"], params, len(x))
        self.batch = nk.Kernel(expr, ["x"], params, cache=False)  # mini-batches: no table
        self._bound = None

    def bound(self, x):
        if x is not self.x:
            return self.batch.bind(x, x)  # y is unused by predict and jacobian
        if self._bound is None:
            self._bound = self.full.bind(x, x).prepare()
        return self._bound

    def predict(self, x, theta):
        import numpy as np

        b = self.bound(x)
        return b.residual(theta) + b.y

    def jacobian(self, x, theta):
        return self.bound(x).jacobian(theta)


def native_fit(model, y, p0, solver, cap_ms, stop_mse):
    """One native Ceres / MINPACK fit; returns its (ms, mse) history."""
    from bench.competitive.experiments import native_kernel as nk

    job, keep = model.full.bind(model.x, y).job(solver, p0, cap_ms, stop_mse)
    done = nk.run_jobs([job])[0]
    hist = [(float(t), float(v)) for t, v in keep[2][: done.history_len]]
    return hist, done.elapsed_ms


def warm_up(solver, family, p, seed):
    """One untimed fit of the 100-row problem, so first-call costs stay off the clock."""
    x, y, _truth, p0 = make_problem(family, p, 100, seed)
    if solver == "symbfitrs":
        import symbfitrs as sf

        expr, params = expr_and_params(family, p)
        sf.compile(expr, variables=["x"], params=params).fit(x, y, p0=p0)
    elif solver in NATIVE:
        native_fit(NativeModel(family, p, x), y, p0, solver, 1000.0, TARGET_STRICT)
    elif solver.startswith("scipy"):
        from scipy.optimize import least_squares, minimize

        least_squares(lambda t: t - 1.0, [0.0], method="trf" if solver != "scipy_lm" else "lm")
        minimize(lambda t: float((t - 1.0) @ (t - 1.0)), [0.0], method="L-BFGS-B")


def worker(a):
    import resource

    native = a.deriv == "native"
    limit = NATIVE_AS_BYTES if native else WORKER_AS_BYTES
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    import numpy as np

    t0 = time.perf_counter()
    outcome, timed_out, msg, hist_override, rec, elapsed_ms = "ran", False, "", None, None, 0.0
    fh = open(a.hist, "w")  # noqa: SIM115 (handle outlives this scope)
    try:
        x, y, _truth, p0 = make_problem(a.family, a.p, a.n, a.seed)
        model = torch = None
        if a.solver == "torch_adam":
            try:
                import torch as _t

                _t.set_num_threads(1)
                torch = _t
            except Exception as exc:
                fh.write(f"setup_ms {(time.perf_counter() - t0) * 1000:.3f}\n")
                fh.close()
                _write_json(
                    a.out_json,
                    "unsupported",
                    (time.perf_counter() - t0) * 1000,
                    0.0,
                    [],
                    None,
                    f"torch unavailable: {exc!r}",
                )
                return
        else:
            if a.solver.startswith("scipy"):
                from scipy.optimize import least_squares, minimize  # noqa: F401 (setup import)
            elif a.solver == "ceres_lm":
                import pyceres  # noqa: F401
            if native and a.solver != "symbfitrs":
                model = NativeModel(a.family, a.p, x)
            else:
                import symbfitrs as sf

                expr, params = expr_and_params(a.family, a.p)
                model = sf.compile(expr, variables=["x"], params=params)
            if native:
                warm_up(a.solver, a.family, a.p, a.seed)
        setup_ms = (time.perf_counter() - t0) * 1000.0
        fh.write(f"setup_ms {setup_ms:.3f}\n")
        fh.flush()
        if native and a.solver == "scipy_l_bfgs":
            model._bound = model.full.bind(x, y).prepare()
        elif native and a.solver in ("scipy_lm", "scipy_trf", "ceres_lm"):
            model.bound(x)  # fill the table before the clock, as symbfitrs binds its data
        rec = Recorder(time.perf_counter(), fh)
        n, p, cap = a.n, a.p, float(a.cap_ms)

        def resid(th):
            r = model.predict(x, th) - y
            rec(float(r @ r / n))
            if rec.elapsed_ms() > cap:
                raise FitTimeout
            return r

        def jac(th):
            if rec.elapsed_ms() > cap:
                raise FitTimeout
            return model.jacobian(x, th)

        if a.solver in NATIVE:
            hist_override, elapsed_ms = native_fit(model, y, p0, a.solver, cap, TARGET_STRICT)
            timed_out = elapsed_ms >= cap
        elif a.solver == "symbfitrs":
            res = model.fit_with_history(x, y, p0=p0, budget_ms=cap)
            ht = np.asarray(res.history_ms, float)
            hl = np.asarray(res.history_loss, float)
            shift = (
                max(0.0, rec.elapsed_ms() - float(ht[-1])) if len(ht) else 0.0
            )  # Rust history starts after data prep (pilot convention)
            hist_override = [(float(t + shift), float(v)) for t, v in zip(ht, hl, strict=False)]
            timed_out = res.status == "deadline"
        elif a.solver in ("scipy_lm", "scipy_trf"):
            from scipy.optimize import least_squares

            least_squares(
                resid,
                p0,
                jac=jac,
                method=a.solver.split("_")[1],
                ftol=1e-15,
                xtol=1e-15,
                gtol=1e-15,
                max_nfev=200,
            )
        elif a.solver == "scipy_l_bfgs":
            from scipy.optimize import minimize

            def fg(th):
                if native:  # J'r accumulated in blocks, without forming J
                    mse, grad = model.bound(x).value_and_gradient(th)
                else:
                    r = model.predict(x, th) - y
                    mse, grad = float(r @ r / n), None
                rec(mse)
                if rec.elapsed_ms() > cap:
                    raise FitTimeout
                return 0.5 * mse, model.jacobian(x, th).T @ r / n if grad is None else grad

            minimize(
                fg,
                p0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 1000, "ftol": 0.0, "gtol": 1e-15},
            )
        elif a.solver == "ceres_lm":
            import pyceres

            theta, flag = p0.copy(), {"timeout": False}

            class Cost(pyceres.CostFunction):
                def __init__(self):
                    super().__init__()
                    self.set_num_residuals(n)
                    self.set_parameter_block_sizes([p])

                def Evaluate(self, parameters, residuals, jacobians):  # noqa: N802
                    r = model.predict(x, np.array(parameters[0], float)) - y
                    rec(float(r @ r / n))
                    if not np.all(np.isfinite(r)):
                        return False
                    residuals[:] = r
                    if jacobians is not None and jacobians[0] is not None:
                        jacobians[0][:] = model.jacobian(x, np.array(parameters[0], float)).ravel()
                    if rec.elapsed_ms() > cap:
                        flag["timeout"] = True
                    return True

            o = pyceres.SolverOptions()
            o.linear_solver_type = pyceres.LinearSolverType.DENSE_QR
            o.trust_region_strategy_type = pyceres.TrustRegionStrategyType.LEVENBERG_MARQUARDT
            o.num_threads = 1
            o.function_tolerance = o.gradient_tolerance = o.parameter_tolerance = 1e-15
            o.max_num_iterations = 200
            o.max_solver_time_in_seconds = cap / 1000.0
            prob = pyceres.Problem()
            prob.add_residual_block(Cost(), None, [theta])
            pyceres.solve(o, prob, pyceres.SolverSummary())
            timed_out = flag["timeout"] or rec.elapsed_ms() >= cap
        elif (
            a.solver == "sarah"
        ):  # pilot SARAH: full-grad restart + recursive mini-batch estimator, grads of 0.5*MSE from model.jacobian
            th, lr, batch, rng = p0.copy(), 0.05 * p, 1024, np.random.default_rng(42)

            def grad(th_, idx):
                r = model.predict(x[idx], th_) - y[idx]
                return model.jacobian(x[idx], th_).T @ r / len(idx)

            def full_grad(th_):
                g = np.zeros(p)
                for s in range(0, n, 8192):
                    idx = slice(s, min(n, s + 8192))
                    g += model.jacobian(x[idx], th_).T @ (model.predict(x[idx], th_) - y[idx])
                return g / n

            rec(_mse_np(np, a.family, x, y, th))
            while not timed_out:
                v = full_grad(th)
                old = th.copy()
                th = th - lr * v
                for _ in range(max(1, n // batch)):
                    idx = rng.integers(0, n, size=min(batch, n))
                    v = v + grad(th, idx) - grad(old, idx)
                    old = th.copy()
                    th = th - lr * v
                    if rec.elapsed_ms() > cap:
                        timed_out = True
                        break
                mse = _mse_np(np, a.family, x, y, th)
                rec(mse)
                if mse <= TARGET_STRICT or timed_out:
                    break
        elif (
            a.solver == "torch_adam"
        ):  # mini-batch Adam; autograd through a hand-written torch translation of the family
            xt, yt, kvec, kk = (
                torch.tensor(x, dtype=torch.float64),
                torch.tensor(y, dtype=torch.float64),
                torch.arange(p, dtype=torch.float64),
                p // 2,
            )

            def torch_pred(xb, th):
                return (
                    torch.exp(-xb.unsqueeze(1) * th[kk : 2 * kk].unsqueeze(0)) @ th[:kk]
                    + (th[2 * kk] if p % 2 else 0.0)
                    if a.family == "exp_mixture"
                    else torch.tanh(
                        torch.cos(math.pi * xb.unsqueeze(1) * kvec.unsqueeze(0)) @ th / math.sqrt(p)
                    )
                )

            th = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([th], lr=1e-3)
            rng = np.random.default_rng(42)
            rec(_mse_np(np, a.family, x, y, th.detach().numpy()))
            while not timed_out:
                perm = rng.permutation(n)
                for s in range(0, n, 1024):
                    idx = perm[s : s + 1024]
                    opt.zero_grad()
                    loss = torch.mean((torch_pred(xt[idx], th) - yt[idx]) ** 2)
                    loss.backward()
                    opt.step()
                    if rec.elapsed_ms() > cap:
                        timed_out = True
                        break
                mse = _mse_np(np, a.family, x, y, th.detach().numpy())
                rec(mse)
                if mse <= TARGET_STRICT or timed_out:
                    break
        if a.solver not in NATIVE:
            elapsed_ms = rec.elapsed_ms()
    except FitTimeout:
        timed_out = True
        elapsed_ms = rec.elapsed_ms() if rec else 0.0
    except Exception as exc:  # noqa: BLE001 - recorded as error/unsupported with message
        outcome = (
            "unsupported" if a.solver == "torch_adam" and isinstance(exc, ImportError) else "error"
        )
        msg = repr(exc)
        elapsed_ms = rec.elapsed_ms() if rec else 0.0
    finally:
        if rec is not None and elapsed_ms == 0.0:
            elapsed_ms = rec.elapsed_ms()
        with contextlib.suppress(Exception):
            fh.close()
    hist = hist_override if hist_override is not None else (rec.hist if rec else [])
    _write_json(
        a.out_json,
        "timeout" if timed_out else outcome,
        setup_ms,
        elapsed_ms,
        hist,
        min((v for _, v in hist), default=None),
        msg,
    )


def _descendant_pids(root):
    kids = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return kids
    for name in names:
        if name.isdigit():
            try:
                for line in open(f"/proc/{name}/status"):  # noqa: SIM115 (handle outlives this scope)
                    if line.startswith("PPid:") and int(line.split()[1]) == root:
                        kids.append(int(name))
                        break
            except (OSError, ValueError, IndexError):
                continue
    return kids


def _kill_hung(
    proc, wrapped
):  # kill the worker python, not /usr/bin/time, so peak RSS still prints
    for t in (_descendant_pids(proc.pid) if wrapped else [proc.pid]) or [proc.pid]:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(t, signal.SIGKILL)
    try:
        return proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        return proc.communicate()


def run_one(family, p, n, seed, solver, cap_ms, deriv="model"):
    wrapped = os.path.exists("/usr/bin/time")
    fdj, jp = tempfile.mkstemp(suffix=".json")
    os.close(fdj)
    fdh, hp = tempfile.mkstemp(suffix=".hist")
    os.close(fdh)
    cmd = [
        sys.executable,
        "-m",
        "bench.competitive.experiments.r3_large_n",
        "--worker",
        "--family",
        family,
        "--p",
        str(p),
        "--n",
        str(n),
        "--seed",
        str(seed),
        "--solver",
        solver,
        "--cap-ms",
        str(cap_ms),
        "--deriv",
        deriv,
        "--out-json",
        jp,
        "--hist",
        hp,
    ]
    if wrapped:
        cmd = ["/usr/bin/time", "-f", "peak_rss_kib=%M"] + cmd
    wall0, timed_out, err = time.perf_counter(), False, ""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        _o, err = proc.communicate(timeout=cap_ms / 1000.0 + PARENT_GRACE_S)
    except subprocess.TimeoutExpired:
        timed_out = True
        _o, err = _kill_hung(proc, wrapped)
    wall_ms = (time.perf_counter() - wall0) * 1000.0
    err = err or ""
    hist, setup_ms, elapsed_ms, outcome, msg, rss_self = [], None, None, None, "", None
    if os.path.exists(jp) and os.path.getsize(jp) > 0:
        try:
            d = json.load(open(jp))  # noqa: SIM115 (handle outlives this scope)
            hist = [tuple(v) for v in d.get("history", [])]
            setup_ms, elapsed_ms, outcome, msg, rss_self = (
                d.get("setup_ms"),
                d.get("elapsed_ms"),
                d.get("outcome"),
                d.get("message", ""),
                d.get("rss_mib_self"),
            )
        except (json.JSONDecodeError, OSError) as exc:
            msg = f"unreadable worker json: {exc!r}"
    if not hist and os.path.exists(hp):  # salvage evaluations recorded before a hard kill
        for line in open(hp):  # noqa: SIM115 (handle outlives this scope)
            q = line.split()
            try:
                setup_ms = float(q[1]) if q and q[0] == "setup_ms" else setup_ms
                hist.append((float(q[0]), float(q[1]))) if q and q[0] != "setup_ms" and len(
                    q
                ) == 2 else None
            except (ValueError, IndexError):
                continue
    if timed_out:
        outcome = "timeout"
    elif outcome is None:
        outcome, msg = (
            "error",
            msg or f"worker exit={proc.returncode} stderr-tail={err.strip()[-500:]!r}",
        )
    m = re.search(r"peak_rss_kib=(\d+)", err)
    rss_mib = int(m.group(1)) / 1024.0 if m else rss_self
    for path in (jp, hp):
        with contextlib.suppress(OSError):
            os.unlink(path)
    row = {
        "suite": SUITE,
        "dataset": SUITE,
        "model": family,
        "problem": f"{family}/p{p}/m{n}/s{seed}",
        "start": "near",
        "p": p,
        "m": n,
        "solver": solver,
        "outcome": outcome,
        "ttt_loose": first_hit(hist, TARGET_LOOSE, cap_ms),
        "ttt_strict": first_hit(hist, TARGET_STRICT, cap_ms),
        "rss_mib": rss_mib,
        "setup_ms": setup_ms,
    }
    return row, {"wall_ms": wall_ms, "elapsed_ms": elapsed_ms, "message": msg}


def _versions():
    import importlib.metadata as md

    def ver(n):
        try:
            return md.version(n)
        except Exception:
            return "not installed"

    return {k: ver(k) for k in ("numpy", "scipy", "symbfitrs", "pyceres", "torch")} | {
        "python": sys.version.split()[0]
    }


def _lscpu():
    info = {}
    try:
        for line in subprocess.run(
            ["lscpu"], capture_output=True, text=True, timeout=10
        ).stdout.splitlines():
            for key in ("Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket"):
                if line.startswith(key + ":"):
                    info[key] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    return info


def _solvers_meta(cap_ms):
    return {
        "symbfitrs": {
            "label": "symbfitrs",
            "interface": "Model.fit_with_history on compiled expression (analytic derivatives, VarPro auto-detected)",
            "settings": f"budget_ms={cap_ms}, p0=near; history shifted by (elapsed-last history time)",
        },
        "scipy_lm": {
            "label": "SciPy LM",
            "interface": "least_squares(method='lm'); jac from compiled model.jacobian",
            "settings": "ftol=xtol=gtol=1e-15, max_nfev=200",
        },
        "scipy_trf": {
            "label": "SciPy TRF",
            "interface": "least_squares(method='trf'); jac from compiled model.jacobian",
            "settings": "ftol=xtol=gtol=1e-15, max_nfev=200",
        },
        "scipy_l_bfgs": {
            "label": "SciPy L-BFGS-B",
            "interface": "minimize(method='L-BFGS-B', jac=True); gradient J^T r/n from compiled model.jacobian",
            "settings": "objective 0.5*MSE, maxiter=1000, ftol=0.0, gtol=1e-15",
        },
        "ceres_lm": {
            "label": "Ceres LM (pyceres)",
            "interface": "pyceres CostFunction; residuals/jacobian from compiled symbfitrs model",
            "settings": "DENSE_QR LM, num_threads=1, tolerances 1e-15, max iterations 200, max_solver_time=cap",
        },
        "torch_adam": {
            "label": "PyTorch Adam",
            "interface": "torch.optim.Adam, autograd on hand-written torch translation of each family (exp(-x*b)@a; tanh(cos(pi*x*k)@theta/sqrt(p))); mini-batches of the full data",
            "settings": "float64, lr=1e-3 (other defaults), batch 1024, shuffled epochs rng 42, full MSE per epoch, 1 thread",
        },
        "sarah": {
            "label": "SARAH (mini-batch)",
            "interface": "pilot SARAH (docs/competitive/evidence/pilot-0.3.4/scale_pilot.py): full-grad restart + recursive estimator; batch/full gradients of 0.5*MSE from compiled model.jacobian (full grad chunked)",
            "settings": "lr=0.05*p, batch 1024 (pilot: 128 at n=4p), rng 42, full MSE per epoch",
        },
    }


def _native_meta(cap_ms):
    """Settings under --deriv native; the derivative source replaces the compiled model."""
    meta = _solvers_meta(cap_ms)
    kernel = "residual and Jacobian from SymPy + gcc (native_kernel), no symbfitrs code"
    for name, m in meta.items():
        if name not in ("symbfitrs", "torch_adam"):
            m["interface"] = m["interface"].replace("compiled model.jacobian", "the native kernel")
            m["interface"] += f"; {kernel}"
    qr = "tolerances 1e-15, max 1000 iterations, 1 thread"
    meta["ceres_rs_tight"] = {"label": "Ceres C++ DENSE_QR", "interface": kernel, "settings": qr}
    meta["ceres_rs_chol"] = {
        "label": "Ceres C++ DENSE_NORMAL_CHOLESKY",
        "interface": kernel,
        "settings": qr,
    }
    meta["minpack_rs"] = {
        "label": "MINPACK lmder (levenberg-marquardt crate)",
        "interface": kernel,
        "settings": "crate defaults",
    }
    return meta


def estimate_full_run(records, quick, cap_ms):
    if not quick:
        return sum(r["wall_ms"] for r in records), "measured total wall time of this full run"
    from statistics import median

    overhead = {
        s: (
            median(
                [
                    max(0.0, r["wall_ms"] - (r["elapsed_ms"] or 0.0))
                    for r in records
                    if r["solver"] == s
                ]
                or [1000.0]
            )
        )
        for s in SOLVERS
    }
    base = {}
    for r in records:
        k = (r["solver"], r["family"])
        if k not in base or (r["n"], r["wall_ms"]) > (base[k]["n"], base[k]["wall_ms"]):
            base[k] = r
    total = 0.0
    for fam, p, n, s in [
        (f, p, n, s)
        for f in FAMILIES
        for p in FULL_P
        for n in FULL_N
        for _seed in FULL_SEEDS
        for s in SOLVERS
    ]:
        if s in DENSE and p * n * 8 > JAC_SKIP_BYTES:
            continue
        b = base.get((s, fam))
        pred = (
            float(cap_ms)
            if b is None
            else min(
                (b["elapsed_ms"] or float(cap_ms)) * (n / b["n"]) * (p / b["p"]), float(cap_ms)
            )
        )
        total += pred + overhead[s]
    return (
        total,
        "full grid sum of min(cap, largest-smoke-n elapsed scaled by (n/n_smoke)*(p/p_smoke)) + per-solver median (wall-elapsed) overhead",
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--grid", choices=["full", "gaps"], default="full")
    ap.add_argument("--deriv", choices=["model", "native"], default="model")
    ap.add_argument("--only-p", type=int, help="run one parameter count")
    for f, t in [
        ("--family", str),
        ("--p", int),
        ("--n", int),
        ("--seed", int),
        ("--solver", str),
        ("--cap-ms", int),
        ("--out-json", str),
        ("--hist", str),
    ]:
        ap.add_argument(f, type=t)
    a = ap.parse_args(argv)
    if a.worker:
        worker(a)
        return 0
    if not a.out:
        ap.error("--out is required (or internal --worker)")
    os.makedirs(a.out, exist_ok=True)
    quick = a.quick
    cap_ms = CAP_QUICK_MS if quick else CAP_FULL_MS
    ps, ns, seeds = (QUICK_P, QUICK_N, QUICK_SEEDS) if quick else (FULL_P, FULL_N, FULL_SEEDS)
    if a.grid == "gaps":  # n:p 4-16 at both p, which the decade grid skips
        ps, ns, seeds = FULL_P, [50, 300], FULL_SEEDS
    if a.only_p:
        ps = [a.only_p]
    solvers = SOLVERS
    if a.deriv == "native":
        from bench.competitive.experiments import native_kernel as nk

        solvers = NATIVE_RUN
        os.environ.setdefault("NATIVE_KERNEL_DIR", tempfile.mkdtemp(prefix="kernels-"))
        nk.rivals()  # build once, outside any fit
    skipped, errors, records, rows = [], [], [], []
    t_all = time.perf_counter()
    with open(os.path.join(a.out, "cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for fam, p, n, seed, solver in [
            (f, p, n, s, v)
            for f in FAMILIES
            for p in ps
            for n in ns
            for s in seeds
            for v in solvers
        ]:
            if solver in DENSE and p * n * 8 > JAC_SKIP_BYTES:
                skipped.append(
                    {
                        "solver": solver,
                        "family": fam,
                        "p": p,
                        "n": n,
                        "seed": seed,
                        "reason": f"dense Jacobian {p * n * 8} bytes > 4 GiB",
                    }
                )
                continue
            row, extra = run_one(fam, p, n, seed, solver, cap_ms, a.deriv)
            rows.append(row)
            records.append(
                {
                    "solver": solver,
                    "family": fam,
                    "p": p,
                    "n": n,
                    "wall_ms": extra["wall_ms"],
                    "elapsed_ms": extra["elapsed_ms"],
                }
            )
            if extra["message"]:
                errors.append(
                    {
                        "problem": row["problem"],
                        "solver": solver,
                        "outcome": row["outcome"],
                        "message": extra["message"],
                    }
                )
            w.writerow(
                {
                    k: (
                        ""
                        if row[k] is None
                        else f"{row[k]:.3f}"
                        if k in ("ttt_loose", "ttt_strict", "setup_ms")
                        else f"{row[k]:.2f}"
                        if k == "rss_mib"
                        else row[k]
                    )
                    for k in COLUMNS
                }
            )
            fh.flush()
    total_wall = (time.perf_counter() - t_all) * 1000.0
    est_ms, est_method = estimate_full_run(records, quick, CAP_FULL_MS)
    meta = {
        "experiment": SUITE,
        "issue": "291 (docs/competitive/methodology.md experiment R3)",
        "hypothesis": "For p in {4,32}, symbfitrs time-to-target grows <=1.2x per doubling of n up to n=1e7 and RSS stays within 2x of the data footprint.",
        "command": f"uv run --no-sync python -m bench.competitive.experiments.r3_large_n --out {a.out}"
        + (" --quick" if quick else "")
        + (f" --deriv {a.deriv}" if a.deriv != "model" else "")
        + (f" --only-p {a.only_p}" if a.only_p else ""),
        "targets": {
            "loose": TARGET_LOOSE,
            "strict": TARGET_STRICT,
            "kind": "absolute MSE (noise-free, reference loss 0)",
        },
        "cap_ms_this_run": cap_ms,
        "cap_full_ms": CAP_FULL_MS,
        "hit_window_grace_ms": HIT_GRACE_MS,
        "parent_timeout": f"cap + {PARENT_GRACE_S}s, then worker python is killed (wrapper survives for peak RSS)",
        "seeds": seeds,
        "grid": {
            "families": FAMILIES,
            "p": ps,
            "n": ns,
            "seeds": seeds,
            "start": "near",
            "x": "[0,1]",
            "noise": "none; same truth/start for all n at given (family,p,seed)",
        },
        "full_grid": {
            "p": FULL_P,
            "n": FULL_N,
            "seeds": FULL_SEEDS,
            "families": FAMILIES,
            "solvers": solvers,
        },
        "derivatives": a.deriv,
        "solvers": (_native_meta if a.deriv == "native" else _solvers_meta)(cap_ms),
        "versions": _versions(),
        "lscpu": _lscpu(),
        "data_footprint_bytes_per_n": {
            str(n): {"x": n * 8, "y": n * 8, "total": n * 16} for n in FULL_N
        },
        "dense_jacobian_skip_rule": f"omit (no row) dense solvers {sorted(DENSE)} whose Jacobian p*n*8 exceeds 4 GiB ({JAC_SKIP_BYTES} B)",
        "skipped_combinations": skipped,
        "errors_and_unsupported": errors,
        "notes": [
            "setup_ms excludes fit timing (data gen, compile, library imports); subprocess wall (incl. import) feeds only the full-run estimate",
            "symbfitrs history shifted by (elapsed - last history time) as in the pilot",
            "torch_adam/sarah record full-data MSE at epoch ends; other solvers record every objective evaluation",
            "cases.csv rows are flushed per fit so an interrupted run keeps completed rows",
        ],
        "n_rows_written": len(rows),
        "measured_wall_ms_this_run": total_wall,
        "estimated_full_run_wall_ms": est_ms,
        "estimated_full_run_method": est_method,
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2)  # noqa: SIM115 (handle outlives this scope)
    print(f"{'solver':<14} {'outcomes':<48} {'strict hits':>11} {'median strict ms':>17}")
    for s in solvers:
        rs = [r for r in rows if r["solver"] == s]
        counts = {}
        for r in rs:
            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
        hits = sorted(r["ttt_strict"] for r in rs if r["ttt_strict"] is not None)
        print(
            f"{s:<14} {str(counts):<48} {len(hits):>11} {(f'{hits[len(hits) // 2]:.1f}' if hits else '-'):>17}"
        )
    print(
        f"rows={len(rows)} skipped={len(skipped)} wall={total_wall / 1000:.1f}s estimated_full_wall={est_ms / 1000:.0f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
