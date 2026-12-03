"""Empirical Bayes benchmark: many curves that share one equation, fitted one by one or jointly.

  uv run python -m bench.eb run [--quick]     # results/eb/records.jsonl and summary.md
  uv run python -m bench.eb figure            # docs/benchmark-eb-{light,dark}.png

The other suites ask how fast a solver reaches the least-squares optimum of one curve. Here the
question is accuracy: when each curve is short or noisy, how close do the fitted curves come to
the truth? Two suites:

* ``synthetic``: three equations (exponential decay, Gaussian peak, logistic), each curve's
  parameters drawn from a correlated Gaussian population, 6 to 50 points per curve, noise
  known to the scorer only. Scored on the error of the fitted function on a dense grid (in units
  of the noise variance) and on the parameter error (in units of the population spread).
Positive scale parameters (peak widths) are fitted on a log scale, as usual with Gaussian
population priors: a width that enters squared is otherwise sign-symmetric.

* ``stringer_all`` (``--suites stringer_all``): all ten candidate equations of the Stringer
  suite, written as that suite writes them, on 150 cells and 12 to 400 training trials.
* ``stringer``: 300 V1 cells of Stringer et al. (2019), each fitted with a two-peak orientation
  tuning curve (angles aligned to a peak estimated from the training trials) on 12 to 400
  randomly drawn trials, scored on the mean squared error on held-out trials, relative to the
  same cell's fit on all training trials.

Methods, every fit from the same start:

* ``independent``          symbfitrs, one fit per curve (LM + variable projection);
* ``scipy_independent``    ``scipy.optimize.curve_fit`` (MINPACK LM), one fit per curve;
* ``pooled``               one parameter vector for all curves (symbfitrs on the stacked data);
* ``two_stage``            classic two-stage empirical Bayes: the independent estimates and
                           their standard errors σ²(JᵀJ)⁻¹ are shrunk to a normal population
                           estimated from them (normal-normal EM), without refitting;
* ``empirical_bayes``      ``symbfitrs.empirical_bayes`` (Laplace EM with MAP refits);
* ``empirical_bayes_pooled``  the same with ``init="pooled"``: prior, starts and noise levels
                           from one fit to all curves together instead of the independent fits;
* ``oracle``               (synthetic only) MAP fits under the true population prior and the
                           true noise: what any empirical Bayes method could at best reach.

Each setting is repeated over ``SEEDS`` independent draws; the reports give the median over
curves and the spread over repeats.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import symbfitrs as sf

OUT = Path("results/eb")
SEEDS = (0, 1, 2)
BUDGET_MS = 20.0
METHODS = (
    "independent",
    "scipy_independent",
    "pooled",
    "two_stage",
    "empirical_bayes",
    "empirical_bayes_pooled",
    "oracle",
)


# ---- synthetic populations ---------------------------------------------------------------


@dataclass(frozen=True)
class Population:
    name: str
    expr: str
    mean: dict[str, float]
    sd: dict[str, float]
    corr: float  # correlation between consecutive parameters (in `mean` order)
    x: tuple[float, float]
    noise: float
    start: dict[str, float]  # a generic first guess, the same for every curve and method


POPULATIONS = (
    Population("exp_decay", "a*exp(-k*x) + c", {"a": 2.0, "k": 0.8, "c": 0.5},
               {"a": 0.4, "k": 0.2, "c": 0.15}, 0.4, (0.0, 4.0), 0.15,
               {"a": 1.0, "k": 1.0, "c": 0.0}),
    # the width on a log scale: with w itself, w and -w give the same curve and a Gaussian
    # population prior over both signs pulls the width to zero (tall spikes between points)
    Population("gaussian_peak", "h*exp(-((x - mu)*exp(-lw))^2) + c",
               {"h": 3.0, "mu": 5.0, "lw": 0.18, "c": 0.5},
               {"h": 0.6, "mu": 0.5, "lw": 0.2, "c": 0.2},
               0.3, (0.0, 10.0), 0.4, {"h": 2.0, "mu": 4.5, "lw": 0.0, "c": 0.0}),
    Population("logistic", "L/(1 + exp(-k*(x - x0))) + c",
               {"L": 4.0, "k": 1.5, "x0": 3.0, "c": 0.3}, {"L": 0.7, "k": 0.4, "x0": 0.6, "c": 0.2},
               -0.3, (0.0, 6.0), 0.35, {"L": 3.0, "k": 1.0, "x0": 3.0, "c": 0.0}),
)  # fmt: skip
N_POINTS = (6, 10, 20, 50)
N_CURVES = 200
GRID = 200  # dense x grid for the function error


def covariance(pop: Population, model: sf.Model) -> tuple[np.ndarray, np.ndarray]:
    names = model.params
    mean = np.array([pop.mean[n] for n in names])
    sd = np.array([pop.sd[n] for n in names])
    order = [list(pop.mean).index(n) for n in names]
    p = len(names)
    corr = np.eye(p)
    for i in range(p):
        for j in range(p):
            if abs(order[i] - order[j]) == 1:
                corr[i, j] = pop.corr
    return mean, np.outer(sd, sd) * corr


# ---- methods -----------------------------------------------------------------------------


def rows(results, p: int) -> np.ndarray:
    """Parameters per curve; a failed fit (no parameters) is a NaN row, scored as infinite error."""
    return np.array([r.params if r.params.shape == (p,) else np.full(p, np.nan) for r in results])


def fit_independent(model, curves, start, pool):
    jobs = [(model, x, y, start) for x, y in curves]
    return rows(pool.fit_many(jobs, budget_ms=BUDGET_MS, progress=False), len(model.params))


def fit_scipy(model, curves, start):
    from scipy.optimize import curve_fit

    out = []
    for x, y in curves:
        try:
            p, _ = curve_fit(lambda xx, *th: model.predict(xx, th), x, y, p0=start, maxfev=2000)
        except (RuntimeError, ValueError):
            p = start
        out.append(p)
    return np.array(out, dtype=float)


def fit_pooled(model, curves, start):
    x = np.concatenate([c[0] for c in curves])
    y = np.concatenate([c[1] for c in curves])
    p = model.fit(x, y, p0=start, budget_ms=10 * BUDGET_MS).params
    return np.tile(p, (len(curves), 1))


def fit_two_stage(model, curves, theta, max_iter=500, tol=1e-8):
    """Normal-normal EM on the independent estimates with their asymptotic covariances."""
    n, p = theta.shape
    covs = np.empty((n, p, p))
    for i, (x, y) in enumerate(curves):
        covs[i] = np.nan  # no usable standard errors: the curve takes the population estimate
        with np.errstate(all="ignore"):
            jac = model.jacobian(x, theta[i])
            r = model.predict(x, theta[i]) - y
        if not (np.all(np.isfinite(jac)) and np.all(np.isfinite(r))):
            continue
        s2 = float(r @ r) / max(len(y) - p, 1)
        with contextlib.suppress(np.linalg.LinAlgError):
            covs[i] = s2 * np.linalg.pinv(jac.T @ jac) + 1e-12 * np.eye(p)
    good = np.all(np.isfinite(theta), axis=1) & np.all(np.isfinite(covs), axis=(1, 2))
    mu = np.median(theta[good], axis=0)
    sig = np.cov(theta[good], rowvar=False) + 1e-9 * np.eye(p)
    post = theta.copy()
    for _ in range(max_iter):
        prec = np.linalg.pinv(sig)
        vs = np.empty((n, p, p))
        for i in range(n):
            if not good[i]:
                post[i], vs[i] = mu, sig
                continue
            ci = np.linalg.pinv(covs[i])  # a rank-deficient fit carries no information there
            vs[i] = np.linalg.pinv(prec + ci)
            post[i] = vs[i] @ (prec @ mu + ci @ theta[i])
        new_mu = post[good].mean(axis=0)
        d = post[good] - new_mu
        new_sig = (d.T @ d + vs[good].sum(axis=0)) / good.sum() + 1e-9 * np.eye(p)
        done = np.linalg.norm(new_mu - mu) + np.linalg.norm(new_sig - sig) < tol * (
            1 + np.linalg.norm(sig)
        )
        mu, sig = new_mu, new_sig
        if done:
            break
    return post


def fit_eb(model, curves, start, pool_threads, init="independent"):
    eb = sf.empirical_bayes(
        model, curves, p0=start, budget_ms=BUDGET_MS, threads=pool_threads, max_iter=50,
        init=init,
    )  # fmt: skip
    return eb.params


def fit_oracle(model, curves, start, prior, noise, pool):
    jobs = [(model, x, y, start, np.full(len(y), 1.0 / noise)) for x, y in curves]
    res = pool.fit_many(jobs, budget_ms=BUDGET_MS, progress=False, prior=prior)
    return rows(res, len(model.params))


def run_methods(model, curves, start, threads, prior=None, noise=None) -> dict:
    pool = sf.Pool(threads)
    out, times = {}, {}

    def timed(name, fn):
        t = time.perf_counter()
        out[name] = fn()
        times[name] = time.perf_counter() - t

    timed("independent", lambda: fit_independent(model, curves, start, pool))
    timed("scipy_independent", lambda: fit_scipy(model, curves, start))
    timed("pooled", lambda: fit_pooled(model, curves, start))
    t_ind = times["independent"]
    timed("two_stage", lambda: fit_two_stage(model, curves, out["independent"]))
    times["two_stage"] += t_ind  # it needs the independent fits first
    timed("empirical_bayes", lambda: fit_eb(model, curves, start, threads))
    timed("empirical_bayes_pooled", lambda: fit_eb(model, curves, start, threads, "pooled"))
    if prior is not None:
        timed("oracle", lambda: fit_oracle(model, curves, start, prior, noise, pool))
    return out, times


# ---- suites ------------------------------------------------------------------------------


def synthetic(quick: bool, threads: int, skip=frozenset()):
    for pop in POPULATIONS[:1] if quick else POPULATIONS:
        model = sf.compile(pop.expr)
        mean, cov = covariance(pop, model)
        sd = np.sqrt(np.diag(cov))
        start = np.array([pop.start[n] for n in model.params])
        xg = np.linspace(*pop.x, GRID)
        for npts in N_POINTS[:2] if quick else N_POINTS:
            for seed in SEEDS[:1] if quick else SEEDS:
                if ("synthetic", pop.name, npts, seed) in skip:
                    continue
                rng = np.random.default_rng([seed, npts, len(pop.name)])
                n = 60 if quick else N_CURVES
                truth = rng.multivariate_normal(mean, cov, n)
                x = np.linspace(*pop.x, npts)
                curves = [(x, model.predict(x, t) + pop.noise * rng.standard_normal(npts))
                          for t in truth]  # fmt: skip
                fits, times = run_methods(model, curves, start, threads, (mean, cov), pop.noise)
                f_true = np.array([model.predict(xg, t) for t in truth])
                for method, est in fits.items():
                    with np.errstate(all="ignore"):
                        f_hat = np.array([model.predict(xg, t) for t in est])
                        func = np.mean((f_hat - f_true) ** 2, axis=1) / pop.noise**2
                        par = np.sqrt(np.mean(((est - truth) / sd) ** 2, axis=1))
                    func = np.where(np.isfinite(func), func, np.inf)
                    par = np.where(np.isfinite(par), par, np.inf)
                    yield {
                        "suite": "synthetic", "setting": pop.name, "n": npts, "seed": seed,
                        "method": method, "n_curves": n, "time_s": times[method],
                        "func_median": float(np.median(func)), "func_mean": float(np.mean(func)),
                        "func_p90": float(np.quantile(func, 0.9)),
                        "param_median": float(np.median(par)),
                        "param_mean": float(np.mean(par)),
                    }  # fmt: skip


# width on a log scale (ls = log s), for the same reason as the synthetic Gaussian peak
STRINGER_EXPR = (
    "b + a1*exp(-0.5*(wrap(t - m)*exp(-ls))^2) + a2*exp(-0.5*(wrap(t - m - pi)*exp(-ls))^2)"
)
STRINGER_TRAIN = (12, 25, 50, 100, 200, 400)
STRINGER_CELLS = 300
# every candidate equation of the Stringer suite, as that suite defines them (raw widths)
STRINGER_ALL_TRAIN = (12, 25, 50, 100, 400)
STRINGER_ALL_CELLS = 150


def stringer_model(equation: str | None):
    """(model, start builder) for the log-width double Gaussian (None) or a suite equation."""
    from .suites.stringer2019 import EQUATIONS, Peaks, initial_params, symbolic

    if equation is None:
        model = sf.compile(STRINGER_EXPR, variables=["t"])

        def start(pk):
            v = {"b": pk.b, "a1": pk.a1, "a2": pk.a2, "m": 0.0, "ls": np.log(0.5)}
            return np.array([v[n] for n in model.params])

        return model, start
    from .fitter.export import to_expr

    names = EQUATIONS[equation][0]
    model = sf.compile(to_expr(symbolic(equation)[0]), variables=["theta"], params=names)

    def start(pk):  # the suite's own neutral start, at the aligned peak (angle 0)
        return initial_params(equation, Peaks(b=pk.b, a1=pk.a1, a2=pk.a2, m=0.0))

    return model, start


def stringer(
    quick: bool,
    threads: int,
    skip=frozenset(),
    path=Path("data/external/stringer2019/gratings.npz"),
    equation: str | None = None,
):
    from .suites.stringer2019 import estimate_peaks

    suite = "stringer" if equation is None else "stringer_all"
    setting = "double_gaussian" if equation is None else equation

    if not path.exists():
        print(f"skipping stringer: {path} missing (uv run python -m bench.fetch stringer2019)")
        return
    d = np.load(path)
    x_all, y_all = d["x"], d["y"]
    model, make_start = stringer_model(equation)
    n_cells = 60 if quick else (STRINGER_CELLS if equation is None else STRINGER_ALL_CELLS)
    rng0 = np.random.default_rng(2019)
    cells = np.sort(rng0.choice(len(y_all), n_cells, replace=False))
    # a fixed split per cell: half the trials are the test set, the other half the training pool
    split = {c: rng0.permutation(x_all.shape[1]) for c in cells}
    half = x_all.shape[1] // 2

    def wrap(a):
        return np.mod(a + np.pi, 2 * np.pi) - np.pi

    train = STRINGER_TRAIN if equation is None else STRINGER_ALL_TRAIN
    for n_train in train[:2] if quick else train:
        for seed in SEEDS[:1] if quick else SEEDS:
            if (suite, setting, n_train, seed) in skip:
                continue
            rng = np.random.default_rng([seed, n_train])
            curves, tests, full, starts = [], [], [], []
            for c in cells:
                pool_idx, test_idx = split[c][half:], split[c][:half]
                tr = rng.choice(pool_idx, n_train, replace=False)
                pk = estimate_peaks(x_all[c, tr], y_all[c, tr])
                # align: angle relative to the training peak, so that m is a small offset
                align = lambda idx, pk=pk, c=c: wrap(x_all[c, idx] - pk.m)  # noqa: E731
                curves.append((align(tr), y_all[c, tr]))
                tests.append((align(test_idx), y_all[c, test_idx]))
                full.append((align(pool_idx), y_all[c, pool_idx]))
                starts.append(make_start(pk))
            start = np.median(starts, axis=0)  # one generic start, as in the synthetic suite
            fits, times = run_methods(model, curves, start, threads)
            pool = sf.Pool(threads)
            ref = fit_independent(model, full, start, pool)  # all training trials: the ceiling

            def test_mse(est, tests=tests):
                out = []
                for th, (xt, yt) in zip(est, tests, strict=True):
                    if not np.all(np.isfinite(th)):
                        out.append(np.inf)
                        continue
                    with np.errstate(all="ignore"):
                        e = np.mean((model.predict(xt, th) - yt) ** 2)
                    out.append(e if np.isfinite(e) else np.inf)
                return np.array(out)

            base = test_mse(ref)
            for method, est in fits.items():
                heldout = test_mse(est)
                rel = heldout / base
                yield {
                    "suite": suite, "setting": setting, "n": n_train,
                    "seed": seed, "method": method, "n_curves": len(cells),
                    "time_s": times[method], "func_median": float(np.median(rel)),
                    "func_mean": float(np.mean(rel)), "func_p90": float(np.quantile(rel, 0.9)),
                    "heldout_mse_median": float(np.median(heldout)),
                    "param_median": None, "param_mean": None,
                }  # fmt: skip


# ---- report and figure -------------------------------------------------------------------


def load(path: Path = OUT / "records.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summary(recs: list[dict]) -> str:
    lines = ["# Empirical Bayes benchmark", "",
             "Median over curves, then mean over repeats (min–max over repeats in brackets).", ""]  # fmt: skip
    for suite, metric, label in (
        ("synthetic", "func_median", "function error / σ² (median over curves)"),
        ("synthetic", "param_median", "parameter error / population sd (median over curves)"),
        ("stringer", "func_median", "held-out MSE / held-out MSE of the all-trials fit (median)"),
        (
            "stringer_all",
            "func_median",
            "every Stringer equation (raw widths): held-out MSE / all-trials fit (median)",
        ),
    ):
        rs = [r for r in recs if r["suite"] == suite]
        if not rs:
            continue
        lines += [f"## {suite}: {label}", ""]
        methods = [m for m in METHODS if any(r["method"] == m for r in rs)]
        keys = sorted({(r["setting"], r["n"]) for r in rs})
        lines.append("| setting | n | " + " | ".join(methods) + " |")
        lines.append("|:--|--:|" + "--:|" * len(methods))
        for setting, n in keys:
            cells = []
            for m in methods:
                v = [
                    r[metric] for r in rs if (r["setting"], r["n"], r["method"]) == (setting, n, m)
                ]
                v = [x for x in v if x is not None]
                cells.append("" if not v else f"{np.mean(v):.3g} [{min(v):.3g}–{max(v):.3g}]")
            lines.append(f"| {setting} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    rs = [r for r in recs if r["suite"] == "synthetic"]
    if rs:
        lines += ["## time per setting (s, mean over repeats)", "",
                  "| method | " + " | ".join(str(n) for n in N_POINTS) + " |", "|:--|" + "--:|" * len(N_POINTS)]  # fmt: skip
        for m in METHODS:
            row = [np.mean([r["time_s"] for r in rs if r["method"] == m and r["n"] == n] or [np.nan])
                   for n in N_POINTS]  # fmt: skip
            lines.append(f"| {m} | " + " | ".join(f"{t:.2f}" for t in row) + " |")
    return "\n".join(lines) + "\n"


LABELS = {
    "independent": "symbfitrs, one fit per curve",
    "scipy_independent": "SciPy curve_fit, one fit per curve",
    "pooled": "one fit for all curves",
    "two_stage": "two-stage EB (shrink estimates)",
    "empirical_bayes": "symbfitrs empirical_bayes",
    "empirical_bayes_pooled": "symbfitrs empirical_bayes, init=pooled",
    "oracle": "true prior (upper bound)",
}
STYLE = {  # colour slot, dash
    "independent": (0, (0, (4, 2))), "scipy_independent": (1, (0, (4, 2))), "pooled": (7, ":"),
    "two_stage": (2, "-"), "empirical_bayes": (0, "-"), "empirical_bayes_pooled": (3, "-"),
    "oracle": (7, "-"),
}  # fmt: skip


def figure(recs: list[dict], out: Path = Path("docs")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .figure import THEMES

    panels = [("synthetic", p.name) for p in POPULATIONS] + [("stringer", "double_gaussian")]
    panels = [pn for pn in panels if any((r["suite"], r["setting"]) == pn for r in recs)]
    titles = {"exp_decay": "Exponential decay (3 params)", "gaussian_peak": "Gaussian peak (4)",
              "logistic": "Logistic (4)", "double_gaussian": "Stringer 2019 V1 cells (5)"}  # fmt: skip
    for mode, theme in THEMES.items():
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.9), squeeze=False)
        fig.patch.set_facecolor(theme["surface"])
        for ax, (suite, setting) in zip(axes[0], panels, strict=True):
            ax.set_facecolor(theme["surface"])
            rs = [r for r in recs if (r["suite"], r["setting"]) == (suite, setting)]
            ns = sorted({r["n"] for r in rs})
            for m in METHODS:
                v = [[r["func_median"] for r in rs if r["method"] == m and r["n"] == n] for n in ns]
                if not any(v):
                    continue
                mid = np.array([np.mean(x) for x in v])
                lo, hi = np.array([min(x) for x in v]), np.array([max(x) for x in v])
                slot, dash = STYLE[m]
                c = theme["series"][slot]
                top = m == "empirical_bayes"
                ax.plot(ns, mid, color=c, linestyle=dash, linewidth=2.4 if top else 1.5,
                        marker="o", markersize=3.5, label=LABELS[m], zorder=3 if top else 2)  # fmt: skip
                ax.fill_between(ns, lo, hi, color=c, alpha=0.15, linewidth=0)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(ns, [str(n) for n in ns])
            ax.minorticks_off()
            lo_y, hi_y = ax.get_ylim()
            if hi_y / lo_y < 30:  # a narrow log range (Stringer): label 1, 1.5, 2, 3, ...
                ticks = [t for t in (1, 1.2, 1.5, 2, 3, 4, 5, 7) if lo_y <= t <= hi_y]
                ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.grid(True, axis="y", color=theme["grid"], linewidth=0.8)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(theme["muted"])
            ax.tick_params(colors=theme["muted"], labelsize=8, length=0)
            ax.set_title(titles.get(setting, setting), loc="left", color=theme["text"],
                         fontsize=9.5, pad=6)  # fmt: skip
            ax.set_xlabel("training trials per cell" if suite == "stringer" else "points per curve",
                          color=theme["muted"], fontsize=8)  # fmt: skip
            ax.set_ylabel("held-out MSE ÷ all-trials fit" if suite == "stringer"
                          else "function error ÷ σ²", color=theme["muted"], fontsize=8)  # fmt: skip
        handles, labels = [], []
        for ax in axes[0]:
            for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
                if lab not in labels:
                    handles.append(h)
                    labels.append(lab)
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
                   labelcolor=theme["text"], handlelength=2.6)  # fmt: skip
        fig.text(0.01, 0.99, "Error of the fitted curves when each curve is short or noisy (lower is"
                 " better; median over curves, band = range over three repeats)",
                 color=theme["text"], fontsize=10, va="top")  # fmt: skip
        fig.tight_layout(rect=(0, 0.17, 1, 0.95))
        fig.savefig(out / f"benchmark-eb-{mode}.png", dpi=200, facecolor=theme["surface"])
        plt.close(fig)


def figure_all(recs: list[dict], out: Path = Path("docs")) -> None:
    """One panel per Stringer equation (raw widths): held-out MSE against training trials."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .figure import THEMES

    rs_all = [r for r in recs if r["suite"] == "stringer_all"]
    eqs = sorted({r["setting"] for r in rs_all})
    if not eqs:
        return
    cols = 5
    rows = -(-len(eqs) // cols)
    for mode, theme in THEMES.items():
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.9 * rows + 0.9),
                                 squeeze=False, sharex=True)  # fmt: skip
        fig.patch.set_facecolor(theme["surface"])
        for k, ax in enumerate(axes.flat):
            ax.set_facecolor(theme["surface"])
            if k >= len(eqs):
                ax.set_visible(False)
                continue
            rs = [r for r in rs_all if r["setting"] == eqs[k]]
            ns = sorted({r["n"] for r in rs})
            for m in METHODS:
                v = [[r["func_median"] for r in rs if r["method"] == m and r["n"] == n] for n in ns]
                if not all(v):
                    continue
                slot, dash = STYLE[m]
                top = m == "empirical_bayes"
                ax.plot(ns, [np.mean(x) for x in v], color=theme["series"][slot], linestyle=dash,
                        linewidth=2.2 if top else 1.3, marker="o", markersize=2.5,
                        label=LABELS[m], zorder=3 if top else 2)  # fmt: skip
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(ns, [str(n) for n in ns])
            ax.minorticks_off()
            ax.set_ylim(0.95, 4)  # shared scale; larger errors run off the top
            ax.set_yticks([1, 1.2, 1.5, 2, 3, 4], ["1", "1.2", "1.5", "2", "3", "4"])
            ax.grid(True, axis="y", color=theme["grid"], linewidth=0.8)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(theme["muted"])
            ax.tick_params(colors=theme["muted"], labelsize=7.5, length=0)
            ax.set_title(eqs[k], loc="left", color=theme["text"], fontsize=9, pad=4)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
                   labelcolor=theme["text"], handlelength=2.6)  # fmt: skip
        fig.text(0.01, 0.995, "Stringer 2019, every candidate equation (widths as the suite defines"
                 " them): held-out MSE ÷ the same cell's fit on all training trials, against"
                 " training trials per cell (median over 150 cells, mean over three repeats;"
                 " values above 4 run off the top)",
                 color=theme["text"], fontsize=9.5, va="top")  # fmt: skip
        fig.tight_layout(rect=(0, 0.1, 1, 0.96))
        fig.savefig(out / f"benchmark-eb-stringer-{mode}.png", dpi=200,
                    facecolor=theme["surface"])  # fmt: skip
        plt.close(fig)


def compare_eb(
    baseline: Path,
    candidate: Path,
    min_speedup: float = 1.05,
    require_speedup: bool = True,
    strict: bool = False,
    summary_out: Path | None = None,
):
    from .sprt import DualGateConfig, evaluate_eb_pairs

    base_recs = load(baseline)
    cand_recs = load(candidate)
    cfg = DualGateConfig(
        target_speedup=min_speedup,
        require_speedup=require_speedup,
        quality_min_samples=4,
        speed_min_samples=2,
    )
    res = evaluate_eb_pairs(base_recs, cand_recs, cfg=cfg)
    text = res.to_markdown("Empirical Bayes paired dual-gate")
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(text + "\n")
    print(text)
    if strict and res.decision != "pass":
        raise SystemExit(1)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m bench.eb", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("action", choices=["run", "figure", "compare"])
    ap.add_argument("--quick", action="store_true", help="one equation, few curves (seconds)")
    ap.add_argument("--threads", type=int, default=1, help="Pool threads for symbfitrs fits")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--baseline", type=Path, default=None, help="baseline records.jsonl for compare"
    )
    ap.add_argument(
        "--candidate", type=Path, default=None, help="candidate records.jsonl for compare"
    )
    ap.add_argument("--min-speedup", type=float, default=1.05)
    ap.add_argument("--no-require-speedup", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="keep finished settings, run the rest")
    ap.add_argument("--suites", nargs="+", default=["synthetic", "stringer"],
                    choices=["synthetic", "stringer", "stringer_all"])  # fmt: skip
    ap.add_argument("--equations", nargs="+", default=None,
                    help="stringer_all: equations to run (default: all ten)")  # fmt: skip
    args = ap.parse_args(argv)
    if args.action == "compare":
        if not args.baseline or not args.candidate:
            ap.error("compare requires --baseline and --candidate")
        compare_eb(
            args.baseline,
            args.candidate,
            min_speedup=args.min_speedup,
            require_speedup=not args.no_require_speedup,
            strict=args.strict,
            summary_out=args.summary_out,
        )
        return
    if args.action == "figure":
        recs = load(args.out / "records.jsonl")
        figure(recs)
        figure_all(recs)
        return
    from .suites.stringer2019 import EQUATIONS

    runs = []
    for name in args.suites:
        if name == "stringer_all":
            for eq in args.equations or list(EQUATIONS):
                runs.append(lambda q, t, sk, eq=eq: stringer(q, t, sk, equation=eq))
        else:
            runs.append({"synthetic": synthetic, "stringer": stringer}[name])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "records.jsonl"
    recs = load(path) if args.resume and path.exists() else []
    done = {(r["suite"], r["setting"], r["n"], r["seed"]) for r in recs}
    complete = {k for k in done
                if {r["method"] for r in recs if (r["suite"], r["setting"], r["n"], r["seed"]) == k}
                >= set(METHODS) - ({"oracle"} if k[0].startswith("stringer") else set())}  # fmt: skip
    recs = [r for r in recs if (r["suite"], r["setting"], r["n"], r["seed"]) in complete]
    with open(path, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        for suite in runs:
            for r in suite(args.quick, args.threads, complete):
                recs.append(r)
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{r['suite']:9s} {r['setting']:15s} n={r['n']:<4d} seed={r['seed']} "
                      f"{r['method']:18s} median {r['func_median']:.3g}  {r['time_s']:.2f} s")  # fmt: skip
    (args.out / "summary.md").write_text(summary(recs))
    print(f"wrote {args.out / 'records.jsonl'} and summary.md")


if __name__ == "__main__":
    main()
