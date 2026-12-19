"""README headline chart: per-suite curves of strict success against time per fit.

  uv run python -m bench.headline            # reads results/comparison*, writes docs/

One panel per suite: the share of its problems each solver brings to the strict target
by each time per fit, every problem scored on its own #236 objective and weighted equally
(``bench.scoring.rates``). A curve is read from the fresh call at the longest cap: a fit
counts from the moment that call returned at the target. On the sweep behind the README
this reproduces the separate 1 ms call to within 0.3 points for every solver, so the
curve agrees with the independently capped protocol at its checkpoint.

One line per library at the setting the competitive map fixes in advance (its
``[competitors]`` table). A library keeps its hue in both forms: solid where it runs
native with exact derivatives, dashed where it is driven from Python.

Also draws the parallel chart from ``results/comparison_threads``: symbfitrs with 1 to 5
fits running at once.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .throughput import THEMES  # noqa: E402

TAXONOMY = Path(__file__).resolve().parents[1] / "docs/competitive/taxonomy.toml"
SUITE_TITLES = {
    "nist_strd": "NIST StRD", "mgh": "Moré–Garbow–Hillstrom",
    "fitbenchmarking": "FitBenchmarking", "synthetic_scale": "Synthetic, 2–99 params",
    "noise_audit": "Noise audit", "stringer2019_gratings": "Stringer 2019",
    "soil_retention": "Soil water retention", "ecoli_growth": "E. coli growth",
    "xps_spectra": "XPS spectra", "pstr_investment": "Corporate investment",
    "impedance": "Impedance spectroscopy",
}  # fmt: skip
OBJECTIVE_WORDS = {"recovery": "recovery", "fixed": "fixed loss", "competitive": "best found"}
# Hue per library (light, dark); a solver id maps to its library's slot.
HUES = {
    "symbfitrs": ("#1d6fd6", "#4c9bf0"),
    "minpack": ("#f47230", "#e76624"),
    "ceres": ("#d9a100", "#d28e05"),
    "gsl": ("#8c6d3f", "#b08d5a"),
    "varpro": ("#3f9a3a", "#5fbf55"),
    "optx": ("#00a6a6", "#00b3a4"),
    "lmfit": ("#ee7fac", "#e24d8b"),
    "iminuit": ("#6a4ce2", "#9887ef"),
    "torch": ("#5a6b7d", "#8a9bb0"),
}
LIBRARY = {
    "symbfitrs": "symbfitrs", "minpack_rs": "minpack", "scipy_lm": "minpack",
    "scipy_trf": "minpack", "ceres_rs_tight": "ceres", "ceres_lm": "ceres",
    "gslrs_lm": "gsl", "gsl_lm": "gsl", "varpro_rs": "varpro", "varpropy": "varpro",
    "optx_lm": "optx", "lmfit_leastsq": "lmfit", "iminuit_tight": "iminuit",
    "torch_adam": "torch",
}  # fmt: skip
DOTTED = {"scipy_trf"}  # second Python line in the MINPACK/SciPy hue


def roster(present):
    """(id, label, native) for symbfitrs and each mapped competitor the sweep ran."""
    competitors = tomllib.loads(TAXONOMY.read_text())["competitors"]
    rows = [("symbfitrs", "symbfitrs", True)]
    for cid, spec in competitors.items():
        if cid in present and cid in LIBRARY:
            rows.append((cid, spec["short"], spec["interface"].startswith("native")))
    return rows


def curves(checkpoints: pd.DataFrame, grid: np.ndarray | None = None):
    """Per suite: (grid, {solver: strict share by each time}, {objective: problems}).

    Read from the fresh call at the longest cap; a fit counts from its elapsed time
    when it ended at the strict target. Starts are averaged within a problem, then
    problems weighted equally.
    """
    suites = tomllib.loads(TAXONOMY.read_text())["datasets"]
    cap = checkpoints.budget_ms.max()
    last = checkpoints[checkpoints.budget_ms == cap].copy()
    last["suite"] = last.dataset.map(lambda d: suites.get(d, d))
    if grid is None:
        grid = np.logspace(-2, np.log10(cap), 300)
    done = np.where(last.strict.astype(bool), last.elapsed_ms.astype(float), np.inf)
    hit = pd.DataFrame(done[:, None] <= grid[None, :], index=last.index)
    keys = [last.suite, last.solver, last.problem]
    per_problem = hit.groupby(keys).mean().groupby(level=[0, 1]).mean()
    out = {}
    for suite in [s for s in SUITE_TITLES if s in set(last.suite)]:
        rows = per_problem.loc[suite]
        counts = last[last.suite == suite].groupby("objective").problem.nunique().to_dict()
        out[suite] = (grid, {str(k): rows.loc[k].to_numpy() for k in rows.index}, counts)
    return out


def subtitle(counts: dict) -> str:
    n = sum(counts.values())
    parts = [f"{OBJECTIVE_WORDS[o]} {counts[o]}" for o in OBJECTIVE_WORDS if o in counts]
    return f"{n} problems: " + ", ".join(parts) if len(parts) > 1 else f"{n} problems, {parts[0]}"


def draw(panels: dict, rows, path: Path, mode: str) -> None:
    theme = THEMES[mode]
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    ncol = 4
    nrow = -(-(len(panels) + 1) // ncol)  # one slot kept for the legend
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 2.9 * nrow), squeeze=False,
                             facecolor=theme["surface"])  # fmt: skip
    flat = axes.ravel()
    k = 0 if mode == "light" else 1
    for ax, (suite, (grid, share, counts)) in zip(flat, panels.items(), strict=False):
        ax.set_facecolor(theme["surface"])
        for cid, label, native in rows[::-1]:  # symbfitrs drawn last, on top
            if cid not in share:
                continue
            style = "-" if native else (0, (1, 1.5)) if cid in DOTTED else (0, (4, 2))
            top = cid == "symbfitrs"
            ax.plot(grid, share[cid] * 100, color=HUES[LIBRARY[cid]][k], linestyle=style,
                    linewidth=2.6 if top else 1.3, label=label, zorder=3 if top else 2)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, 100)
        ticks = [t for t in (0.01, 0.1, 1, 10) if grid[0] <= t <= grid[-1] * 1.001]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_yticks([0, 50, 100], ["0", "50", "100%"] if ax in axes[:, 0] else [])
        ax.grid(axis="y", color=theme["grid"], linewidth=0.6)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(theme["grid"])
        ax.tick_params(colors=theme["muted"], labelsize=8, length=0)
        ax.set_title(f"{SUITE_TITLES[suite]}\n{subtitle(counts)}", loc="left", fontsize=9,
                     color=theme["text"])  # fmt: skip
        if ax in axes[-1] or ax is flat[len(panels) - 1] or ax in axes[-2]:
            ax.set_xlabel("ms per fit (log)", color=theme["muted"], fontsize=8)
    for ax in flat[len(panels) :]:
        ax.set_axis_off()
    handles, labels = flat[0].get_legend_handles_labels()
    order = [labels.index(label) for _, label, _ in rows if label in labels]
    flat[len(panels)].legend([handles[i] for i in order], [labels[i] for i in order],
                             loc="center left", frameon=False, fontsize=8, ncol=2,
                             labelcolor=theme["text"], handlelength=2.6)  # fmt: skip
    fig.suptitle("Share of problems solved to the strict target by each time per fit, one "
                 "thread per fit", x=0.01, ha="left", fontsize=11, color=theme["text"])  # fmt: skip
    fig.text(0.01, 0.005, "Solid: native, exact derivatives.  Dashed or dotted: driven from "
             "Python (finite differences; PyTorch: autograd).  Each problem scored on its own "
             "objective and weighted equally; one fresh call per fit, capped at 10 ms.",
             fontsize=8, color=theme["muted"])  # fmt: skip
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)


# One hue, light to dark with worker count, stepped separately for each surface.
RAMP = {
    "light": ("#0b3f86", "#1d5fb8", "#3f7fd8", "#7aa7e6", "#a9c6ee"),
    "dark": ("#e3edfb", "#a9c6ee", "#6f9fe3", "#3f7fd8", "#2459a8"),
}


def parallel(checkpoints: pd.DataFrame, path: Path, mode: str) -> pd.DataFrame:
    """Strict success (%) against the cap, one line per number of fits running at once."""
    theme = THEMES[mode]
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    # Every problem counts once against its own objective's strict target.
    per = checkpoints.groupby(["solver", "budget_ms", "problem"]).strict.mean()
    curve = per.groupby(level=["solver", "budget_ms"]).mean().unstack(0) * 100
    curve.columns = [int(c.rpartition("_t")[2]) for c in curve.columns]
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=theme["surface"])
    ax.set_facecolor(theme["surface"])
    workers = sorted(curve.columns)
    for n, color in zip(workers, RAMP[mode], strict=False):
        ax.plot(curve.index, curve[n], color=color, linewidth=2, marker="o", markersize=4)
    # End labels, pushed apart so near-identical lines stay readable.
    ends = sorted(((curve[n].iloc[-1], n) for n in workers), reverse=True)
    placed = []
    for y, n in ends:
        placed.append((min(y, placed[-1][0] - 5) if placed else y, y, n))
    for y_label, y, n in placed:
        label = f"{n} at once" if n > 1 else "1 at a time"
        ax.annotate(label, (curve.index[-1], y), xytext=(curve.index[-1] * 1.25, y_label),
                    textcoords="data", va="center", fontsize=8, color=theme["text"],
                    arrowprops=dict(arrowstyle="-", color=theme["grid"], linewidth=0.6))  # fmt: skip
    ax.set_xlim(curve.index[0] / 1.3, curve.index[-1] * 2.2)
    ax.set_xscale("log")
    ax.set_xticks(list(curve.index), [f"{b:g} ms" for b in curve.index])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_ylabel("Problems solved (%)", color=theme["muted"], fontsize=9)
    ax.set_xlabel("Time limit per fit (independent calls)", color=theme["muted"], fontsize=9)
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
    ax.grid(axis="y", color=theme["grid"], linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.set_title("symbfitrs: share of problems solved to the strict target, fits in parallel",
                 loc="left", fontsize=10, color=theme["text"])  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)
    return curve


def main(results: Path = Path("results"), out: Path = Path("docs")) -> dict:
    checkpoints = pd.read_csv(results / "comparison/checkpoints.csv", low_memory=False)
    panels = curves(checkpoints)
    rows = roster(set(checkpoints.solver))
    for mode in THEMES:
        draw(panels, rows, out / f"benchmark-{mode}.png", mode)
    for suite, (grid, share, counts) in panels.items():
        at = [int(np.searchsorted(grid, t)) for t in (0.1, 1)] + [grid.size - 1]
        print(f"\n{SUITE_TITLES[suite]} ({subtitle(counts)}): strict at 0.1, 1, {grid[-1]:g} ms")
        for cid, label, _ in rows:
            if cid in share:
                print(f"  {label:14s} " + "  ".join(f"{share[cid][i]:4.0%}" for i in at))
    threads = results / "comparison_threads/checkpoints.csv"
    if threads.exists():
        runs = pd.read_csv(threads, low_memory=False)
        for mode in THEMES:
            curve = parallel(runs, out / f"benchmark-threads-{mode}.png", mode)
        print(curve.round(1).to_markdown())
    return panels


if __name__ == "__main__":
    main()
