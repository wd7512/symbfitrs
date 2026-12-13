"""The README figures.

  uv run python -m bench.figure    # after `bench run SUITE` and `bench run SUITE --fitter`
  uv run python -m bench.figure --threads    # after `python -m bench.fitter.package_run`

The main figure is a data profile per suite (Moré & Wild 2009): the share of fits that reach
the target by each time per fit, one column per suite, the suite's loose target in the top row
and its strict target in the bottom row. Each library appears once, at its best setting
(``MAIN``); solid lines are native (compiled model, exact derivatives), dashed lines are driven
from Python (finite differences, except PyTorch, which uses its own autograd). Suites without results are left out.

Reads ``results/<suite>_rust/records.jsonl`` (fitter and baseline records merged) and judges each
suite by its own targets and success rule. Writes a light and a dark PNG to ``docs/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# The README charts are set in Inter (apt: fonts-inter); DejaVu Sans where it is missing.
matplotlib.rcParams["font.family"] = ["Inter", "Inter Variable", "DejaVu Sans"]
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import SUITES, benchmark_config  # noqa: E402

BUDGETS = (1, 5, 25)  # ms, tabulated
# the main figure: one line per library at its best setting -> (label, colour slot, native)
MAIN = {
    "symbfitrs": ("symbfitrs", 0, True),
    "ceres_rs_tight": ("Ceres, C++ autodiff (tight tol.)", 3, True),
    "ceres_lm": ("Ceres via pyceres", 3, False),
    "scipy_lm": ("SciPy lm (MINPACK)", 1, False),
    "gsl_lm": ("GSL trust-region LM", 6, False),
    "lmfit_leastsq": ("lmfit", 4, False),
    "optx_lm": ("Optimistix LM (JAX)", 2, False),
    "iminuit_tight": ("iminuit Migrad (tol 1e-6)", 5, False),
    "symbfitrs_adam": ("symbfitrs Adam (lr 1e-3)", 7, True),
    "torch_adam": ("PyTorch Adam (lr 1e-3)", 7, False),
}
SUITE_TITLES = {
    "nist_strd": "NIST StRD", "mgh": "Moré–Garbow–Hillstrom", "fitbenchmarking": "FitBenchmarking",
    "sagefit_spb": "SAGE-Fit SPB", "synthetic_scale": "Synthetic, 2–99 params",
    "stringer2019_gratings": "Stringer 2019",
    "soil_retention": "Soil water retention", "ecoli_growth": "E. coli growth",
    "xps_spectra": "XPS spectra", "pstr_investment": "Corporate investment",
    "impedance": "Impedance spectroscopy",
}  # fmt: skip
GRID = np.logspace(-1, np.log10(25), 300)  # ms; 25 ms is a checkpoint in every suite
# categorical slots (blue, orange, aqua, yellow, magenta, violet) and text inks, per mode
THEMES = {
    "light": dict(series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2",
                          "#8c6d3f", "#5a6b7d"],
                  surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6"),
    "dark": dict(series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef",
                         "#b08d5a", "#8a9bb0"],
                 surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d"),
}  # fmt: skip


def suite_curves(
    suite: str, results: Path, kind: str = "rust", target: int = 0, grid: np.ndarray = GRID
) -> dict[str, np.ndarray]:
    """Share of runs at the suite's ``target``-th target by each ``grid`` time, per solver in
    the records of ``results/<suite>_<kind>``."""
    from .experiment import load_config
    from .report import load_records
    from .scoring import best_so_far_curve, fill_reference, tolerance

    cfg = load_config(benchmark_config(suite))
    _, fits, _ = load_records(results / f"{suite}_{kind}" / "records.jsonl")
    df = fill_reference(fits)
    df["tol"] = tolerance(df, cfg.targets[target], cfg.success, cfg.relative_floor)
    out = {}
    for solver, g in df.groupby("solver"):
        best = np.vstack(
            [
                best_so_far_curve(np.asarray(t, float), np.asarray(ls, float), grid)
                for t, ls in zip(g.hist_t_ms, g.hist_loss, strict=True)
            ]
        )
        out[str(solver)] = ((best - g.ref.to_numpy()[:, None]) <= g.tol.to_numpy()[:, None]).mean(0)
    return out


# one hue, light to dark: the more fits at once, the lighter; one at a time is the darkest
THREAD_RAMPS = {  # lightest (most in parallel) first; the darkest k serve k lines
    "light": ["#82b4ee", "#639fe8", "#4586dc", "#2466c4", "#0b3f86"],
    "dark": ["#c9e0fb", "#a0c8f6", "#6aa8f2", "#338ced", "#1d6fd0"],
}


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def thread_count(solver: str) -> int:
    return int(solver.rpartition("_t")[2])


def draw_threads(
    curves: dict[str, np.ndarray], path: Path, theme: dict, mode: str, n_suites: int
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    counts = sorted(curves, key=thread_count)  # 1 first (darkest)
    ramp = THREAD_RAMPS[mode][::-1][: len(counts)]  # darkest first
    for solver, color in zip(counts, ramp, strict=False):
        n = thread_count(solver)
        ax.plot(GRID, curves[solver], color=color, linestyle="-", linewidth=1.6,
                label="1 at a time" if n == 1 else f"{n} in parallel")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(GRID[0], GRID[-1])
    ax.set_ylim(0, 1)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 25], ["0.1", "0.3", "1", "3", "10", "25 ms"])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(True, axis="y", color=theme["grid"], linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["muted"])
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
    ax.set_xlabel("time per fit (log scale)", color=theme["muted"], fontsize=9)
    ax.set_title("symbfitrs fits that reach the target, with N fits running in parallel,"
                 f" mean of {NUMBER_WORDS[n_suites]} benchmark suites", loc="left", color=theme["text"],
                 fontsize=11, pad=12)  # fmt: skip
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9,
              labelcolor=theme["text"], handlelength=2.6)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)


def table(mean: dict[str, np.ndarray], label) -> None:
    idx = [min(np.searchsorted(GRID, b), GRID.size - 1) for b in BUDGETS]
    print("| solver | " + " | ".join(f"{b} ms" for b in BUDGETS) + " |\n|:--|--:|--:|--:|")
    for s in sorted(mean, key=lambda s: -mean[s][idx[1]]):
        print(f"| {label(s)} | " + " | ".join(f"{mean[s][i]:.1%}" for i in idx) + " |")


def main_threads(results: Path = Path("results"), out: Path = Path("docs")) -> None:
    have = [s for s in SUITES if (results / f"{s}_threads" / "records.jsonl").exists()]
    per_suite = [suite_curves(s, results, "threads") for s in have]
    solvers = [s for s in per_suite[0] if all(s in c for c in per_suite)]
    mean = {s: np.mean([c[s] for c in per_suite], axis=0) for s in solvers}
    for mode, theme in THEMES.items():
        draw_threads(mean, out / f"benchmark-threads-{mode}.png", theme, mode, len(have))
    print(f"suites: {', '.join(have)}")
    table(
        mean, lambda s: "1 at a time" if thread_count(s) == 1 else f"{thread_count(s)} in parallel"
    )


def suite_grid(suite: str) -> np.ndarray:
    from .experiment import load_config

    top = max(load_config(benchmark_config(suite)).budgets_ms)
    return np.logspace(-2, np.log10(top), 300)


def target_label(suite: str, k: int) -> str:
    from .experiment import load_config

    cfg = load_config(benchmark_config(suite))
    t = f"{cfg.targets[k]:.0e}".replace("e-0", "e-")
    return {"relative": f"loss − ref ≤ {t}·ref", "reduction": f"reduction to {t}·(L0 − ref)"}.get(
        cfg.success, f"loss − ref ≤ {t}"
    )


def draw_panels(panels: dict, path: Path, theme: dict) -> None:
    """``panels[suite] = (grid, [curves at the loose target, curves at the strict target])``.

    Suites are laid out in blocks of five columns, each block two rows deep
    (loose above strict), so ten suites give a 5 x 4 grid instead of one long
    row of ten columns.
    """
    suites = list(panels)
    ncol = min(5, len(suites))
    ngroup = -(-len(suites) // ncol)
    fig = plt.figure(figsize=(3.4 * ncol, 6.2 * ngroup))
    gs = fig.add_gridspec(2 * ngroup, ncol)
    fig.patch.set_facecolor(theme["surface"])
    first = None
    for idx, suite in enumerate(suites):
        grid, rows = panels[suite]
        block, col = divmod(idx, ncol)
        for i, curves in enumerate(rows):
            ax = fig.add_subplot(gs[2 * block + i, col])
            ax.set_facecolor(theme["surface"])
            for solver, (label, slot, native) in MAIN.items():
                if solver not in curves:
                    continue
                top = solver == "symbfitrs"
                ax.plot(grid, curves[solver], color=theme["series"][slot],
                        linestyle="-" if native else (0, (4, 2)),
                        linewidth=2.4 if top else 1.4, label=label, zorder=3 if top else 2)  # fmt: skip
            ax.set_xscale("log")
            ax.set_xlim(grid[0], grid[-1])
            ax.set_ylim(0, 1)
            ticks = [t for t in (0.01, 0.1, 1, 10, 100) if t <= grid[-1] * 1.001]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            if col:
                ax.set_yticklabels([])
            ax.grid(True, axis="y", color=theme["grid"], linewidth=0.8)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(theme["muted"])
            ax.tick_params(colors=theme["muted"], labelsize=8, length=0)
            title = (SUITE_TITLES.get(suite, suite) + "\n") if i == 0 else ""
            ax.set_title(title + target_label(suite, i), loc="left", color=theme["text"],
                         fontsize=9, pad=6)  # fmt: skip
            if i == 1:
                ax.set_xlabel("ms per fit (log)", color=theme["muted"], fontsize=8)
            if i == 0 and col == 0:
                ax.set_ylabel("loose target", color=theme["muted"], fontsize=9)
            if i == 1 and col == 0:
                ax.set_ylabel("strict target", color=theme["muted"], fontsize=9)
            if first is None:
                first = ax
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=theme["text"], handlelength=2.6)  # fmt: skip
    fig.text(0.01, 0.995, "Share of fits that reach the target by each time per fit, one thread"
             " per fit. Solid: native, exact derivatives. Dashed: driven from Python"
             " (finite differences; PyTorch: autograd).", color=theme["text"], fontsize=10, va="top")  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 0.965))
    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)


def main(results: Path = Path("results"), out: Path = Path("docs")) -> None:
    have = [s for s in SUITES if (results / f"{s}_rust" / "records.jsonl").exists()]
    panels = {}
    for suite in have:
        grid = suite_grid(suite)
        panels[suite] = (grid, [suite_curves(suite, results, target=k, grid=grid) for k in (0, 1)])
    for mode, theme in THEMES.items():
        draw_panels(panels, out / f"benchmark-{mode}.png", theme)
    print(f"suites: {', '.join(have)}")
    for suite, (grid, rows) in panels.items():
        at = [min(np.searchsorted(grid, b), grid.size - 1) for b in (1, 5, grid[-1])]
        print(f"\n{suite}: share at 1 ms, 5 ms, {grid[-1]:g} ms (loose / strict)")
        for solver in MAIN:
            if solver in rows[0]:
                cells = [f"{rows[0][solver][i]:.0%} / {rows[1][solver][i]:.0%}" for i in at]
                print(f"  {MAIN[solver][0]:34s} " + "   ".join(cells))


if __name__ == "__main__":
    import sys

    main_threads() if "--threads" in sys.argv[1:] else main()
