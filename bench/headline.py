"""README benchmark charts, one per kind of assessment (#236).

  uv run python -m bench.headline            # reads results/comparison*, writes docs/

Recovery and fixed loss have a finish line fixed before any solver runs (the generating
parameters or the sample's optimum; a certified or exactly computed loss), so they are drawn
as curves: the share of problems each solver brings to the strict target by each time per
fit. A curve is read from the fresh call at the longest cap, counting a fit from the moment
that call returned at the target; on the sweep behind the README this reproduces the separate
1 ms call to within 0.3 points for every solver.

Best found has no such line: its target is the lowest loss any solver reached, so a share
"reaching" it moves with whoever else is in the field. It is drawn head to head instead: on
the same problem and start at the longest cap, how often symbfitrs finds the lower loss, a
tie (within the problem's strict tolerance) or the higher one. Each comparison involves two
solvers only, so adding or removing a third changes nothing.

Every problem is weighted equally, its starts averaged. One line or bar per library at the
setting the competitive map fixes in advance (its ``[competitors]`` table).

Also draws the parallel chart from ``results/comparison_threads``: symbfitrs with 1 to 5
fits running at once.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .throughput import THEMES  # noqa: E402

TAXONOMY = Path(__file__).resolve().parents[1] / "docs/competitive/taxonomy.toml"
# (title, datasets, objective) per panel; datasets as scored comparisons name them.
RECOVERY = (
    ("Synthetic grid and shapes, noise-free", {"compact_scale", "shapes"}, "recovery"),
    ("Noise audit, noisy and clean samples", {"noise_audit"}, "recovery"),
)
FIXED = (
    ("NIST StRD, certified loss", {"nist"}, "fixed"),
    ("Moré–Garbow–Hillstrom, known minimum", {"mgh"}, "fixed"),
    ("Synthetic, ill-conditioned, zero loss", {"compact_scale"}, "fixed"),
    ("Impedance and investment, linear optimum", {"impedance", "pstr_investment"}, "fixed"),
)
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
# Head to head: symbfitrs lower, tie, rival lower (light, dark) - two hues, grey between.
OUTCOME = {
    "light": ("#1d6fd6", "#d4d4d4", "#e0702d"),
    "dark": ("#4c9bf0", "#3d444d", "#ef8a4c"),
}
FOOT = "Each problem weighted equally, starts averaged; one fresh call per fit."


def roster(present):
    """(id, label, native) for symbfitrs and each mapped competitor the sweep ran."""
    competitors = tomllib.loads(TAXONOMY.read_text())["competitors"]
    rows = [("symbfitrs", "symbfitrs", True)]
    for cid, spec in competitors.items():
        if cid in present and cid in LIBRARY:
            rows.append((cid, spec["short"], spec["interface"].startswith("native")))
    return rows


def final_cap(checkpoints: pd.DataFrame) -> pd.DataFrame:
    return checkpoints[checkpoints.budget_ms == checkpoints.budget_ms.max()]


def curves(checkpoints: pd.DataFrame, panels, grid: np.ndarray | None = None):
    """Per panel title: (grid, {solver: strict share by each time}, problems).

    A fit counts from its elapsed time in the longest-cap call when that call ended at
    the strict target. Starts are averaged within a problem, problems weighted equally.
    """
    last = final_cap(checkpoints)
    if grid is None:
        grid = np.logspace(-2, np.log10(last.budget_ms.max()), 300)
    out = {}
    for title, datasets, objective in panels:
        sub = last[last.dataset.isin(datasets) & (last.objective == objective)]
        if sub.empty:
            continue
        done = np.where(sub.strict.astype(bool), sub.elapsed_ms.astype(float), np.inf)
        hit = pd.DataFrame(done[:, None] <= grid[None, :], index=sub.index)
        share = hit.groupby([sub.solver, sub.problem]).mean().groupby(level=0).mean()
        out[title] = (grid, {str(k): share.loc[k].to_numpy() for k in share.index},
                      sub.problem.nunique())  # fmt: skip
    return out


def _style(ax, theme):
    ax.set_facecolor(theme["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=8, length=0)


def draw_curves(panels: dict, rows, path: Path, mode: str, title: str) -> None:
    theme = THEMES[mode]
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    k = 0 if mode == "light" else 1
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 0.4, 3.9), squeeze=False, sharey=True,
                             facecolor=theme["surface"])  # fmt: skip
    for ax, (name, (grid, share, problems)) in zip(axes[0], panels.items(), strict=True):
        _style(ax, theme)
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
        ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
        ax.grid(axis="y", color=theme["grid"], linewidth=0.6)
        ax.set_title(f"{name}\n{problems} problems", loc="left", fontsize=9, color=theme["text"])
        ax.set_xlabel("ms per fit (log)", color=theme["muted"], fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(label) for _, label, _ in rows if label in labels]
    ncol = 7 if n >= 3 else 4
    legend_rows = -(-len(order) // ncol)
    foot = ("Solid: native, exact derivatives.  Dashed or dotted: driven from Python (finite "
            f"differences; PyTorch: autograd).{'  ' if n >= 3 else chr(10)}{FOOT}")  # fmt: skip
    foot_in = 0.18 * (foot.count("\n") + 1) + 0.1
    legend_in = 0.24 * legend_rows + 0.1
    fig.set_figheight(3.9 + foot_in + legend_in)
    h = fig.get_figheight()
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower left",
               ncol=ncol, frameon=False, fontsize=8, labelcolor=theme["text"],
               handlelength=2.6, bbox_to_anchor=(0.01, foot_in / h))  # fmt: skip
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=theme["text"])
    fig.text(0.01, 0.06 / h, foot, fontsize=8, color=theme["muted"], va="bottom")
    fig.tight_layout(rect=(0, (foot_in + legend_in) / h, 1, 1 - 0.35 / h))
    fig.savefig(path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)


def _tolerance(spec: str) -> float:
    return float(ast.literal_eval(spec)["strict"]["rtol"])


def head_to_head(checkpoints: pd.DataFrame, rows) -> pd.DataFrame:
    """Best found at the longest cap: % of problems where symbfitrs's loss is lower, tied
    (within the problem's strict relative tolerance) or higher, per rival.

    A start with no loss loses to one with a loss; two without tie. A start either
    solver cannot express (the map's ``[unsupported]`` patterns) is left out of that pair.
    """
    last = final_cap(checkpoints)
    last = last[last.objective == "competitive"].copy()
    patterns = tomllib.loads(TAXONOMY.read_text())["unsupported"]["patterns"]
    error = last.get("error", pd.Series("", index=last.index)).fillna("").astype(str)
    last["unsupported"] = last.outcome.eq("unsupported") | error.str.contains(
        "|".join(map(re.escape, patterns))
    )
    keys = ["problem", "start", "solver"]
    loss = last.groupby(keys, dropna=False).best_loss.first().unstack("solver")
    unsupported = last.groupby(keys).unsupported.any().unstack("solver").reindex(loss.index)
    rtol = last.drop_duplicates("problem").set_index("problem").tolerances.map(_tolerance)
    ours = loss["symbfitrs"]
    tol = rtol.reindex(loss.index.get_level_values(0)).to_numpy()
    out = {}
    for cid, label, native in rows[1:]:
        if cid not in loss:
            continue
        theirs = loss[cid]
        # A pair counts where both ran and both can express the problem.
        keep = unsupported[cid].eq(False) & unsupported["symbfitrs"].eq(False)
        band = tol * np.fmax(np.abs(ours), np.abs(theirs))
        lower = (ours < theirs - band) | (ours.notna() & theirs.isna())
        higher = (theirs < ours - band) | (theirs.notna() & ours.isna())
        per = pd.DataFrame({"lower": lower, "higher": higher})[keep]
        share = per.groupby(level=0).mean().mean() * 100
        out[cid] = dict(label=label, native=native, lower=share.lower,
                        tie=100 - share.lower - share.higher, higher=share.higher,
                        problems=per.index.get_level_values(0).nunique())  # fmt: skip
    return pd.DataFrame.from_dict(out, orient="index")


def draw_head_to_head(table: pd.DataFrame, path: Path, mode: str) -> None:
    theme = THEMES[mode]
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    colors = OUTCOME[mode]
    # Native rivals first, then Python ones, each from the closest contest down.
    table = table.sort_values(["native", "lower"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(8.6, 0.34 * len(table) + 1.9), facecolor=theme["surface"])
    _style(ax, theme)
    y = np.arange(len(table))
    left = np.zeros(len(table))
    for key, color in zip(("lower", "tie", "higher"), colors, strict=True):
        values = table[key].to_numpy()
        ax.barh(y, values, left=left, height=0.64, color=color,
                edgecolor=theme["surface"], linewidth=1.5)  # fmt: skip
        for yi, x0, v in zip(y, left, values, strict=True):
            if v >= 6 and key != "higher":
                ink = "#ffffff" if key != "tie" else theme["text"]
                ax.text(x0 + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8,
                        color=ink)  # fmt: skip
        left += values
    for yi, v in zip(y, table.higher, strict=True):
        ax.text(103, yi, f"{v:.0f}%", ha="left", va="center", fontsize=8, color=theme["text"])
    ax.set_yticks(y, table.label, color=theme["text"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_clip_on(False)
    n = int(table.problems.max())
    ax.set_title(f"Best found, {n} problems: symbfitrs against each solver on the same problem"
                 " and start, 10 ms per fit", loc="left", fontsize=10, color=theme["text"],
                 pad=26)  # fmt: skip
    for x, text, color in ((0, "symbfitrs lower loss", colors[0]),
                           (50, "tie", theme["muted"]), (111, "rival lower loss", colors[2])):  # fmt: skip
        ax.text(x, -0.75, text, ha={0: "left", 50: "center", 111: "right"}[x], va="bottom",
                fontsize=8.5, color=color, fontweight="bold")  # fmt: skip
    fig.text(0.01, 0.01, "Tie: losses agree within the problem's strict relative tolerance "
             f"(1e-6; 1e-8 on FitBenchmarking).  {FOOT}", fontsize=7.5, color=theme["muted"])  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 0.94, 1))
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
    rows = roster(set(checkpoints.solver))
    recovery, fixed = curves(checkpoints, RECOVERY), curves(checkpoints, FIXED)
    table = head_to_head(checkpoints, rows)
    for mode in THEMES:
        draw_curves(recovery, rows, out / f"benchmark-recovery-{mode}.png", mode,
                    "Parameter recovery: share of problems solved to the strict target by each "
                    "time per fit")  # fmt: skip
        draw_curves(fixed, rows, out / f"benchmark-fixed-{mode}.png", mode,
                    "Fixed reference loss: share of problems solved to the strict target by "
                    "each time per fit")  # fmt: skip
        draw_head_to_head(table, out / f"benchmark-best-found-{mode}.png", mode)
    for name, (grid, share, problems) in {**recovery, **fixed}.items():
        at = [int(np.searchsorted(grid, t)) for t in (0.1, 1)] + [grid.size - 1]
        print(f"\n{name} ({problems} problems): strict at 0.1, 1, {grid[-1]:g} ms")
        for cid, label, _ in rows:
            if cid in share:
                print(f"  {label:14s} " + "  ".join(f"{share[cid][i]:4.0%}" for i in at))
    print("\n" + table.round(1).to_markdown())
    threads = results / "comparison_threads/checkpoints.csv"
    if threads.exists():
        runs = pd.read_csv(threads, low_memory=False)
        for mode in THEMES:
            curve = parallel(runs, out / f"benchmark-threads-{mode}.png", mode)
        print(curve.round(1).to_markdown())
    return {"recovery": recovery, "fixed": fixed, "best_found": table}


if __name__ == "__main__":
    main()
