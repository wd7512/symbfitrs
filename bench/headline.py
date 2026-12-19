"""README headline chart: strict success at the final cap, one panel per #236 objective.

  uv run python -m bench.headline            # reads results/comparison*, writes docs/

Also draws the parallel chart from ``results/comparison_threads``: symbfitrs with 1 to 5
fits running at once.

One bar per library at the setting the competitive map fixes in advance (its
``[competitors]`` table), so the chart cannot be tuned by picking variants after the
fact. symbfitrs takes the accent colour. Native solvers with exact derivatives are a
grey, Python solvers with finite differences or autograd a fainter grey. Rates
weight each problem equally, as in the reports (``bench.scoring.rates``).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .reference import TITLES  # noqa: E402
from .scoring import rates  # noqa: E402
from .throughput import THEMES  # noqa: E402

TAXONOMY = Path(__file__).resolve().parents[1] / "docs/competitive/taxonomy.toml"
OBJECTIVES = ("recovery", "fixed", "competitive")
SHADES = {"light": ("#8a8a8a", "#cdcdcd"), "dark": ("#8b949e", "#3d444d")}


def roster(present):
    """(id, label, native) for symbfitrs and each mapped competitor the sweep ran."""
    competitors = tomllib.loads(TAXONOMY.read_text())["competitors"]
    rows = [("symbfitrs", "symbfitrs", True)]
    for cid, spec in competitors.items():
        if cid in present:
            rows.append((cid, spec["short"], spec["interface"].startswith("native")))
    return rows


def table(checkpoints: pd.DataFrame) -> tuple[pd.DataFrame, float, dict]:
    """Strict success (%) at the final cap: rows solvers, columns objectives."""
    cap = checkpoints.budget_ms.max()
    final = rates(checkpoints[checkpoints.budget_ms == cap])["strict"].reset_index()
    wide = final.pivot(index="solver", columns="objective", values="strict") * 100
    counts = checkpoints.groupby("objective").problem.nunique().to_dict()
    return wide, cap, counts


def draw(wide, rows, cap, counts, path, mode):
    theme, (native, python) = THEMES[mode], SHADES[mode]
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    objectives = [o for o in OBJECTIVES if o in wide]
    # Same row order in every panel: symbfitrs, then native solvers, then Python ones, each
    # group by mean strict success.
    rivals = sorted(rows[1:], key=lambda r: (not r[2], -wide.loc[r[0], objectives].mean()))
    rows = [rows[0], *rivals]
    fig, axes = plt.subplots(1, len(objectives), figsize=(11, 0.32 * len(rows) + 1.6),
                             sharey=True, squeeze=False, facecolor=theme["surface"])  # fmt: skip
    axes = axes[0]
    y = range(len(rows))
    for ax, obj in zip(axes, objectives, strict=True):
        ax.set_facecolor(theme["surface"])
        values = [wide.loc[cid, obj] for cid, _, _ in rows]
        colors = [theme["line"] if cid == "symbfitrs" else native if nat else python
                  for cid, _, nat in rows]  # fmt: skip
        ax.barh(y, values, height=0.62, color=colors)
        for yi, v in zip(y, values, strict=True):
            ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=8, color=theme["text"])
        ax.set_xlim(0, 112)
        ax.invert_yaxis()
        ax.set_title(f"{TITLES[obj]}\n{counts[obj]} problems", loc="left", fontsize=10,
                     color=theme["text"])  # fmt: skip
        ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.grid(axis="x", color=theme["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(theme["grid"])
    axes[0].set_yticks(list(y), [label for _, label, _ in rows], color=theme["text"])
    fig.suptitle(f"Share of problems solved to the strict target within {cap:g} ms per fit",
                 x=0.01, ha="left", fontsize=12, color=theme["text"])  # fmt: skip
    fig.text(0.01, 0.01, "Blue: symbfitrs.  Grey: native solvers with exact derivatives.  "
             "Faint grey: Python solvers with finite differences or autograd.  Each problem "
             "weighted equally; one fresh call per fit.", fontsize=8, color=theme["muted"])  # fmt: skip
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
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


def main(results: Path = Path("results"), out: Path = Path("docs")) -> pd.DataFrame:
    checkpoints = pd.read_csv(results / "comparison/checkpoints.csv", low_memory=False)
    wide, cap, counts = table(checkpoints)
    rows = roster(set(wide.index))
    for mode in THEMES:
        draw(wide, rows, cap, counts, out / f"benchmark-{mode}.png", mode)
    shown = wide.loc[[cid for cid, _, _ in rows]].round(1)
    print(shown.to_markdown())
    threads = results / "comparison_threads/checkpoints.csv"
    if threads.exists():
        runs = pd.read_csv(threads, low_memory=False)
        for mode in THEMES:
            curve = parallel(runs, out / f"benchmark-threads-{mode}.png", mode)
        print(curve.round(1).to_markdown())
    return shown


if __name__ == "__main__":
    main()
