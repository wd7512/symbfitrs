"""Success-rate-vs-time curves (built outside the timed solver loop)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .scoring import best_so_far_curve  # noqa: E402

# Validated categorical palette, fixed slot order (light surface).
COLORS = dict(
    zip(
        config.SOLVER_NAMES,
        ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"],
        strict=True,
    )
)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _curves(df: pd.DataFrame, grid: np.ndarray) -> dict[str, np.ndarray]:
    return {
        s: np.vstack(
            [
                best_so_far_curve(np.asarray(t, float), np.asarray(ls, float), grid)
                for t, ls in zip(g.hist_t_ms, g.hist_loss, strict=True)
            ]
        )
        for s, g in df.groupby("solver")
    }


def _style(ax, title: str) -> None:
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    for b in config.BUDGETS_MS:
        ax.axvline(b, color=MUTED, linewidth=0.6, linestyle=":")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def plot_success_vs_time(df: pd.DataFrame, out_dir: Path) -> Path:
    grid = np.logspace(-1, np.log10(max(config.BUDGETS_MS)), 300)
    families = list(config.FAMILIES)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
    panels = [(None, tg) for tg in config.TARGETS] + [(f, config.TARGETS[0]) for f in families]
    panels = panels[:2] + [(None, None)] + panels[2:]
    for ax, (fam, tg) in zip(axes.flat, panels, strict=True):
        if tg is None:
            ax.axis("off")
            continue
        sub = df if fam is None else df[df.family == fam]
        curves = _curves(sub, grid)
        for s in config.SOLVER_NAMES:
            if s in curves:
                ax.plot(grid, (curves[s] <= tg).mean(axis=0), color=COLORS[s], linewidth=2, label=s)
        _style(ax, f"{'All problems' if fam is None else fam} — loss ≤ {tg:.0e}")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[2].legend(
        handles,
        labels,
        loc="center",
        frameon=False,
        fontsize=10,
        labelcolor=TEXT,
        title="Solver",
        title_fontsize=10,
    )
    for ax in axes[-1]:
        ax.set_xlabel("wall-clock time per run (ms, log)", color=MUTED, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("share of runs at target", color=MUTED, fontsize=9)
    fig.suptitle(
        "Success rate vs time budget (dotted lines: 1, 5, 10, 25 ms checkpoints)",
        color=TEXT,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path = out_dir / "success_vs_time.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
