"""One set of charts per objective. Time markers show independent capped observations."""

import hashlib
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .reference import LEVELS, TITLES  # noqa: E402
from .report import coverage  # noqa: E402
from .scoring import rates  # noqa: E402


def color(name):
    palette = {
        "symbfitrs": "#1666c5",
        "scipy_lm": "#ec803a",
        "scipy_trf": "#049780",
        "scipy_dogbox": "#ad9c2c",
        "varpro_rs": "#733fa1",
        "minpack_rs": "#ac426a",
        "minpack_rs_patient": "#505868",
        "gslrs_lm": "#71b84c",
        "gslrs_lmaccel": "#875538",
        "gslrs_dogleg": "#069ec8",
        "gslrs_subspace2d": "#ee5660",
    }
    if name in palette:
        return palette[name]
    hue = int(hashlib.sha256(name.encode()).hexdigest()[:6], 16) / 2**24
    return matplotlib.colors.hsv_to_rgb([hue, 0.74, 0.78])


def charts(group, out, budgets, incomplete):
    obj = group.objective.iloc[0]
    solvers = sorted(group.solver.unique())
    cap = budgets[-1]
    norms = ", ".join(group.loss_norm.unique())
    policy = {str(p["policy"]) for p in group.target}
    pol = group.target.iloc[0]["policy"]
    tolerance = (
        "Mixed targets"
        if len(policy) > 1
        else (
            "Loose / strict: rtol "
            + " / ".join(f"{t:g}" for t in pol["relative"])
            + ", scaled atol "
            + " / ".join(f"{t:g}" for t in pol["absolute"])
        )
    )
    base_footer = (
        f"{tolerance} · max(atol, rtol × |reference|)"
        f"     /     Loss: {norms}\nEqual weight per problem, then per start within problem"
    )
    if incomplete:
        base_footer += "     /     INCOMPLETE RUN"
    for kind, label in [
        ("time", "Independent wall-clock cap (ms, log scale)"),
        ("p", "Parameter count"),
        ("dataset", "Dataset"),
        ("error", "Final error distribution"),
    ]:
        shown = group if kind == "time" else group[group.budget_ms == cap]
        footer = base_footer + "     /     " + coverage(shown)
        n = len(solvers)
        size = len(budgets) if kind == "time" else group[kind].nunique() if kind != "error" else 1
        width = max(13, min(32, 0.16 * n * size))
        height = 6.25 + 0.32 * math.ceil(n / (3 if kind == "error" else 5))
        fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True)
        fig.subplots_adjust(left=0.065, right=0.98, top=0.80, bottom=1 - 4.45 / height, wspace=0.09)
        fig.suptitle(
            f"{TITLES[obj]}   /   {'up to ' if kind == 'time' else ''}{cap:g} ms per start",
            fontsize=16,
            fontweight="bold",
            y=0.96,
        )
        dist = kind == "error"
        if not dist:
            table = rates(shown, [] if kind == "time" else [kind]).droplevel("objective")
        for ax, level in zip(axes, LEVELS, strict=True):
            ax.set_title(level.title(), loc="left", fontsize=13)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e0e6ed")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_ylim(0, 103)
            ax.set_yticks(range(0, 101, 20))
            if ax == axes[0]:
                ax.set_ylabel(
                    "Scheduled share at or below error (%)" if dist else "Success rate (%)"
                )
            if dist:
                recovery = obj == "recovery"
                ax.set_xscale("symlog", linthresh=1e-12)
                ax.set_xlabel(
                    "Worst aligned error / allowed error"
                    if recovery
                    else "Excess loss / max(|R|, 10⁻¹² × loss scale)"
                )
                if recovery:
                    ax.axvline(1, ls=":", color="grey")
                for solver, g in shown.groupby("solver"):
                    g = g.sort_values(f"error_{level}")
                    x = g[f"error_{level}"].to_numpy()
                    weights = (
                        100 / g.problem.nunique() / g.groupby("problem").start.transform("size")
                    )
                    valid = np.isfinite(x)
                    y = weights.cumsum().to_numpy()
                    ax.step(
                        x[valid],
                        y[valid],
                        where="post",
                        color=color(solver),
                        lw=1.7,
                        marker=".",
                        ms=4,
                    )
                    passed = 100 * g.groupby("problem")[level].mean().mean()
                    ax.plot([], [], color=color(solver), label=f"{solver} {passed:.0f}%")
                ax.set_xlim(left=0)
                ticks = ax.get_xticks()
                ax.set_xticks(ticks[:: max(1, math.ceil(len(ticks) / 8))])
                ax.tick_params(axis="x", labelsize=8)
            elif kind == "time":
                ax.set_xscale("log")
                ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
                ax.minorticks_off()
                ax.set_xlabel(label)
                for i, solver in enumerate(solvers):
                    vals = table.loc[solver, level].reindex(budgets)
                    ax.scatter(
                        budgets,
                        100 * vals,
                        marker="os^DvP<X>"[i % 9],
                        facecolors="none",
                        edgecolors=color(solver),
                        s=40 + 12 * (i % 5),
                        clip_on=False,
                        label=solver,
                    )
            else:
                for i, solver in enumerate(solvers):
                    vals = table.loc[(solver, cap), level]
                    labels, values = vals.index, vals.values
                    x = np.arange(len(labels))
                    step = 0.85 / n
                    ax.bar(
                        x + (i - (n - 1) / 2) * step,
                        100 * np.array(values),
                        step * 0.93,
                        color=color(solver),
                    )
                ax.set_xticks(x, labels, rotation=15 if kind == "dataset" else 0)
                ax.set_xlabel(label)
        if dist:
            footer = (
                ("Zero includes improvements. " if obj != "recovery" else "")
                + "Missing mass represents failures or unavailable errors. Legend shows pass rates.\n"
                + footer
            )
            for ax in axes:
                ax.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.22),
                    ncol=3,
                    frameon=False,
                    fontsize=8,
                )
        else:
            fig.legend(
                handles=axes[0].get_legend_handles_labels()[0]
                if kind == "time"
                else [Patch(color=color(s), label=s) for s in solvers],
                ncol=5,
                loc="upper center",
                bbox_to_anchor=(0.5, 1 - 5.15 / height),
                frameon=False,
                fontsize=9,
            )
        fig.text(0.5, 0.025, footer, ha="center", fontsize=9, linespacing=1.6, color="#354459")
        fig.savefig(out / f"{obj}_{kind}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
