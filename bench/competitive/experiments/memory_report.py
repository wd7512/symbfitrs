"""Tabulate and chart the runs of ``memory``: memory_report RUN_DIR OUT_DIR."""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOLVED = 1e-6  # final MSE over the variance of y; every problem here is noise-free
ROWS = {  # chart rows: scenario -> label
    "large_dense/tanh_sin/p500/n2000": "Dense, 500 parameters",
    "large_dense/tanh_sin/p2000/n8000": "Dense, 2,000 parameters",
    "mixture/exp_mixture/p1000/n4000": "Exponential mixture, 1,000 parameters",
    "large_n/exp_mixture/p4/n10000000": "4 parameters, 10 million points",
    "large_n/coupled_tanh/p32/n1000000": "32 parameters, 1 million points",
    "sparse/local_peaks/p2000": "Sparse peaks, 2,000 parameters",
    "queue/small_500_fits/4_threads": "Queue: 500 small fits, 4 threads",
    "queue/dense_p100_64_fits/4_threads": "Queue: 64 fits of 100 parameters",
    "queue/dense_p500_16_fits/4_threads": "Queue: 16 fits of 500 parameters",
}
SERIES = {  # label -> (solvers, colour, marker)
    "symbfitrs": (("symbfitrs",), "#2a78d6", "o"),
    "Ceres": (("ceres_rs_chol",), "#eb6834", "s"),
    "MINPACK": (("minpack_rs",), "#1baf7a", "^"),
    "SciPy LM": (("scipy_lm", "scipy_pool"), "#eda100", "D"),
    "SciPy L-BFGS-B": (("scipy_l_bfgs",), "#e87ba4", "v"),
    "Specialist (VarPro or sparse)": (
        ("vp_lapack", "ceres_sparse", "scipy_trf_sparse"),
        "#008300",
        "P",
    ),
}


def summarise(run: Path) -> list[dict]:
    rows = []
    for path in sorted(run.glob("*.json")):
        d = json.loads(path.read_text())
        for solver, reps in d["solvers"].items():
            row = dict(scenario=d["scenario"], solver=solver, reps=len(reps))
            if "error" in reps[0]:
                row["solved"] = "no result: " + reps[0]["error"].splitlines()[-1][:80]
            else:
                for key in ("extra", "footprint", "data", "total", "seconds"):
                    row[key] = round(statistics.median(r[key] for r in reps), 2)
                fits = reps[0]["relative"]
                row["solved"] = f"{sum(v <= SOLVED for v in fits)}/{len(fits)}"
            rows.append(row)
    return rows


def chart(rows: list[dict], out: Path) -> None:
    by = {(r["scenario"], r["solver"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(11, 6.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for i, scenario in enumerate(ROWS):
        for k, (label, (solvers, colour, marker)) in enumerate(SERIES.items()):
            for solver in solvers:
                r = by.get((scenario, solver))
                if r is None or "extra" not in r:
                    continue
                solved, fits = map(int, r["solved"].split("/"))
                ax.plot(max(r["extra"], 0.3), i + (k - 2.5) * 0.11, marker, ms=8, mec=colour,
                        mew=1.5, mfc=colour if solved >= 0.9 * fits else "none",
                        label=label)  # fmt: skip
    ax.set_xscale("log")
    ax.set_yticks(range(len(ROWS)), ROWS.values())
    ax.invert_yaxis()
    for i in range(len(ROWS) - 1):
        ax.axhline(i + 0.5, color="#e6e5e1", lw=0.8)
    ax.grid(axis="x", color="#e6e5e1", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Peak memory added by the fit, MiB (log scale; lower is better)")
    handles = dict(zip(*reversed(ax.get_legend_handles_labels()), strict=True))
    ax.legend([handles[s] for s in SERIES], SERIES, ncols=3, frameon=False,
              loc="lower left", bbox_to_anchor=(-0.02, 1.0))  # fmt: skip
    fig.text(
        0.01,
        0.012,
        "symbfitrs 0.5.1. Hollow marker: did not solve. Excludes each "
        "library's import footprint and the input data.",
        fontsize=9,
        color="#52514e",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out, dpi=160)


if __name__ == "__main__":
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = summarise(run)
    keys = [
        "scenario",
        "solver",
        "reps",
        "extra",
        "footprint",
        "data",
        "total",
        "seconds",
        "solved",
    ]
    with (out / "memory.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    chart(rows, out / "memory.png")
