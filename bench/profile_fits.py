"""``python -m bench.profile_fits``: where the time of a fit goes, over the gate's timed cases.

Every case is compiled once, warmed, then fitted on one core in four ways, each repeated
``--calls`` times with medians kept:

* plain ``Model.fit``: the wall time a caller sees, and how much of it is Python overhead
  (wall minus the fit's own ``time_ms``). Only this one is free of measurement cost.
* ``timing=True``: the bind, estimators and solve phases.
* ``timing="split"``: the shares of the solve spent in model evaluation and linear algebra.
  Its clock reads lengthen small fits, so only shares are taken from it. It needs a build with
  the ``split`` feature; without one those two columns are empty.
* ``fit_with_history(timing=True)``: the share of the solve left after the case's target loss
  was first reached (with several starts, the winning start's history).

PSTR cases need a download (``python -m bench.fetch_pstr``) and are left out, with a note, when
it is missing. The other data comes from ``python -m bench.prepare``.

Table columns are medians in µs or means over cases of per-case shares in percent.
"""

import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from dataclasses import asdict

import numpy as np

import symbfitrs

from .gate import workload
from .gate.panel import load, resolve, stratum

# column: (heading, how cases are combined)
COLUMNS = {
    "wall_us": ("wall µs", statistics.median),
    "python_us": ("python µs", statistics.median),
    "python_pct": ("python %", statistics.fmean),
    "bind_us": ("bind µs", statistics.median),
    "estimators_us": ("estim. µs", statistics.median),
    "solve_us": ("solve µs", statistics.median),
    "model_pct": ("model % solve", statistics.fmean),
    "linalg_pct": ("linalg % solve", statistics.fmean),
    "after_pct": ("after target % solve", statistics.fmean),
}


def timed_cases(stage: str) -> tuple[list[dict], int]:
    """The gate's timed cases for ``stage``, and how many were left out for want of PSTR data."""
    ids = load()["stc" if stage == "stc" else "panel"]
    try:
        return resolve(ids), 0
    except FileNotFoundError as missing:
        if "PSTR" not in str(missing):
            raise
    suite = workload._suite

    def without_pstr(name, *args):
        return () if name == "pstr_investment" else suite(name, *args)

    workload._suite = without_pstr
    try:
        cases = workload._cases(compact=True, empirical_compact=True)
        cases += workload._piecewise_cases()
        rows = [asdict(case) for case in cases] + workload.noise_cases()
    finally:
        workload._suite = suite
    have = {row["id"] for row in rows}
    kept = [cid for cid in ids if cid in have]
    left_out = [cid for cid in ids if cid not in have]
    if any(not cid.startswith("pstr_investment/") for cid in left_out):
        raise ValueError(f"panel ids missing from the workload: {left_out[:5]}")
    return resolve(kept, rows), len(left_out)


def profile_case(case: dict, calls: int) -> dict:
    """One row of measurements for a gate workload case."""
    model = symbfitrs.compile(case["expr"], case["variables"], case["names"])
    x, y = np.array(case["x"]), np.array(case["y"])
    kw = {"p0": case["p0"], "weights": case["weights"], "budget_ms": case["budget_ms"]}
    model.fit(x, y, **kw)

    walls, pythons = [], []
    for _ in range(calls):
        start = time.perf_counter_ns()
        result = model.fit(x, y, **kw)
        wall = (time.perf_counter_ns() - start) / 1e3
        walls.append(wall)
        pythons.append(wall - result.time_ms * 1e3)
    row = {"id": case["id"], "wall_us": statistics.median(walls)}
    row["python_us"] = statistics.median(pythons)
    row["python_pct"] = 100 * statistics.median(p / w for p, w in zip(pythons, walls, strict=True))

    phases = [model.fit(x, y, timing=True, **kw).timing for _ in range(calls)]
    for name in ("bind", "estimators", "solve"):
        row[f"{name}_us"] = statistics.median(t[name] for t in phases) * 1e3

    splits = [model.fit(x, y, timing="split", **kw).timing for _ in range(calls)]
    for name in ("model", "linalg"):
        shares = [t[f"solve_{name}"] / t["solve"] for t in splits if f"solve_{name}" in t]
        row[f"{name}_pct"] = 100 * statistics.median(shares) if shares else None

    after = []
    for _ in range(calls):
        result = model.fit_with_history(x, y, timing=True, **kw)
        hit = np.nonzero(result.history_loss <= case["target_loss"])[0]
        if hit.size:
            left = 1 - result.history_ms[hit[0]] / result.timing["solve"]
            after.append(100 * max(left, 0.0))
    row["after_pct"] = statistics.median(after) if after else None
    return row


def summarise(rows: list[dict]) -> str:
    """A markdown table with one line per case family and one for all cases."""
    groups = defaultdict(list)
    for row in rows:
        groups[stratum(row["id"])].append(row)
    lines = [
        "| cases | n | " + " | ".join(head for head, _ in COLUMNS.values()) + " | reach target |",
        "| --- |" + " ---: |" * (len(COLUMNS) + 2),
    ]
    for name, group in [*sorted(groups.items()), ("all", rows)]:
        cells = []
        for key, (_, combine) in COLUMNS.items():
            values = [row[key] for row in group if row[key] is not None]
            cells.append(f"{combine(values):.1f}" if values else "–")
        reached = sum(row["after_pct"] is not None for row in group)
        lines.append(f"| {name} | {len(group)} | " + " | ".join(cells) + f" | {reached} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.profile_fits", description=__doc__)
    parser.add_argument("--stage", choices=("stc", "ltc"), default="ltc", help="gate case set")
    parser.add_argument("--every", type=int, default=1, help="take every Nth case")
    parser.add_argument("--calls", type=int, default=9, help="fits per measurement")
    parser.add_argument("--json", help="also write the per-case rows here")
    args = parser.parse_args(argv)
    if args.every < 1 or args.calls < 1:
        parser.error("--every and --calls must be at least 1")
    cases, left_out = timed_cases(args.stage)
    cases = cases[:: args.every]
    if hasattr(os, "sched_setaffinity"):  # one core, as in the gate
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
    rows = [profile_case(case, args.calls) for case in cases]
    if args.json:
        with open(args.json, "w") as out:
            json.dump(rows, out)
    print(f"symbfitrs {symbfitrs.__version__}, {args.stage} cases, {args.calls} fits each")
    if left_out:
        print(f"Left out {left_out} PSTR cases: run `python -m bench.fetch_pstr` to include them.")
    if rows and rows[0]["model_pct"] is None:
        print("No solve split: this build lacks the `split` feature (see the how-to).")
    print()
    print(summarise(rows))


if __name__ == "__main__":
    main()
