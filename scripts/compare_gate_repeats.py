"""Summarise paired accuracy, speed and final-loss checks across repeated dev runs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nlfit_mde.rust_bridge.gate import MAIN_MS, score_gate


def compare(records, baseline, linear_columns=None):
    scored = score_gate(records)
    if linear_columns is not None:
        scored = scored[scored.feat_n_linear.eq(linear_columns) & scored.feat_work_sep.notna()]
    rows = []
    keys = ["problem", "start"]
    hit = f"ok_{MAIN_MS:g}"
    base = scored[scored.solver == baseline].set_index(keys).sort_index()
    if base.empty:
        raise ValueError(f"{records}: no {baseline} records")
    for solver, data in scored.groupby("solver"):
        other = data.set_index(keys).sort_index()
        if not other.index.equals(base.index):
            raise ValueError(f"{records}: {solver} and {baseline} have different cases")
        both = base[hit] & other[hit] & base.ttt.gt(0) & other.ttt.gt(0)
        delta = (other[hit].astype(int) - base[hit].astype(int)).groupby(base.suite).mean()
        completed = base.status.ne("deadline") & other.status.ne("deadline")
        rows.append(
            {
                "policy": solver,
                "5 ms %": 100 * other[hit].groupby(base.suite).mean().mean(),
                "delta pp": 100 * delta.mean(),
                "min suite pp": 100 * delta.min(),
                "paired time ratio": np.exp(np.log(other.ttt[both] / base.ttt[both]).mean()),
                "median fit ms": other.elapsed_ms.median(),
                "rescued": (other[hit] & ~base[hit]).sum(),
                "lost": (base[hit] & ~other[hit]).sum(),
                "exact final loss": (completed & other.best_loss.eq(base.best_loss)).sum(),
                "both finished": completed.sum(),
                "triggered": other.events.map(
                    lambda ev: any(
                        label in ("phase-low-progress", "phase-rejected-steps") for _, label in ev
                    )
                ).sum(),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--baseline", default="rs_auto")
    parser.add_argument(
        "--linear-columns",
        type=int,
        help="limit scoring to projected problems with this many columns",
    )
    args = parser.parse_args()
    if any(not path.name.startswith("dev_") for path in args.records):
        parser.error("use dev gate results only")
    runs = [compare(path, args.baseline, args.linear_columns) for path in args.records]
    if any(not run.policy.equals(runs[0].policy) for run in runs[1:]):
        parser.error("repeat runs must include the same policies")
    stats = pd.concat(runs).groupby("policy")
    low, high = stats.min(), stats.max()
    out = pd.DataFrame(index=low.index)
    for col in low:
        digits = (
            3
            if col in ("paired time ratio", "median fit ms")
            else 2
            if "pp" in col or "%" in col
            else 0
        )
        left, right = (frame[col].map(f"{{:.{digits}f}}".format) for frame in (low, high))
        out[col] = left.where(left.eq(right), left + "–" + right)
    print(
        f"Against {args.baseline}, across {len(runs)} run(s); timing ratio uses shared 5 ms hits."
    )
    print(out.to_markdown())


if __name__ == "__main__":
    main()
