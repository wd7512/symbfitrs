"""Score the checkpoints run.py wrote. Solved: chi-squared within 1e-4 of the best found."""

import collections
import glob
import json
import math

import numpy as np

US = "symbfitrs/symbfitrs-default"


def load(kind):
    rows = collections.defaultdict(dict)  # (problem file, fit) -> solver -> result
    for path in glob.glob(f"{kind}/*/checkpoint.json"):
        try:
            with open(path) as f:
                blocks = json.load(f).values()
        except ValueError:  # cut off while being written
            continue
        for block in blocks:
            for r in block["results"]:
                key = path.split("/")[1].split("@")[0], r["name"]
                rows[key][f"{r['software']}/{r['minimizer']}"] = r
    return rows


def chi(r):
    v = r.get("accuracy") if r else None
    return float(v) if v is not None and math.isfinite(float(v)) else math.inf


for kind, title, time in [
    ("scores", "FitBenchmarking as shipped (mean of 3 runs)", lambda r: r["runtime"]),
    ("timing", "Fresh start (fastest of 5 runs)", lambda r: min(r["runtimes"])),
]:
    rows = load(kind)
    ours = {k: v for k, v in rows.items() if chi(v.get(US)) < math.inf}
    best = {k: min(map(chi, v.values())) for k, v in ours.items()}
    solved = collections.defaultdict(set)
    for k, v in ours.items():
        for s, r in v.items():
            if chi(r) <= best[k] * (1 + 1e-4) + 1e-12:
                solved[s].add(k)
    print(f"\n## {title}: {len(ours)} fits symbfitrs can run")
    print(f"{'solver':36}solved  their time / ours (median)  we are faster on")
    for s in sorted({s for v in ours.values() for s in v}, key=lambda s: -len(solved[s])):
        both = solved[s] & solved[US]
        q = [time(ours[k][s]) / time(ours[k][US]) for k in both]
        ours_too = s.startswith("symbfitrs/")
        speed = (
            f"{np.median(q):10.1f}x{sum(x > 1 for x in q):25}/{len(q)}"
            if q and not ours_too
            else ""
        )
        print(f"{s:36}{len(solved[s]):6}{speed}")
    print("\nNot solved by symbfitrs (ours / best chi-squared):")
    for k in sorted(set(ours) - solved[US]):
        print(f"  {k[1][:60]:62}{chi(ours[k][US]):.4g} / {best[k]:.4g}")
    print(f"Fits symbfitrs cannot run: {sorted(k[1] for k in set(rows) - set(ours))}")
