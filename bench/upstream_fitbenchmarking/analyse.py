"""Score FitBenchmarking checkpoint files: python analyse.py SETS_DIR"""

import collections
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


def chi(r):
    v = r.get("accuracy") if r else None
    return float(v) if v is not None and math.isfinite(float(v)) else math.inf


rows = collections.defaultdict(dict)  # (set, problem) -> solver -> result
for path in sorted(glob.glob(f"{sys.argv[1]}/*/checkpoint.json")):
    s = os.path.basename(os.path.dirname(path))
    s = (
        s.rsplit("__", 1)[0]
        if s.count("__") > 1 or s.endswith(("__main", "__aoclda", "__nlopt", "__ceres"))
        else s
    )
    try:
        blocks = json.loads(Path(path).read_text()).values()
    except ValueError:
        continue
    for block in blocks:
        for r in block["results"]:
            key, solver = (s, r["name"]), f"{r['software']}/{r['minimizer']}"
            if solver not in rows[key] or chi(r) < chi(rows[key][solver]):
                rows[key][solver] = r


def supported(res):
    return any(chi(r) < math.inf for k, r in res.items() if k.startswith("symbfitrs/"))


kept = {k: v for k, v in rows.items() if supported(v)}
print(f"\nfits (problem x start): {len(rows)} total, {len(kept)} symbfitrs can run")
print("by set:", dict(collections.Counter(k[0].split("__")[0] for k in kept)))
best = {k: min(chi(r) for r in v.values()) for k, v in kept.items()}
solvers = sorted({s for v in kept.values() for s in v})
broken = [s for s in solvers if not any(chi(v.get(s)) < math.inf for v in kept.values())]
solvers = [s for s in solvers if s not in broken]
print("never returned a result (excluded):", broken)


def solved(k, s, tol):
    return chi(kept[k].get(s)) <= best[k] * (1 + tol) + 1e-12


def rt(k, s):
    return float(kept[k][s]["runtime"])


for tol in (1e-4, 1e-1):
    print(f"\n=== solved = chi_sq within {tol:g} (relative) of the best any solver found ===")
    table = []
    for s in solvers:
        ok = [k for k in kept if solved(k, s, tol)]
        med = np.median([rt(k, s) for k in ok]) * 1e3 if ok else math.nan
        table.append((len(ok), -med, s, med))
    for n, _, s, med in sorted(table, reverse=True):
        print(
            f"{s:42s}{n:5d}/{len(kept)} {100 * n / len(kept):5.1f}%  median ms when solved {med:9.3f}"
        )

for us in ("symbfitrs/symbfitrs-default", "symbfitrs/symbfitrs-converge"):
    print(f"\n=== head to head, {us} (tol 1e-4): only-us / only-them / both (us faster) ===")
    for s in solvers:
        if s.startswith("symbfitrs/"):
            continue
        a = {k for k in kept if solved(k, us, 1e-4)}
        b = {k for k in kept if solved(k, s, 1e-4)}
        both = a & b
        fast = sum(rt(k, us) < rt(k, s) for k in both)
        print(f"{s:42s}{len(a - b):5d}{len(b - a):6d}{len(both):6d} ({fast})")

us = "symbfitrs/symbfitrs-converge"
lost = [k for k in kept if not solved(k, us, 1e-4)]
print(f"\n=== {len(lost)} fits {us} did not solve ===")
for k in sorted(lost):
    w = min(kept[k], key=lambda s: (chi(kept[k][s]), rt(k, s) if chi(kept[k][s]) < math.inf else 0))
    print(
        f"ours={chi(kept[k].get(us)):.3g} best={best[k]:.3g} {k[0]:24s}{k[1][:44]:46s} ours/best={chi(kept[k].get(us)) / best[k]:.4g}  best by {w}"
    )

print("\n=== fits with no finite result (crash, hang or unsupported), per solver ===")
for s in solvers:
    miss = [k for k in kept if not chi(kept[k].get(s)) < math.inf]
    if miss:
        print(
            f"{s:42s}{len(miss):4d}", dict(collections.Counter(k[0].split("__")[0] for k in miss))
        )
print("\n=== median speed ratio (their time / ours) on fits both solved, symbfitrs-default ===")
us = "symbfitrs/symbfitrs-default"
for s in solvers:
    both = [k for k in kept if solved(k, us, 1e-4) and solved(k, s, 1e-4)]
    if both and not s.startswith("symbfitrs/"):
        print(f"{s:42s}{np.median([rt(k, s) / rt(k, us) for k in both]):8.1f}x  n={len(both)}")
