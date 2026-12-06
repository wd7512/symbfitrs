"""Run a filtered subset of a suite through the installed package and compare per-problem
time-to-target with the merged ``minpack_rs`` records.

  uv run python analysis/subset_ttt.py <suite> [substr ...] [--repeat N]

The threshold/ref logic mirrors ``analysis/ttt_ratio.py`` so ratios are comparable with the
full census.

``--repeat N`` takes the minimum ttt across N runs, which is optimistic: the benchmark runs
each case once, so use ``--repeat 1`` for the acceptance census and interpret ``N > 1`` as a
best-case bound only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = "minpack_rs"
OURS = "symbfitrs"


def load(path: Path):
    meta = None
    fits = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "meta":
            meta = r
        elif r.get("type") == "fit":
            fits.append(r)
    return meta, fits


def ref_of(fits, pid):
    mode = given = best = None
    for f in fits:
        if f.get("problem") != pid:
            continue
        mode = f.get("ref_mode")
        given = f.get("ref_loss")
        bl = f.get("best_loss")
        if bl is not None:
            best = bl if best is None else min(best, bl)
    if mode == "none":
        return 0.0
    if mode == "given":
        return float(given) if given is not None else 0.0
    if mode == "best_found":
        return best if best is not None else 0.0
    if mode == "given_or_best":
        if given is not None and best is not None:
            return min(float(given), best)
        return best if best is not None else (float(given) if given is not None else 0.0)
    return 0.0


def tol_of(f, target, mode, floor, ref, loss0):
    if mode == "absolute":
        return target
    if mode == "relative":
        return target * max(ref, floor)
    if mode == "reduction":
        if loss0 is None:
            return float("inf")
        return target * max(loss0 - ref, 0.0)
    return target


def ttt(f, threshold, cap):
    for ti, li in zip(f.get("hist_t_ms") or [], f.get("hist_loss") or []):
        if li <= threshold and ti <= cap:
            return ti
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("substr", nargs="*")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()

    d = ROOT / "results" / f"{args.suite}_rust"
    doc = json.loads((d / "problems.json").read_text())
    probs = [pb for pb in doc["problems"] if not args.substr or any(s in pb["pid"] for s in args.substr)]
    if not probs:
        raise SystemExit("no matching problems")
    cfg = doc["meta"].get("config", {})
    budgets = cfg.get("budgets_ms", [1.0, 5.0, 10.0, 25.0])
    cap = max(budgets) if budgets else 25.0
    mode = cfg.get("success", "absolute")
    targets = cfg.get("targets", [1e-5])
    target = targets[0]
    floor = cfg.get("relative_floor", 1e-20)

    subset = ROOT / "results" / "_subset"
    subset.mkdir(parents=True, exist_ok=True)
    problems_json = subset / f"{args.suite}.json"
    problems_json.write_text(json.dumps({"meta": doc["meta"], "problems": probs}, allow_nan=False))

    from bench.fitter.run import bench_package

    _, merged_all = load(d / "records.jsonl")
    # The benchmark's reference is fixed from the full merged run (all solvers); do not
    # recompute it from the new fits, or the threshold moves with our own best_loss.
    merged_ref = {}
    for f in merged_all:
        bl = f.get("best_loss")
        if bl is not None:
            merged_ref[f["problem"]] = min(merged_ref.get(f["problem"], float("inf")), bl)
    base_all = merged_all
    base_by_case = {}
    for f in base_all:
        if f["solver"] == BASE:
            base_by_case.setdefault((f["problem"], f.get("start")), []).append(f)

    runs = []
    for rep in range(args.repeat):
        out = subset / f"{args.suite}_{rep}.jsonl"
        bench_package(problems_json, out, budgets, seed=42 + rep)
        _, fits = load(out)
        runs.append(fits)

    # Compare per (problem, start) so the reduction threshold uses that case's own loss0.
    by_case = {}
    for run in runs:
        for f in run:
            by_case.setdefault((f["problem"], f.get("start")), []).append(f)

    rows = []
    for (pid, start), allf in sorted(by_case.items()):
        bf = base_by_case.get((pid, start), [])
        if not bf:
            continue
        ref = merged_ref.get(pid, ref_of(bf + allf, pid))
        loss0 = allf[0].get("loss0")
        thr = ref + tol_of(allf[0], target, mode, floor, ref, loss0)
        bt = [ttt(f, thr, cap) for f in bf]
        ot = [ttt(f, thr, cap) for f in allf]
        bt = [x for x in bt if x is not None]
        ot = [x for x in ot if x is not None]
        bttt = min(bt) if bt else None
        ottt = min(ot) if ot else None
        be = min(f["elapsed_ms"] for f in bf)
        oe = min(f["elapsed_ms"] for f in allf)
        ratio = (bttt / ottt) if (bttt and ottt) else (math.inf if (bttt is None and ottt) else None)
        rows.append((f"{pid}[{start}]", "", bttt, ottt, ratio, be, oe))

    slow = [r for r in rows if r[4] is not None and math.isfinite(r[4]) and r[4] < 1.1]
    nohit = [r for r in rows if r[4] is None]
    missing = [r for r in rows if r[4] is not None and not math.isfinite(r[4])]
    print(f"{args.suite}: {len(rows)} matched, {len(slow)} slow (<1.1), {len(nohit)} both-no-hit, {len(missing)} base-no-hit")
    rs = [r[4] for r in rows if r[4] is not None and math.isfinite(r[4])]
    if rs:
        rs_sorted = sorted(rs)
        med = rs_sorted[len(rs_sorted) // 2]
        geo = math.exp(sum(math.log(x) for x in rs if x > 0) / len([x for x in rs if x > 0]))
        print(f"  ttt ratio: median {med:.2f}x  geomean {geo:.2f}x  max {max(rs):.2f}x")
    print(f"{'problem':46s} {'base':>9s} {'ours':>9s} {'ratio':>7s} {'b_ms':>8s} {'o_ms':>8s}")
    for pid, model, bt, ot, ratio, be, oe in sorted(rows, key=lambda r: (r[4] is None, r[4] if r[4] else 9e9)):
        bs = "none" if bt is None else f"{bt:.4f}"
        os_ = "none" if ot is None else f"{ot:.4f}"
        rr = "inf" if (ratio is not None and not math.isfinite(ratio)) else ("n/a" if ratio is None else f"{ratio:.2f}")
        print(f"{pid[:46]:46s} {bs:>9s} {os_:>9s} {rr:>7s} {be:8.4f} {oe:8.4f}")


if __name__ == "__main__":
    main()
