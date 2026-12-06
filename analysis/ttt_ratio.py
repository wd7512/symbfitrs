"""Per-problem time-to-target ratio analysis: base (minpack_rs) / ours (symbfitrs).

ttt = first elapsed time at which the compressed loss history reaches threshold = ref + tol,
capped at the largest budget. ratio = base.ttt / ours.ttt. ratio >= 1.1 => we are faster;
ratio < 1.1 => minpack is faster (we are slow). Also reports problems with no ttt hit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ["nist_strd", "mgh", "fitbenchmarking", "sagefit_spb", "synthetic_scale", "stringer2019_gratings"]
BASE = "minpack_rs"
OURS = "symbfitrs"


def load(path: Path):
    meta = None
    fits = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["type"] == "meta":
            meta = r
        elif r["type"] == "fit":
            fits.append(r)
    return meta, fits


def ref_of(fits, pid):
    """Fixed reference: min best_loss over all fits of the problem (best_found), or given."""
    # determine ref_mode from the first fit of the problem
    mode = None
    given = None
    best = None
    for f in fits:
        if f["problem"] == pid:
            mode = f.get("ref_mode")
            given = f.get("ref_loss")
            bl = f.get("best_loss")
            if bl is not None:
                best = min(best, bl) if best is not None else bl
    # resolve ref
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
        l0 = loss0
        if l0 is not None:
            return target * max(l0 - ref, 0.0)
        return float("inf")
    return target


def ttt(f, threshold, cap):
    t = f.get("hist_t_ms") or []
    ls = f.get("hist_loss") or []
    for ti, li in zip(t, ls):
        if li <= threshold and ti <= cap:
            return ti
    return None  # no hit within cap


def main():
    total_slow = 0
    total_hits = 0
    for suite in SUITES:
        path = ROOT / "results" / f"{suite}_rust" / "records.jsonl"
        if not path.exists():
            print(f"{suite}: no merged records")
            continue
        meta, fits = load(path)
        cfg = meta.get("config", {}) if meta else {}
        mode = cfg.get("success", "absolute")
        targets = cfg.get("targets", [])
        budgets = cfg.get("budgets_ms", [])
        floor = cfg.get("relative_floor", 1e-20)
        cap = max(budgets) if budgets else max([1.0, 5.0, 10.0, 25.0])
        target = targets[0] if targets else 1e-5

        # group fits by problem
        by_pid = {}
        for f in fits:
            by_pid.setdefault(f["problem"], []).append(f)

        slow = 0
        no_hit = 0
        n = 0
        slow_models: dict[str, int] = {}
        for pid, fs in by_pid.items():
            ref = ref_of(fs, pid)
            # pick the target/mode from the first fit (they are per-problem consistent)
            f0 = fs[0]
            loss0 = f0.get("loss0")
            tol = tol_of(f0, target, mode, floor, ref, loss0)
            threshold = ref + tol
            # base ttt
            base_fits = [f for f in fs if f["solver"] == BASE]
            our_fits = [f for f in fs if f["solver"] == OURS]
            base_ttt = None
            for f in base_fits:
                bt = ttt(f, threshold, cap)
                if bt is not None:
                    base_ttt = min(base_ttt, bt) if base_ttt is not None else bt
            our_ttt = None
            for f in our_fits:
                ot = ttt(f, threshold, cap)
                if ot is not None:
                    our_ttt = min(our_ttt, ot) if our_ttt is not None else ot
            n += 1
            if base_ttt is None or our_ttt is None:
                no_hit += 1
                continue
            ratio = base_ttt / our_ttt
            if ratio < 1.1:
                slow += 1
        total_slow += slow
        total_hits += n - no_hit
        print(f"{suite}: {n} problems, {no_hit} no-ttt, {slow} slow (ratio<1.1)")

    print(f"TOTAL: {total_slow} slow problems, {total_hits} problems with a ttt hit")


if __name__ == "__main__":
    main()