"""Evidence to register: bin each archived case, compare symbfitrs with each competitor per
cell and apply the status policy in ``docs/competitive/taxonomy.toml``.

``extract`` keeps one line per (suite, problem, start, solver) from a ``benchmark-charts``
artifact's ``results/<suite>_rust/records.csv``: the time to each suite's loose and strict
target (blank when not reached within the cap) and whether the solver ran, failed, or cannot
express the problem. Everything here is a pure function of the taxonomy and evidence files.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from .competitors import home_row, is_strong
from .experiments import CASE_COLS

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docs" / "competitive"
DOC = ROOT / "docs" / "competitive-advantage.md"
ORDER = ["disadvantage", "unsettled", "mixed", "parity", "advantage"]  # least favourable first
RANK = {
    s: i for i, s in enumerate([*ORDER, "unsolved", "unsupported", "unverified"])
}  # sort key, worst first
SYMBOL = {"advantage": "▲", "parity": "●", "disadvantage": "▼", "mixed": "◆", "unsettled": "≈", "n/a": "—",
          "unsupported": "✕", "unverified": "?"}  # fmt: skip
FILL = {"advantage": "#2166ac", "parity": "#d9d9d9", "disadvantage": "#b2182b", "mixed": "#f4a582", "unsettled": "#f3e3a3",
        "unsupported": "#8073ac", "unverified": "#ffffff", "n/a": "#f2f2f2"}  # fmt: skip
INK = {
    "advantage": "#ffffff",
    "disadvantage": "#ffffff",
    "unsupported": "#ffffff",
    "n/a": "#999999",
}
CASE_KEY = ["suite", "problem", "start"]
# The objectives of PR #236, in reading order, then evidence from before it.
LEGACY = "loss"
OBJECTIVES = {
    "recovery": "Parameter recovery (known generating parameters)",
    "fixed": "Fixed reference loss (certified, published or known zero)",
    "competitive": "Best found in the same experiment (uncertified)",
    LEGACY: "Loss target only (evidence from before the objective split)",
}


def taxonomy() -> dict:
    return tomllib.loads((BASE / "taxonomy.toml").read_text())


def extract(results: Path, out: Path, tax: dict) -> None:
    """Cases from a sweep artifact: a scored comparison (#236) when it holds one, else the
    per-suite ``records.csv`` time-to-target files of the earlier protocol."""
    scored = results / "comparison" / "checkpoints.csv"
    if scored.exists():
        from . import checkpoints

        checkpoints.write(checkpoints.cases(scored, tax["datasets"]), out)
        return
    patterns = tax["unsupported"]["patterns"]
    frames = []
    for csv in sorted(results.glob("*_rust/records.csv")):
        d = pd.read_csv(csv, low_memory=False)
        targets = sorted(
            {c[4:] for c in d.columns if c.startswith("ttt_")}, key=float, reverse=True
        )
        err = d["error"].fillna("").astype(str)
        unsup = err.str.contains("|".join(map(re.escape, patterns)))
        d["outcome"] = np.where(unsup, "unsupported", np.where(err != "", "error", "ran"))
        d["ttt_loose"], d["ttt_strict"] = d[f"ttt_{targets[0]}"], d[f"ttt_{targets[-1]}"]
        d["suite"] = csv.parent.name.removesuffix("_rust")
        frames.append(d[CASE_COLS])
    cases = pd.concat(frames).sort_values(["suite", "problem", "start", "solver"])
    text = cases.to_csv(index=False, float_format="%.4g", lineterminator="\n")
    with out.open("wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as fh:
        fh.write(text.encode())  # no name or time in the header: byte-identical reruns


def bin_label(lo: int, hi: int, kind: str = "p") -> str:
    if kind == "np":  # observations per parameter, right-closed (lo, hi]
        return f"n:p ≤ {hi}" if lo == 0 else f"n:p > {lo}" if hi == 0 else f"n:p {lo}–{hi}"
    return f">{lo - 1:,}" if hi == 0 else f"{lo:,}–{hi:,}"


def bin_of(values: pd.Series, bins: list[list[int]], kind: str = "p") -> pd.Series:
    out = pd.Series(pd.NA, index=values.index, dtype="object")
    for lo, hi in bins:
        inside = (values > lo) if kind == "np" else (values >= lo)
        if hi:
            inside &= values <= hi
        out[inside & out.isna()] = bin_label(lo, hi, kind)
    return out


def row_of(cases: pd.DataFrame, rows: list[dict]) -> pd.Series:
    out = pd.Series(pd.NA, index=cases.index, dtype="object")
    for row in rows:
        for m in row.get("match", []):
            hit = cases.suite.eq(m["suite"])
            if "models" in m:
                hit &= cases.model.isin(m["models"])
            if "dataset" in m:
                hit &= cases.dataset.eq(m["dataset"])
            out[hit & out.isna()] = row["id"]
    return out


def status_of(succ: int, time: int) -> str:
    if succ * time < 0:
        return "mixed"
    s = succ or time
    return "advantage" if s > 0 else "disadvantage" if s < 0 else "parity"


def compare(cell: pd.DataFrame, comp: pd.DataFrame, col: str, policy: dict, rng) -> dict:
    """symbfitrs (``cell``) against one competitor on the same cases, within the cap."""
    m = cell.merge(comp, on=CASE_KEY, how="left", suffixes=("", "_c"))
    if m.outcome_c.isna().all():
        return {}
    missing = m.outcome_c.isna()  # no record (e.g. watchdog): counted as not solved
    sup = m.outcome_c.ne("unsupported")
    cap = policy["cap_ms"]  # suites score to different caps; compare all at the common one
    s_ok, c_ok = m[col].le(cap), m[f"{col}_c"].le(cap) & sup
    both = s_ok & c_ok
    logr = np.log(np.maximum(m[f"{col}_c"], 1e-6) / np.maximum(m[col], 1e-6)).where(both, 0.0)
    g = pd.DataFrame({"n": 1, "sup": sup, "s_all": s_ok, "s_sup": s_ok & sup, "c": c_ok,
                      "both": both, "logr": logr, "problem": m.problem}).groupby("problem").sum()  # fmt: skip
    t = g.sum()
    w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=policy["bootstrap"])
    with np.errstate(invalid="ignore", divide="ignore"):
        d_b = 100 * (w @ (g.s_sup - g.c).to_numpy()) / (w @ g.sup.to_numpy())
        r_b = np.exp((w @ g.logr.to_numpy()) / (w @ g.both.to_numpy()))
    out = dict(problems=len(g), cases=int(t.n), unsupported_share=1 - t.sup / t.n, missing_share=missing.mean(),
               success_symbfitrs=t.s_all / t.n, success_competitor=t.c / t.n)  # fmt: skip
    if t.sup:
        out |= dict(success_symbfitrs_supported=t.s_sup / t.sup, success_competitor_supported=t.c / t.sup,
                    delta_pp=100 * (t.s_sup - t.c) / t.sup, **ci("delta", d_b))  # fmt: skip
    if t.both >= policy["min_paired_cases"]:
        out |= dict(time_ratio=math.exp(t.logr / t.both), **ci("ratio", r_b))
    if out["unsupported_share"] >= policy["unsupported_share"]:
        out["status"] = "unsupported"
    elif out["problems"] < policy["min_problems"]:
        out["status"] = "unverified"
    elif t.s_all + t.c == 0:  # nothing to compare: not a tie
        out["status"] = "unsolved"
    else:
        succ = direction(out, "delta_pp", "delta", 0, policy["success_margin_pp"])
        time = direction(out, "time_ratio", "ratio", 1, policy["time_band"])
        # Zero overlap can mean disjoint solves.
        thin = not succ and "time_ratio" not in out and (t.s_sup + t.c > 0)
        out["status"] = "unverified" if thin else status_of(succ, time)
    out["grade"] = "measured" if out["status"] != "unverified" else "thin"
    return out


def mem_compare(cell: pd.DataFrame, comp: pd.DataFrame, policy: dict, rng) -> dict:
    """Peak RSS: geometric mean of competitor / symbfitrs over cases both measured."""
    m = cell.merge(comp, on=CASE_KEY, suffixes=("", "_c")).dropna(subset=["rss_mib", "rss_mib_c"])
    if m.empty:
        return {}
    g = m.assign(logr=np.log(m.rss_mib_c / m.rss_mib), n=1).groupby("problem")[["logr", "n"]].sum()
    w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=policy["bootstrap"])
    r = math.exp(g.logr.sum() / g.n.sum())
    out = dict(problems=len(g), cases=int(g.n.sum()), rss_ratio=r,
               rss_symbfitrs_mib=m.rss_mib.median(), rss_competitor_mib=m.rss_mib_c.median(),
               **ci("rss_ratio", np.exp((w @ g.logr.to_numpy()) / (w @ g.n.to_numpy()))))  # fmt: skip
    if out["problems"] < policy["min_problems"]:
        out |= dict(status="unverified", grade="thin")
    else:
        mem = direction(out, "rss_ratio", "rss_ratio", 1, policy["time_band"])
        out |= dict(status=status_of(0, mem), grade="measured")
    return out


def direction(out: dict, key: str, interval: str, neutral: int, margin: float) -> int:
    """Require both a material difference and an interval excluding the null."""
    if key not in out:
        return 0
    lower = 1 / margin if neutral else -margin
    if out[key] >= margin and out[f"{interval}_lo"] > neutral:
        return 1
    if out[key] <= lower and out[f"{interval}_hi"] < neutral:
        return -1
    return 0


def ci(name: str, samples: np.ndarray) -> dict:
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return {f"{name}_lo": float(lo), f"{name}_hi": float(hi)}


def sweep_rows(tax: dict, src: dict, rows: list[dict] | None = None) -> list[dict]:
    """Every comparison in one evidence source. ``rows`` replaces the taxonomy's rows (split
    tables); each may name the ``home`` taxonomy row whose strong competitors it inherits."""
    pol, comps = tax["policy"], tax["competitors"]
    rows = rows or tax["row"]
    home = {r["id"]: r.get("home", r["id"]) for r in rows}
    cases = pd.read_csv(BASE / src["cases"], keep_default_na=True)
    if "objective" not in cases:  # earlier protocol: every suite scored to a loss target
        cases["objective"] = LEGACY
    cases["row"] = row_of(cases, rows)
    cases = cases[cases.row.notna()]
    cases["p_bin"] = bin_of(cases.p, pol["p_bins"])
    cases["np_bin"] = bin_of(cases.m / cases.p, pol["np_bins"], "np")
    mine = cases[cases.solver.eq("symbfitrs")]
    pol = pol | {"cap_ms": src.get("cap_ms", pol["cap_ms"])}  # experiments run to their own cap
    iface = src.get("interface", {})  # per competitor, "*" default; absent: the usual interface
    iface = iface if isinstance(iface, dict) else {"*": iface}
    by_solver = {k: g for k, g in cases.groupby(["row", "objective", "solver"], sort=False)}
    views = [("p", "loose"), ("p", "strict"), ("np", "strict")]
    if "rss_mib" in cases and src.get("memory", True):
        views.insert(0, ("p", ""))
    out = []
    for kind, target in views:
        view = "runtime" if target else "memory"
        col = f"ttt_{target}" if target else "rss_mib"
        fields = [*CASE_KEY, "outcome", col] if target else [*CASE_KEY, col]
        for (row, obj, b), cell in mine.groupby(["row", "objective", f"{kind}_bin"], sort=True):
            rng = np.random.default_rng(0)
            for c in comps:
                other = by_solver.get((row, obj, c))
                if other is None:
                    continue
                if target:
                    # A source's `retimed` rows: above that p its times no longer count.
                    timed = cell[cell.p <= src.get("retimed", {}).get(row, np.inf)]
                    if timed.empty:
                        continue
                    res = compare(timed, other[fields], col, pol, rng)
                    # A source with a second clock (first hit) only claims what both agree on.
                    first = f"first_{target}"
                    if res and first in timed:
                        known = timed[timed[col].isna() | timed[first].notna()]
                        alt = compare(known.assign(**{col: known[first]}),
                                      other.assign(**{col: other[first]})[fields], col, pol,
                                      np.random.default_rng(0))  # fmt: skip
                        if alt and alt["status"] != res["status"]:
                            res["status"] = "unsettled"
                else:
                    res = mem_compare(cell, other[fields], pol, rng)
                if res:
                    # Speed comparisons the source says its timing can't settle.
                    if (
                        target
                        and res["status"] != "unsolved"  # no solve, so no speed to settle
                        and b in src.get("unsettled", {}).get(kind, [])
                        and is_strong(
                            tax, home[row], c, iface.get(c, iface.get("*", comps[c]["interface"]))
                        )
                    ):
                        res["status"] = "unsettled"
                    interface = iface.get(c, iface.get("*", comps[c]["interface"]))
                    strong = is_strong(tax, home[row], c, interface)
                    out.append(dict(view=view, row=row, objective=obj, bin_kind=kind, bin=b, target=target,
                                    competitor=c, interface=interface, strong=strong, **res,
                                    **meta(src)))  # fmt: skip
    return out


def meta(src: dict) -> dict:
    return {k: src[k] for k in ("url", "date", "symbfitrs", "hardware", "caveat")} | {
        "source": src["id"]
    }


def read_pilot(path: Path) -> list[dict]:
    recs = []
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            recs.append(json.loads(line))
        elif line.startswith("peak_rss_kib=") and recs:
            recs[-1]["rss_mib"] = int(line.split()[0].split("=")[1]) / 1024
    return recs


def pilot_rows(tax: dict, src: dict, recs: list[dict]) -> list[dict]:
    pol = tax["policy"]
    out = []
    for p in sorted({r["p"] for r in recs}):
        at = {r["solver"]: r for r in recs if r["p"] == p}
        s = at.pop("symbfitrs")
        ts = s["time_to_target_s"][src["target"]]
        bins = {"p": bin_of(pd.Series([p]), pol["p_bins"])[0],
                "np": bin_of(pd.Series([s["n"] / p]), pol["np_bins"], "np")[0]}  # fmt: skip
        for c, r in sorted(at.items()):
            tc = r["time_to_target_s"][src["target"]]
            succ = (ts is not None) - (tc is not None)
            ratio = tc / ts if tc and ts else None
            band = pol["time_band"]
            time = 0 if ratio is None else (ratio >= band) - (ratio <= 1 / band)
            rss = r["rss_mib"] / s["rss_mib"]
            status = "unsolved" if ts is None and tc is None else status_of(succ, time)
            mem = (rss >= band) - (rss <= 1 / band)
            for kind, b in bins.items():
                common = dict(row=src["row"], objective=LEGACY, bin_kind=kind, bin=b, target=src["target"], competitor=c,
                              interface=src["interface"], problems=1, cases=1, grade="pilot", p=p,
                              strong=is_strong(tax, src["row"], c, src["interface"]),
                              **meta(src))  # fmt: skip
                out.append(common | dict(view="runtime", status=status, time_ratio=ratio,
                                         seconds_symbfitrs=ts, seconds_competitor=tc))  # fmt: skip
                if kind == "p":
                    out.append(common | dict(view="memory", status=status_of(0, mem), rss_ratio=rss,
                                             rss_symbfitrs_mib=s["rss_mib"], rss_competitor_mib=r["rss_mib"]))  # fmt: skip
    return out


def least_favourable(reg: pd.DataFrame, per_competitor: bool = False) -> pd.DataFrame:
    """One status per cell (or per cell and competitor, worst first within each cell): decisive
    comparisons first, the rest after (unsupported/unverified rank last within each). Strong
    comparisons are decisive; a weak one is decisive only when symbfitrs does not win it, since
    a handicapped competitor that wins is still evidence. A missing metric column ranks neutral."""
    col = lambda c, neutral: reg[c].fillna(neutral) if c in reg else neutral  # noqa: E731
    r = reg.assign(rank=reg.status.map(RANK), d=col("delta_pp", 0), t=col("time_ratio", 1),
                   m=col("rss_ratio", 1))  # fmt: skip
    r["strong"] = r["strong"].fillna(True).astype(bool) if "strong" in r else True
    r["decisive"] = r.status.isin(["disadvantage", "mixed"]) | r.strong
    r["w"] = ~r.decisive
    keys = ["view", "row", "objective", "bin_kind", "bin", "target"]
    return (
        r.sort_values(keys + ["w", "rank", "d", "t", "m", "competitor"])
        .groupby(keys + ["competitor"] * per_competitor, sort=False)
        .head(1)
    )


def release_sweep(tax: dict) -> dict:
    active = [s for s in tax["source"] if s.get("release") and not s.get("superseded_by")]
    if len(active) != 1:
        raise ValueError("Expected exactly one active release sweep in taxonomy.toml")
    return active[0]


def applications(tax: dict) -> dict:
    return {suite: (label, [{"suite": suite}]) for suite, label in tax["applications"].items()}


def split_cells(tax: dict, split: dict) -> pd.DataFrame:
    """Least-favourable strict-target status per (split row, p bin); ``split`` maps a row id to
    (label, match rules), replacing the taxonomy's rows."""
    src = release_sweep(tax)
    rows = [dict(id=k, match=m, home=home_row(tax, m)) for k, (_, m) in split.items()]
    reg = pd.DataFrame(sweep_rows(tax, src, rows))
    reg = reg[(reg.view == "runtime") & (reg.bin_kind == "p") & (reg.target == "strict")]
    return verdicts(least_favourable(reg)).drop(columns=["rank", "d", "t", "m", "w"])


def verdicts(top: pd.DataFrame) -> pd.DataFrame:
    """A cell's verdict is its least favourable decisive comparison; with none, ``weak_field``."""
    return top.assign(status=top.status.where(top.decisive, "weak_field"))
