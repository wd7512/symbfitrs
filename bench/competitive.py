"""The competitive advantage map (#291): an evidence register and its views.

  uv run python -m bench.competitive extract RESULTS_DIR OUT.csv.gz   # from a sweep artifact
  uv run python -m bench.competitive build            # register, runtime map SVG, doc blocks
  uv run python -m bench.competitive build --check    # exit 1 if anything is stale

``extract`` keeps one line per (suite, problem, start, solver) from a ``benchmark-charts``
artifact's ``results/<suite>_rust/records.csv``: the time to each suite's loose and strict
target (blank when not reached within the cap) and whether the solver ran, failed, or cannot
express the problem. ``build`` reads ``docs/competitive/taxonomy.toml`` and the evidence it
lists, compares symbfitrs with each fixed competitor per cell, and applies the policy there.
Everything it writes is a pure function of those files, so the map regenerates exactly.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs" / "competitive"
DOC = ROOT / "docs" / "competitive-advantage.md"
ORDER = ["disadvantage", "mixed", "parity", "advantage"]  # least favourable first
RANK = {s: i for i, s in enumerate([*ORDER, "unsupported", "unverified"])}  # sort key, worst first
SYMBOL = {"advantage": "▲", "parity": "●", "disadvantage": "▼", "mixed": "◆", "n/a": "—",
          "unsupported": "✕", "unverified": "?"}  # fmt: skip
FILL = {"advantage": "#2166ac", "parity": "#d9d9d9", "disadvantage": "#b2182b", "mixed": "#f4a582",
        "unsupported": "#8073ac", "unverified": "#ffffff", "n/a": "#f2f2f2"}  # fmt: skip
INK = {
    "advantage": "#ffffff",
    "disadvantage": "#ffffff",
    "unsupported": "#ffffff",
    "n/a": "#999999",
}
CASE_COLS = ["suite", "dataset", "model", "problem", "start", "p", "m", "solver", "outcome",
             "ttt_loose", "ttt_strict"]  # fmt: skip


def extract(results: Path, out: Path, patterns: list[str]) -> None:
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
    m = cell.merge(comp, on=["suite", "problem", "start"], how="left", suffixes=("", "_c"))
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
    else:
        dp, band, mpp = out["delta_pp"], policy["time_band"], policy["success_margin_pp"]
        succ = int(bool(dp >= mpp and out["delta_lo"] > 0)) - int(
            bool(dp <= -mpp and out["delta_hi"] < 0)
        )
        r = out.get("time_ratio", 1.0)
        time = int(bool(r >= band and out["ratio_lo"] > 1)) - int(
            bool(r <= 1 / band and out["ratio_hi"] < 1)
        )
        # undecided with both solving some cases but too few to time: thin, not parity
        thin = not succ and "time_ratio" not in out and t.both > 0
        out["status"] = "unverified" if thin else status_of(succ, time)
    out["grade"] = "measured" if out["status"] != "unverified" else "thin"
    return out


def mem_compare(cell: pd.DataFrame, comp: pd.DataFrame, policy: dict, rng) -> dict:
    """Peak RSS: geometric mean of competitor / symbfitrs over cases both measured."""
    m = cell.merge(comp, on=["suite", "problem", "start"], suffixes=("", "_c")).dropna(
        subset=["rss_mib", "rss_mib_c"]
    )
    if m.empty:
        return {}
    g = m.assign(logr=np.log(m.rss_mib_c / m.rss_mib), n=1).groupby("problem")[["logr", "n"]].sum()
    w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=policy["bootstrap"])
    r = math.exp(g.logr.sum() / g.n.sum())
    out = dict(problems=len(g), cases=int(g.n.sum()), rss_ratio=r,
               rss_symbfitrs_mib=m.rss_mib.median(), rss_competitor_mib=m.rss_mib_c.median(),
               **ci("rss_ratio", np.exp((w @ g.logr.to_numpy()) / (w @ g.n.to_numpy()))))  # fmt: skip
    band = policy["time_band"]
    if out["problems"] < policy["min_problems"]:
        out |= dict(status="unverified", grade="thin")
    else:
        mem = int(r >= band and out["rss_ratio_lo"] > 1) - int(
            r <= 1 / band and out["rss_ratio_hi"] < 1
        )
        out |= dict(status=status_of(0, mem), grade="measured")
    return out


def ci(name: str, samples: np.ndarray) -> dict:
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return {f"{name}_lo": float(lo), f"{name}_hi": float(hi)}


def sweep_rows(tax: dict, src: dict) -> list[dict]:
    pol, comps = tax["policy"], tax["competitors"]
    cases = pd.read_csv(BASE / src["cases"], keep_default_na=True)
    cases["row"] = row_of(cases, tax["row"])
    cases = cases[cases.row.notna()]
    cases["p_bin"] = bin_of(cases.p, pol["p_bins"])
    cases["np_bin"] = bin_of(cases.m / cases.p, pol["np_bins"], "np")
    mine = cases[cases.solver.eq("symbfitrs")]
    pol = pol | {"cap_ms": src.get("cap_ms", pol["cap_ms"])}  # experiments run to their own cap
    iface = src.get("interface", {})  # per competitor, "*" default; absent: the usual interface
    iface = iface if isinstance(iface, dict) else {"*": iface}
    out = []
    if "rss_mib" in cases:
        for (row, b), cell in mine.groupby(["row", "p_bin"], sort=True):
            rng = np.random.default_rng(0)
            for c in comps:
                other = cases[cases.solver.eq(c) & cases.row.eq(row)]
                res = mem_compare(cell, other[["suite", "problem", "start", "rss_mib"]], pol, rng)
                if res:
                    out.append(dict(view="memory", row=row, bin_kind="p", bin=b, target="",
                                    competitor=c, **res, **meta(src),
                                    **pick(iface, c)))  # fmt: skip
    for kind in ("p", "np"):
        for target in ("loose", "strict") if kind == "p" else ("strict",):
            col = f"ttt_{target}"
            for (row, b), cell in mine.groupby(["row", f"{kind}_bin"], sort=True):
                rng = np.random.default_rng(0)
                for c in comps:
                    other = cases[cases.solver.eq(c) & cases.row.eq(row)]
                    res = compare(
                        cell, other[["suite", "problem", "start", "outcome", col]], col, pol, rng
                    )
                    if res:
                        out.append(dict(view="runtime", row=row, bin_kind=kind, bin=b, target=target,
                                        competitor=c, **res, **meta(src),
                                        **pick(iface, c)))  # fmt: skip
    return out


def pick(iface: dict, c: str) -> dict:
    v = iface.get(c, iface.get("*"))
    return {"interface": v} if v else {}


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
            status = "unverified" if ts is None and tc is None else status_of(succ, time)
            mem = (rss >= band) - (rss <= 1 / band)
            for kind, b in bins.items():
                common = dict(row=src["row"], bin_kind=kind, bin=b, target=src["target"], competitor=c,
                              interface=src["interface"], problems=1, cases=1, grade="pilot", p=p,
                              **meta(src))  # fmt: skip
                out.append(common | dict(view="runtime", status=status, time_ratio=ratio,
                                         seconds_symbfitrs=ts, seconds_competitor=tc))  # fmt: skip
                if kind == "p":
                    out.append(common | dict(view="memory", status=status_of(0, mem), rss_ratio=rss,
                                             rss_symbfitrs_mib=s["rss_mib"], rss_competitor_mib=r["rss_mib"]))  # fmt: skip
    return out


def least_favourable(reg: pd.DataFrame, per_competitor: bool = False) -> pd.DataFrame:
    """One status per cell (or per cell and competitor, worst first within each cell): the worst
    measured comparison (unsupported/unverified rank last). A missing metric column ranks neutral."""
    col = lambda c, neutral: reg[c].fillna(neutral) if c in reg else neutral  # noqa: E731
    r = reg.assign(rank=reg.status.map(RANK), d=col("delta_pp", 0), t=col("time_ratio", 1),
                   m=col("rss_ratio", 1))  # fmt: skip
    keys = ["view", "row", "bin_kind", "bin", "target"]
    return (
        r.sort_values(keys + ["rank", "d", "t", "m", "competitor"])
        .groupby(keys + ["competitor"] * per_competitor, sort=False)
        .head(1)
    )


def matrix(tax: dict, cells: pd.DataFrame, view: str, kind: str, target: str | None) -> list[list]:
    """Rows x bins of (status, competitor, per-solver statuses). A cell with no evidence is n/a
    outside the row's p range, else unverified with the backlog experiment that would measure it.
    ``cells`` holds one row per cell and competitor; the first after sorting sets the verdict."""
    bins = tax["policy"]["p_bins" if kind == "p" else "np_bins"]
    sel = cells[(cells.view == view) & (cells.bin_kind == kind)]
    if target:
        sel = sel[sel.target == target]
    else:  # cells of several targets interleave: keep each competitor's worst across them
        sel = sel.sort_values(["rank", "d", "t", "m", "competitor"]).drop_duplicates(
            ["row", "bin", "competitor"]
        )
    order = list(tax["competitors"])
    grid = [[bin_label(lo, hi, kind) for lo, hi in bins]]
    for row in tax["row"]:
        line, (rlo, rhi) = [row["label"]], row["p_range"]
        for (lo, hi), b in zip(bins, grid[0], strict=True):
            hit = sel[(sel.row == row["id"]) & (sel.bin == b) & sel.status.ne("unverified")]
            if not hit.empty:
                per = sorted(
                    zip(hit.competitor, hit.status, strict=True), key=lambda x: order.index(x[0])
                )
                line.append((hit.status.iat[0], hit.competitor.iat[0], per))
            elif kind == "p" and (lo > rhi > 0 or (hi and hi < rlo)):
                line.append(("n/a", "", []))
            else:
                gap = row["fills"]["np" if kind == "np" else view]
                line.append(
                    ("unverified", gap if isinstance(gap, str) else gap.get(b, gap["*"]), [])
                )
        grid.append(line)
    return grid


def md_matrix(tax: dict, grid: list[list]) -> str:
    comps = tax["competitors"]
    head = (
        "| Problem / workload | " + " | ".join(grid[0]) + " |\n|---|" + "---|" * len(grid[0]) + "\n"
    )
    body = ""
    for line in grid[1:]:
        cells = [
            f"{SYMBOL[s]} {s}"
            + (
                f"<br>worst of {len(per)}: {comps[c]['label']}<br>{tally(per)}"
                if per
                else f"<br>→ {c}"
                if c
                else ""
            )
            for s, c, per in line[1:]
        ]
        body += f"| {line[0]} | " + " | ".join(cells) + " |\n"
    return head + body


def tally(per: list) -> str:
    """Per-solver statuses as counts, least favourable first: '1▼ 2● 12▲'."""
    n = Counter(s for _, s in per)
    return " ".join(f"{n[s]}{SYMBOL[s]}" for s in RANK if n[s])


def svg_matrix(tax: dict, grid: list[list], title: str, note: str) -> str:
    """The grid as coloured boxes; every status also carries its symbol and word. A strip of
    small squares under the verdict holds one square per solver compared, in taxonomy order."""
    comps, cw, lw, rh, sq = tax["competitors"], 128, 410, 56, 8
    w, h = lw + cw * len(grid[0]) + 10, 64 + rh * (len(grid) - 1) + 52
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'font-family="DejaVu Sans, sans-serif" font-size="11" role="img" aria-label="{esc(title)}">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="10" y="22" font-size="14" font-weight="bold" fill="#191919">{esc(title)}</text>']  # fmt: skip
    for j, b in enumerate(grid[0]):
        out.append(
            f'<text x="{lw + cw * j + cw / 2}" y="52" text-anchor="middle" fill="#191919">p {esc(b)}</text>'
        )
    for i, line in enumerate(grid[1:]):
        y = 60 + rh * i
        out.append(f'<text x="10" y="{y + rh / 2 + 4}" fill="#191919">{esc(line[0])}</text>')
        for j, (s, c, per) in enumerate(line[1:]):
            x, ink = lw + cw * j, INK.get(s, "#191919")
            sub = f"worst of {len(per)}: {comps[c]['short']}" if per else f"→ {c}" if c else ""
            out += [f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{rh - 2}" fill="{FILL[s]}" stroke="#999999"/>',
                    f'<text x="{x + cw / 2}" y="{y + 17}" text-anchor="middle" fill="{ink}">{SYMBOL[s]} {s}</text>',
                    f'<text x="{x + cw / 2}" y="{y + 30}" text-anchor="middle" font-size="9" fill="{ink}">{esc(sub)}</text>']  # fmt: skip
            x0 = x + (cw - sq * len(per)) / 2  # on a white tray, so a square's colour reads true
            if per:
                out.append(f'<rect x="{x0 - 1}" y="{y + 36}" width="{sq * len(per) + 2}" height="{sq + 2}" fill="#ffffff"/>')  # fmt: skip
            out += [f'<rect x="{x0 + sq * k}" y="{y + 37}" width="{sq - 1}" height="{sq}" fill="{FILL[t]}">'
                    f'<title>{esc(comps[comp]["label"])}: {t}</title></rect>' for k, (comp, t) in enumerate(per)]  # fmt: skip
    legend = "   ".join(f"{SYMBOL[s]} {s}" for s in SYMBOL)
    out += [f'<text x="10" y="{h - 30}" fill="#666666">{legend}; small squares: one per solver compared, worst sets the box; → names the experiment for a gap</text>',
            f'<text x="10" y="{h - 12}" fill="#666666">{esc(note)}</text></svg>']  # fmt: skip
    return "\n".join(out) + "\n"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def fmt(v, spec: str) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def evidence_table(tax: dict, reg: pd.DataFrame) -> str:
    comps, rows = tax["competitors"], {r["id"]: r["label"] for r in tax["row"]}
    sel = reg[(reg.view == "runtime") & (reg.bin_kind == "p") & (reg.target != "loose")]
    order = {r["id"]: i for i, r in enumerate(tax["row"])} | {
        bin_label(lo, hi): 100 + i for i, (lo, hi) in enumerate(tax["policy"]["p_bins"])
    }
    sel = least_favourable(sel).assign(k=lambda d: d.row.map(order) * 1000 + d.bin.map(order))
    head = ("| Row | p | Least favourable competitor | Status | Problems / cases | Success, symbfitrs vs "
            "competitor (supported) | Δ points [95% CI] | Time ratio [95% CI] | Source |\n|---|---|---|---|---|---|---|---|---|\n")  # fmt: skip
    body = ""
    for _, r in sel.sort_values("k").iterrows():
        ss, sc = r.get("success_symbfitrs_supported"), r.get("success_competitor_supported")
        succ = f"{fmt(ss, '.0%')} vs {fmt(sc, '.0%')}" if ss == ss and ss is not None else "–"
        body += (f"| {rows[r.row]} | {r.bin} | {comps[r.competitor]['label']} ({r.interface}) | "
                 f"{SYMBOL[r.status]} {r.status} ({r.grade}) | {r.problems} / {r.cases} | {succ} | "
                 f"{fmt(r.get('delta_pp'), '+.1f')} [{fmt(r.get('delta_lo'), '+.1f')}, {fmt(r.get('delta_hi'), '+.1f')}] | "
                 f"{fmt(r.get('time_ratio'), '.2f')}× [{fmt(r.get('ratio_lo'), '.2f')}, {fmt(r.get('ratio_hi'), '.2f')}] | "
                 f"[{r.source}]({r.url}) |\n")  # fmt: skip
    return head + body


def pareto_table(tax: dict, recs: list[dict], target: str) -> str:
    out = f"| p | Solver | Time to MSE ≤ {target} | Peak RSS | Pareto-optimal |\n|---|---|---|---|---|\n"
    for r in sorted(recs, key=lambda r: (r["p"], r["time_to_target_s"][target] or math.inf)):
        t, m = r["time_to_target_s"][target], r["rss_mib"]
        rivals = [
            q for q in recs if q["p"] == r["p"] and q is not r and q["time_to_target_s"][target]
        ]
        by = [
            q["solver"]
            for q in rivals
            if t and q["time_to_target_s"][target] <= t and q["rss_mib"] <= m
        ]
        name = lambda x: x if x == "symbfitrs" else tax["competitors"][x]["short"]  # noqa: E731
        verdict = (
            "not reached"
            if t is None
            else "yes"
            if not by
            else "no (" + ", ".join(map(name, by)) + ")"
        )
        out += (
            f"| {r['p']:,} | {name(r['solver'])} | {fmt(t, '.3g')} s | {m:.0f} MiB | {verdict} |\n"
        )
    return out


def ram_table(tax: dict, recs: list[dict], target: str) -> str:
    solvers = sorted({r["solver"] for r in recs}, key=lambda s: (s != "symbfitrs", s))
    head = "| RAM budget | " + " | ".join(s if s == "symbfitrs" else tax["competitors"][s]["label"]
                                          for s in solvers) + " |\n|---|" + "---|" * len(solvers) + "\n"  # fmt: skip
    body, top = "", max(r["p"] for r in recs)
    for mib in tax["policy"]["ram_budgets_mib"]:
        best = []
        for s in solvers:
            ok = [
                r["p"]
                for r in recs
                if r["solver"] == s and r["rss_mib"] <= mib and r["time_to_target_s"][target]
            ]
            hi = max(ok, default=None)
            best.append(
                "none" if hi is None else f"p = {hi:,}" + (" (largest tested)" if hi == top else "")
            )
        body += f"| {mib:,} MiB | " + " | ".join(best) + " |\n"
    return head + body


def build(check: bool) -> int:
    tax = tomllib.loads((BASE / "taxonomy.toml").read_text())
    rows, pilot = [], None
    for src in tax["source"]:
        if src.get("superseded_by"):  # kept as evidence, off the map
            continue
        if src["kind"] == "sweep":
            rows += sweep_rows(tax, src)
        else:
            pilot = (read_pilot(BASE / src["log"]), src["target"])
            rows += pilot_rows(tax, src, pilot[0])
    reg = pd.DataFrame(rows)
    # a source may override a competitor's usual interface (the pilot's analytic derivatives)
    default = reg.competitor.map(lambda c: tax["competitors"][c]["interface"])
    reg["interface"] = reg["interface"].fillna(default) if "interface" in reg else default
    lead = [
        "view",
        "row",
        "bin_kind",
        "bin",
        "target",
        "competitor",
        "interface",
        "status",
        "grade",
    ]
    reg = reg[lead + [c for c in reg.columns if c not in lead]]
    reg = reg.sort_values(lead[:6], kind="stable").reset_index(drop=True)
    cells = least_favourable(reg, per_competitor=True)
    runtime = merged(tax, cells, "p", "strict")
    blocks = {
        "runtime-strict": md_matrix(tax, runtime),
        "runtime-loose": md_matrix(tax, merged(tax, cells, "p", "loose")),
        "runtime-np": md_matrix(tax, merged(tax, cells, "np", "strict")),
        "memory": md_matrix(tax, matrix(tax, cells, "memory", "p", None)),
        "evidence": evidence_table(tax, reg),
        "pareto": pareto_table(tax, *pilot),
        "ram-budget": ram_table(tax, *pilot),
    }
    files = {
        "register.csv": reg.to_csv(index=False, float_format="%.6g", lineterminator="\n"),
        "runtime-map.svg": svg_matrix(
            tax,
            runtime,
            "symbfitrs against its least favourable competitor: strict target, each source's cap",
            "Each box is symbfitrs against every solver measured there; the least favourable one sets its colour.",
        ),
    }
    doc = DOC.read_text()
    for name, text in blocks.items():
        pat = re.compile(rf"(<!-- generated:{name} -->\n).*?(<!-- /generated -->)", re.S)
        if not pat.search(doc):
            raise SystemExit(f"{DOC.name}: missing block {name}")
        doc = pat.sub(lambda m, text=text: m.group(1) + text + m.group(2), doc)
    stale = [n for n, t in files.items() if not (BASE / n).exists() or (BASE / n).read_text() != t]
    stale += [DOC.name] if DOC.read_text() != doc else []
    if check:
        print("stale: " + ", ".join(stale) if stale else "up to date")
        return 1 if stale else 0
    for n, t in files.items():
        (BASE / n).write_text(t)
    DOC.write_text(doc)
    print(f"wrote {', '.join(files)} and {DOC.name}")
    return 0


def merged(tax: dict, cells: pd.DataFrame, kind: str, target: str) -> list[list]:
    """A runtime view: measured sweep cells at one target, plus the pilot's cells."""
    grid = matrix(tax, cells, "runtime", kind, target)
    pilot = matrix(tax, cells[cells.grade.eq("pilot")], "runtime", kind, None)
    for line, extra in zip(grid[1:], pilot[1:], strict=True):
        for j, cell in enumerate(extra[1:], 1):
            if line[j][0] == "unverified" and cell[0] != "unverified":
                line[j] = cell
    return grid


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m bench.competitive", description=__doc__.split("\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("results", type=Path)
    ex.add_argument("out", type=Path)
    sub.add_parser("build").add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        tax = tomllib.loads((BASE / "taxonomy.toml").read_text())
        extract(a.results, a.out, tax["unsupported"]["patterns"])
        return 0
    return build(a.check)


if __name__ == "__main__":
    sys.exit(main())
