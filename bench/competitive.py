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
import textwrap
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
CASE_KEY = ["suite", "problem", "start"]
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
    else:
        succ = direction(out, "delta_pp", "delta", 0, policy["success_margin_pp"])
        time = direction(out, "time_ratio", "ratio", 1, policy["time_band"])
        # Zero overlap can mean disjoint solves. Only two complete failures tie by default.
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
    by_solver = {key: group for key, group in cases.groupby(["row", "solver"], sort=False)}
    views = [("p", "loose"), ("p", "strict"), ("np", "strict")]
    if "rss_mib" in cases:
        views.insert(0, ("p", ""))
    out = []
    for kind, target in views:
        view = "runtime" if target else "memory"
        col = f"ttt_{target}" if target else "rss_mib"
        fields = [*CASE_KEY, "outcome", col] if target else [*CASE_KEY, col]
        for (row, b), cell in mine.groupby(["row", f"{kind}_bin"], sort=True):
            rng = np.random.default_rng(0)
            for c in comps:
                other = by_solver.get((row, c))
                if other is None:
                    continue
                if target:
                    res = compare(cell, other[fields], col, pol, rng)
                else:
                    res = mem_compare(cell, other[fields], pol, rng)
                if res:
                    interface = iface.get(c, iface.get("*", comps[c]["interface"]))
                    out.append(dict(view=view, row=row, bin_kind=kind, bin=b, target=target,
                                    competitor=c, interface=interface, **res, **meta(src)))  # fmt: skip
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
    grid = [[bin_label(lo, hi, kind) for lo, hi in bins]]
    for row in tax["row"]:
        line, (rlo, rhi) = [row["label"]], row["p_range"]
        for (lo, hi), b in zip(bins, grid[0], strict=True):
            hit = sel[(sel.row == row["id"]) & (sel.bin == b) & sel.status.ne("unverified")]
            if not hit.empty:
                per = list(zip(hit.competitor, hit.status, strict=True))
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


def extremes(per):
    ranked = [c for c, status in per if status in ORDER]
    return (ranked[0], ranked[-1]) if ranked else (None, None)


def box_id(label):
    return (
        label.replace(",", "")
        .replace("–", "-")
        .replace(">", "over-")
        .replace("n:p ", "np-")
        .replace("≤ ", "0-")
        .replace(" ", "")
    )


def md_matrix(tax: dict, grid: list[list], flags="") -> str:
    comps = tax["competitors"]
    head = (
        "| Problem / workload | " + " | ".join(grid[0]) + " |\n|---|" + "---|" * len(grid[0]) + "\n"
    )
    body = ""
    for row, line in zip(tax["row"], grid[1:], strict=True):
        cells = []
        for label, (s, c, per) in zip(grid[0], line[1:], strict=True):
            cell = f"{SYMBOL[s]} {s}"
            if per:
                worst, best = extremes(per)
                if worst:
                    cell += f"<br>Worst: {comps[worst]['short']}<br>Best: {comps[best]['short']}"
                args = f"{row['id']} {box_id(label)}{flags}"
                cell += f'<br>{tally(per)}<br>[Run](#rerun-a-box "uv run python -m bench.competitive run {args}") `{args}`'
            elif c:
                cell += f"<br>→ {c}"
            cells.append(cell)
        body += f"| {line[0]} | " + " | ".join(cells) + " |\n"
    return head + body


def tally(per: list) -> str:
    """Per-solver statuses as counts, least favourable first: '1▼ 2● 12▲'."""
    n = Counter(s for _, s in per)
    return " ".join(f"{n[s]}{SYMBOL[s]}" for s in RANK if n[s])


def svg_matrix(tax: dict, grid: list[list], title: str, note: str) -> str:
    """The grid as coloured boxes; every status also carries its symbol and word. A strip of
    small squares under the verdict holds one square per solver compared, worst to best, unsupported last."""
    comps, cw, lw, rh, sq = tax["competitors"], 154, 300, 84, 9
    w, h = lw + cw * len(grid[0]) + 10, 64 + rh * (len(grid) - 1) + 52
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'font-family="DejaVu Sans, sans-serif" font-size="12" role="img" aria-label="{esc(title)}">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="10" y="22" font-size="18" font-weight="bold" fill="#191919">{esc(title)}</text>']  # fmt: skip
    for j, b in enumerate(grid[0]):
        out.append(
            f'<text x="{lw + cw * j + cw / 2}" y="52" text-anchor="middle" fill="#191919">p {esc(b)}</text>'
        )
    for i, line in enumerate(grid[1:]):
        y = 60 + rh * i
        names = textwrap.wrap(line[0], width=38)
        for k, name in enumerate(names):
            out.append(
                f'<text x="14" y="{y + rh / 2 + 4 + 17 * (k - (len(names) - 1) / 2)}" font-weight="bold" fill="#243449">{esc(name)}</text>'
            )
        for j, (s, _c, per) in enumerate(line[1:]):
            x, ink = lw + cw * j, INK.get(s, "#191919")
            out.append(
                f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{rh - 4}" rx="5" fill="{FILL[s]}"/>'
            )

            def label(offset, text, weight="normal", x=x, y=y, ink=ink, out=out):
                out.append(
                    f'<text x="{x + cw / 2}" y="{y + offset}" text-anchor="middle" font-weight="{weight}" fill="{ink}">{esc(text)}</text>'
                )

            label(21 if per else 46, f"{SYMBOL[s]} {s}", "bold")
            worst, best = extremes(per)
            if worst:
                label(39, "Worst: " + comps[worst]["short"])
                label(55, "Best: " + comps[best]["short"])
            x0 = x + (cw - sq * len(per)) / 2  # on a white tray, so a square's colour reads true
            if per:
                out.append(f'<rect x="{x0 - 1}" y="{y + 63}" width="{sq * len(per) + 2}" height="{sq + 2}" fill="#ffffff"/>')  # fmt: skip
            out += [f'<rect x="{x0 + sq * k}" y="{y + 64}" width="{sq - 1}" height="{sq}" fill="{FILL[t]}">'
                    f'<title>{esc(comps[comp]["label"])}: {t}</title></rect>' for k, (comp, t) in enumerate(per)]  # fmt: skip
    legend = "   ".join(f"{SYMBOL[s]} {s}" for s in SYMBOL)
    out += [f'<text x="10" y="{h - 30}" fill="#666666">{legend}; One square per competitor, worst to best. Unsupported solvers appear last.</text>',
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
        succ = f"{fmt(ss, '.0%')} vs {fmt(sc, '.0%')}" if pd.notna(ss) else "–"
        body += (f"| {rows[r.row]} | {r.bin} | {comps[r.competitor]['label']} ({r.interface}) | "
                 f"{SYMBOL[r.status]} {r.status} ({r.grade}) | {r.problems} / {r.cases} | {succ} | "
                 f"{fmt(r.get('delta_pp'), '+.1f')} [{fmt(r.get('delta_lo'), '+.1f')}, {fmt(r.get('delta_hi'), '+.1f')}] | "
                 f"{fmt(r.get('time_ratio'), '.2f')}× [{fmt(r.get('ratio_lo'), '.2f')}, {fmt(r.get('ratio_hi'), '.2f')}] | "
                 f"[{r.source}]({r.url}) |\n")  # fmt: skip
    return head + body


def pareto_table(tax: dict, recs: list[dict], target: str) -> str:
    out = f"| p | Solver | Time to MSE ≤ {target} | Peak RSS | Pareto-optimal |\n|---|---|---|---|---|\n"

    def name(solver):
        return solver if solver == "symbfitrs" else tax["competitors"][solver]["short"]

    def elapsed(record):
        value = record["time_to_target_s"][target]
        return math.inf if value is None else value

    for r in sorted(recs, key=lambda r: (r["p"], elapsed(r))):
        t, m = r["time_to_target_s"][target], r["rss_mib"]
        by = [
            name(q["solver"])
            for q in recs
            if q["p"] == r["p"]
            and elapsed(q) <= elapsed(r)
            and q["rss_mib"] <= m
            and (elapsed(q) < elapsed(r) or q["rss_mib"] < m)
        ]
        verdict = "not reached" if t is None else "yes" if not by else "no (" + ", ".join(by) + ")"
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
                if r["solver"] == s
                and r["rss_mib"] <= mib
                and r["time_to_target_s"][target] is not None
            ]
            hi = max(ok, default=None)
            best.append(
                "none" if hi is None else f"p = {hi:,}" + (" (largest tested)" if hi == top else "")
            )
        body += f"| {mib:,} MiB | " + " | ".join(best) + " |\n"
    return head + body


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
    rows = [dict(id=k, match=m) for k, (_, m) in split.items()]
    reg = pd.DataFrame(sweep_rows(tax | {"row": rows}, src))
    reg = reg[(reg.view == "runtime") & (reg.bin_kind == "p") & (reg.target == "strict")]
    return least_favourable(reg).drop(columns=["rank", "d", "t", "m"])


def split_table(cells: pd.DataFrame, tax: dict, split: dict, head: str = "Domain (suite)") -> str:
    comps = tax["competitors"]
    out = [f"| {head} | p bin | Status | Least favourable competitor | Problems / cases "
           "| Success | Time ratio |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    order = {bin_label(lo, hi): i for i, (lo, hi) in enumerate(tax["policy"]["p_bins"])}
    for _, c in cells.sort_values(
        ["row", "bin"], key=lambda k: k.map(order) if k.name == "bin" else k
    ).iterrows():
        t = (
            "–"
            if pd.isna(c.get("time_ratio"))
            else f"{c.time_ratio:.2f}× [{c.ratio_lo:.2f}, {c.ratio_hi:.2f}]"
        )
        out.append(f"| {split[c.row][0]} | {c.bin} | {c.status} | {comps[c.competitor]['label']} "
                   f"| {c.problems} / {c.cases} | {c.success_symbfitrs:.0%} vs "
                   f"{c.success_competitor:.0%} | {t} |")  # fmt: skip
    return "\n".join(out)


def render(path: Path, blocks: dict[str, str]) -> str:
    doc = path.read_text()
    for name, text in blocks.items():
        pat = re.compile(rf"(<!-- generated:{name} -->\n).*?(<!-- /generated -->)", re.S)
        doc, count = pat.subn(lambda m, text=text: m[1] + text + m[2], doc)
        if count != 1:
            raise SystemExit(f"{path.name}: expected one block {name}")
    return doc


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
        "runtime-loose": md_matrix(tax, merged(tax, cells, "p", "loose"), " --target loose"),
        "runtime-np": md_matrix(tax, merged(tax, cells, "np", "strict")),
        "memory": md_matrix(tax, matrix(tax, cells, "memory", "p", None), " --view memory"),
        "evidence": evidence_table(tax, reg),
        "pareto": pareto_table(tax, *pilot),
        "ram-budget": ram_table(tax, *pilot),
    }
    src = release_sweep(tax)
    domains = applications(tax)
    guide = {
        "release": f"Release sweep · [symbfitrs {src['release']}]({src['url']}) · {src['date']}\n",
        "applications": split_table(split_cells(tax, domains), tax, domains, "Application") + "\n",
    }
    files = {
        DOC: render(DOC, guide),
        BASE / "methodology.md": render(BASE / "methodology.md", blocks),
        BASE / "register.csv": reg.to_csv(index=False, float_format="%.6g", lineterminator="\n"),
        BASE / "runtime-map.svg": svg_matrix(
            tax,
            runtime,
            "symbfitrs performance by parameter count · strict target",
            "Worst and Best name the competitors symbfitrs fares worst and best against. The worst comparison sets the box colour.",
        ),
    }
    if check:
        stale = [p.name for p, text in files.items() if not p.exists() or p.read_text() != text]
        print("stale: " + ", ".join(stale) if stale else "up to date")
        return int(bool(stale))
    for path, text in files.items():
        path.write_text(text)
    print("wrote " + ", ".join(p.name for p in files))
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
    sub.add_parser("list", help="list measured boxes and competitor IDs")
    run = sub.add_parser("run", help="rerun one box against this checkout")
    run.add_argument("row")
    run.add_argument("bin")
    run.add_argument("--target", choices=["strict", "loose"], default="strict")
    run.add_argument("--view", choices=["runtime", "memory"], default="runtime")
    run.add_argument("--against", metavar="SOLVER")
    run.add_argument("--estimate", action="store_true")
    run.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("list", "run"):
        from bench.replay import replay

        return replay(a, tomllib.loads((BASE / "taxonomy.toml").read_text()))
    if a.cmd == "extract":
        tax = tomllib.loads((BASE / "taxonomy.toml").read_text())
        extract(a.results, a.out, tax["unsupported"]["patterns"])
        return 0
    return build(a.check)


if __name__ == "__main__":
    sys.exit(main())
