"""The competitive advantage map (#291): an evidence register and its views.

  uv run python -m bench.competitive extract RESULTS_DIR OUT.csv.gz   # from a sweep artifact
  uv run python -m bench.competitive build            # register, SVGs, generated doc blocks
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
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs" / "competitive"
DOC = ROOT / "docs" / "competitive-advantage.md"
ORDER = ["disadvantage", "mixed", "parity", "advantage"]  # least favourable first
SYMBOL = {"advantage": "▲", "parity": "●", "disadvantage": "▼", "mixed": "◆",
          "unsupported": "✕", "unverified": "?"}  # fmt: skip
FILL = {"advantage": "#2166ac", "parity": "#d9d9d9", "disadvantage": "#b2182b",
        "mixed": "#f4a582", "unsupported": "#8073ac", "unverified": "#ffffff"}  # fmt: skip
INK = {"advantage": "#ffffff", "disadvantage": "#ffffff", "unsupported": "#ffffff"}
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
        out["status"] = status_of(succ, time)
    out["grade"] = "measured" if out["status"] != "unverified" else "thin"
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
    out = []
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
                                        competitor=c, **res, **meta(src)))  # fmt: skip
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
        b = bin_of(pd.Series([p]), pol["p_bins"])[0]
        for c, r in sorted(at.items()):
            tc = r["time_to_target_s"][src["target"]]
            succ = (ts is not None) - (tc is not None)
            ratio = tc / ts if tc and ts else None
            band = pol["time_band"]
            time = 0 if ratio is None else (ratio >= band) - (ratio <= 1 / band)
            rss = r["rss_mib"] / s["rss_mib"]
            common = dict(row=src["row"], bin_kind="p", bin=b, target=src["target"], competitor=c,
                          interface=src["interface"], problems=1, cases=1, grade="pilot", p=p,
                          **meta(src))  # fmt: skip
            status = "unverified" if ts is None and tc is None else status_of(succ, time)
            out.append(common | dict(view="runtime", status=status, time_ratio=ratio,
                                     seconds_symbfitrs=ts, seconds_competitor=tc))  # fmt: skip
            mem = (rss >= band) - (rss <= 1 / band)
            out.append(common | dict(view="memory", status=status_of(0, mem), rss_ratio=rss,
                                     rss_symbfitrs_mib=s["rss_mib"], rss_competitor_mib=r["rss_mib"]))  # fmt: skip
    return out


def least_favourable(reg: pd.DataFrame) -> pd.DataFrame:
    """One status per cell: the worst measured comparison (unsupported/unverified rank last)."""
    rank = {s: i for i, s in enumerate(ORDER)} | {"unsupported": 4, "unverified": 5}
    r = reg.assign(rank=reg.status.map(rank), d=reg.get("delta_pp", 0).fillna(0),
                   t=reg.get("time_ratio", 1).fillna(1), m=reg.get("rss_ratio", 1).fillna(1))  # fmt: skip
    keys = ["view", "row", "bin_kind", "bin", "target"]
    return (
        r.sort_values(keys + ["rank", "d", "t", "m", "competitor"])
        .groupby(keys, sort=False)
        .head(1)
    )


def matrix(tax: dict, cells: pd.DataFrame, view: str, kind: str, target: str | None) -> list[list]:
    bins = tax["policy"]["p_bins" if kind == "p" else "np_bins"]
    labels = [bin_label(lo, hi, kind) for lo, hi in bins]
    sel = cells[(cells.view == view) & (cells.bin_kind == kind)]
    if target:
        sel = sel[sel.target == target]
    grid = []
    for row in tax["row"]:
        line = [row["label"]]
        for b in labels:
            hit = sel[(sel.row == row["id"]) & (sel.bin == b)]
            line.append(
                ("unverified", "") if hit.empty else (hit.status.iat[0], hit.competitor.iat[0])
            )
        grid.append(line)
    return [labels] + grid


def md_matrix(tax: dict, grid: list[list]) -> str:
    comps = tax["competitors"]
    head = (
        "| Problem / workload | " + " | ".join(grid[0]) + " |\n|---|" + "---|" * len(grid[0]) + "\n"
    )
    body = ""
    for line in grid[1:]:
        cells = [
            f"{SYMBOL[s]} {s}" + (f"<br>vs {comps[c]['label']}" if c else "") for s, c in line[1:]
        ]
        body += f"| {line[0]} | " + " | ".join(cells) + " |\n"
    return head + body


def svg_matrix(tax: dict, grid: list[list], title: str) -> str:
    comps, cw, lw, rh = tax["competitors"], 118, 360, 46
    w, h = lw + cw * len(grid[0]) + 10, 70 + rh * (len(grid) - 1) + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'font-family="DejaVu Sans, sans-serif" font-size="11" role="img" aria-label="{esc(title)}">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="10" y="22" font-size="14" font-weight="bold" fill="#191919">{esc(title)}</text>']  # fmt: skip
    for j, b in enumerate(grid[0]):
        out.append(
            f'<text x="{lw + cw * j + cw / 2}" y="56" text-anchor="middle" fill="#191919">{esc(b)}</text>'
        )
    for i, line in enumerate(grid[1:]):
        y = 64 + rh * i
        out.append(f'<text x="10" y="{y + rh / 2 + 4}" fill="#191919">{esc(line[0])}</text>')
        for j, (s, c) in enumerate(line[1:]):
            x, ink = lw + cw * j, INK.get(s, "#191919")
            out.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{rh - 2}" fill="{FILL[s]}" stroke="#999999"/>'
            )
            out.append(
                f'<text x="{x + cw / 2}" y="{y + 19}" text-anchor="middle" fill="{ink}">{SYMBOL[s]} {s}</text>'
            )
            if c:
                out.append(f'<text x="{x + cw / 2}" y="{y + 34}" text-anchor="middle" font-size="9" fill="{ink}">'
                           f'vs {esc(comps[c]["short"])}</text>')  # fmt: skip
    legend = "   ".join(f"{SYMBOL[s]} {s}" for s in SYMBOL)
    out.append(
        f'<text x="10" y="{h - 14}" fill="#666666">{legend}; each cell shows the least favourable '
        "measured comparison</text></svg>"
    )
    return "\n".join(out) + "\n"


def svg_pareto(recs: list[dict], target: str, comps: dict) -> str:
    ps = sorted({r["p"] for r in recs})
    pw, ph, w, h = 230, 200, 230 * len(ps) + 100, 290
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           'font-family="DejaVu Sans, sans-serif" font-size="10" role="img" aria-label="Time to MSE '
           f'{target} against peak RSS per solver, one panel per parameter count">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="10" y="18" font-size="13" font-weight="bold" fill="#191919">Large dense pilot: time to '
           f'MSE ≤ {target} (log, x) against peak RSS (y); filled = Pareto-optimal</text>']  # fmt: skip
    for k, p in enumerate(ps):
        pts = [(r["solver"], r["time_to_target_s"][target], r["rss_mib"]) for r in recs
               if r["p"] == p and r["time_to_target_s"][target]]  # fmt: skip
        x0, y0 = 50 + k * pw, 40
        ts, ms = [math.log10(t) for _, t, _ in pts], [m for *_, m in pts]
        tl, th, ml, mh = min(ts) - 0.3, max(ts) + 0.3, 0, max(ms) * 1.15
        out.append(
            f'<rect x="{x0}" y="{y0}" width="{pw - 40}" height="{ph}" fill="none" stroke="#999999"/>'
        )
        out.append(
            f'<text x="{x0 + (pw - 40) / 2}" y="{y0 - 6}" text-anchor="middle" fill="#191919">p = {p}, n = {4 * p}</text>'
        )
        for d in range(math.ceil(tl), math.floor(th) + 1):
            x = x0 + (pw - 40) * (d - tl) / (th - tl)
            out.append(
                f'<line x1="{x:.1f}" y1="{y0 + ph}" x2="{x:.1f}" y2="{y0 + ph + 4}" stroke="#999999"/>'
            )
            out.append(
                f'<text x="{x:.1f}" y="{y0 + ph + 16}" text-anchor="middle" fill="#666666">{10.0**d:g} s</text>'
            )
        out.append(
            f'<text x="{x0 - 4}" y="{y0 + 10}" text-anchor="end" fill="#666666">{mh:.0f}</text>'
        )
        out.append(
            f'<text x="{x0 - 4}" y="{y0 + ph}" text-anchor="end" fill="#666666">0 MiB</text>'
        )
        for i, (name, t, m) in enumerate(sorted(pts, key=lambda q: q[1])):
            dominated = any(t2 <= t and m2 <= m and (t2, m2) != (t, m) for _, t2, m2 in pts)
            x = x0 + (pw - 40) * (math.log10(t) - tl) / (th - tl)
            y = y0 + ph - ph * (m - ml) / (mh - ml)
            fill = "#ffffff" if dominated else ("#2166ac" if name == "symbfitrs" else "#191919")
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{fill}" stroke="#191919"/>')
            label = "symbfitrs" if name == "symbfitrs" else comps[name]["short"]
            out.append(
                f'<text x="{x + 6:.1f}" y="{y - 6 + 18 * (i % 2):.1f}" fill="#191919">{esc(label)}</text>'
            )
    return "\n".join(out) + "\n</svg>\n"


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
    cells = least_favourable(reg)
    runtime, memory = merged(tax, cells, "strict"), matrix(tax, cells, "memory", "p", None)
    blocks = {
        "runtime-strict": md_matrix(tax, runtime),
        "runtime-loose": md_matrix(tax, matrix(tax, cells, "runtime", "p", "loose")),
        "runtime-np": md_matrix(tax, matrix(tax, cells, "runtime", "np", "strict")),
        "memory": md_matrix(tax, memory),
        "evidence": evidence_table(tax, reg),
        "ram-budget": ram_table(tax, *pilot),
    }  # fmt: skip
    files = {
        "register.csv": reg.to_csv(index=False, float_format="%.6g", lineterminator="\n"),
        "runtime-map.svg": svg_matrix(tax, runtime, "Runtime and success at the strict target, by parameter count"),
        "memory-map.svg": svg_matrix(tax, memory, "Peak memory (whole process), by parameter count"),
        "pareto.svg": svg_pareto(pilot[0], pilot[1], tax["competitors"]),
    }  # fmt: skip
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


def merged(tax: dict, cells: pd.DataFrame, target: str) -> list[list]:
    """The main runtime view: measured sweep cells at their strict target, plus pilot cells."""
    grid = matrix(tax, cells, "runtime", "p", target)
    pilot = matrix(tax, cells[cells.grade.eq("pilot")], "runtime", "p", None)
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
