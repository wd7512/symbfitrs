"""Register to views: the box grids, their Markdown and SVG forms and the doc tables."""

from __future__ import annotations

import math
import textwrap
from collections import Counter

import pandas as pd

from .register import LEGACY, OBJECTIVES, ORDER, RANK, bin_label, least_favourable, verdicts

SYMBOL = {"advantage": "▲", "parity": "●", "disadvantage": "▼", "mixed": "◆", "unsettled": "≈", "unsolved": "∅", "n/a": "—",
          "unsupported": "✕", "unverified": "?", "weak_field": "◌"}  # fmt: skip
WORD = {"weak_field": "no strong rival"}
FILL = {"advantage": "#2166ac", "parity": "#d9d9d9", "disadvantage": "#b2182b", "mixed": "#f4a582", "unsettled": "#f3e3a3",
        "unsolved": "#4d4d4d",        "unsupported": "#8073ac", "unverified": "#ffffff", "n/a": "#f2f2f2", "weak_field": "#fff7d6"}  # fmt: skip
INK = {
    "advantage": "#ffffff",
    "disadvantage": "#ffffff",
    "unsupported": "#ffffff",
    "unsolved": "#ffffff",
    "n/a": "#999999",
}


def matrix(
    tax: dict, cells: pd.DataFrame, view: str, kind: str, target: str | None, objective: str
) -> list[list]:
    """Bins, then one line per row: (row, *boxes), each box (status, competitor, per-solver
    statuses). A box with no evidence is n/a outside the row's p range, else unverified with the
    backlog experiment that would measure it. Rows with no measured box in ``objective`` are
    left out. ``cells`` holds one row per cell and competitor; the first sets the verdict."""
    bins = tax["policy"]["p_bins" if kind == "p" else "np_bins"]
    sel = cells[(cells.view == view) & (cells.bin_kind == kind) & (cells.objective == objective)]
    if target:
        sel = sel[sel.target == target]
    else:  # cells of several targets interleave: keep each competitor's worst across them
        sel = sel.sort_values(["w", "rank", "d", "t", "m", "competitor"]).drop_duplicates(
            ["row", "bin", "competitor"]
        )
    grid = [[bin_label(lo, hi, kind) for lo, hi in bins]]
    for row in tax["row"]:
        line, (rlo, rhi) = [row], row["p_range"]
        for (lo, hi), b in zip(bins, grid[0], strict=True):
            hit = sel[(sel.row == row["id"]) & (sel.bin == b) & sel.status.ne("unverified")]
            if not hit.empty:
                per = list(zip(hit.competitor, hit.status, hit.strong.astype(bool), hit.decisive, strict=True))  # fmt: skip
                verdict = hit.status.iat[0] if per[0][3] else "weak_field"
                line.append((verdict, hit.competitor.iat[0], per))
            elif kind == "p" and (lo > rhi > 0 or (hi and hi < rlo)):
                line.append(("n/a", "", []))
            else:
                gap = row["fills"]["np" if kind == "np" else view]
                line.append(
                    ("unverified", gap if isinstance(gap, str) else gap.get(b, gap["*"]), [])
                )
        if any(box[2] for box in line[1:]):
            grid.append(line)
    return grid


# What the deciding competitor is to symbfitrs, by verdict.
ROLE = {"advantage": "Next best", "disadvantage": "Beaten by", "parity": "Parity with",
        "mixed": "Trade-off with", "unsettled": "Speed unclear vs"}  # fmt: skip


def caption(comps: dict, status: str, per: list) -> tuple[str, str] | None:
    """(role, competitor) under a verdict: the deciding comparison is the first decisive one.
    A box decided by no strong competitor says so instead."""
    if status == "weak_field":
        return ("Only weaker", "solvers run")
    if status == "unsolved":
        return ("Nobody reaches", "the target")
    decider = next((c for c, s, _, decisive in per if decisive and s in ORDER), None)
    return (f"{ROLE[status]}:", comps[decider]["short"]) if decider in comps else None


def box_id(label):
    return (
        label.replace(",", "")
        .replace("–", "-")
        .replace(">", "over-")
        .replace("n:p ", "np-")
        .replace("≤ ", "0-")
        .replace(" ", "")
    )


def md_matrix(tax: dict, grid: list[list], flags="", replay: bool = True) -> str:
    comps = tax["competitors"]
    head = (
        "| Problem / workload | " + " | ".join(grid[0]) + " |\n|---|" + "---|" * len(grid[0]) + "\n"
    )
    body = ""
    for row, *boxes in grid[1:]:
        cells = []
        ids = row.get("ids", [row["id"]] * len(boxes))
        for label, rid, (s, c, per) in zip(grid[0], ids, boxes, strict=True):
            cell = f"{SYMBOL[s]} {WORD.get(s, s)}"
            if per:
                if text := caption(comps, s, per):
                    cell += "<br>" + " ".join(text)
                cell += f"<br>{tally(per)}"
                if replay:
                    args = f"{rid} {box_id(label)}{flags}"
                    cell += f'<br>[Run](#rerun-a-box "uv run python -m bench.competitive run {args}") `{args}`'
            elif c:
                cell += f"<br>→ {c}"
            cells.append(cell)
        body += f"| {row['label']} | " + " | ".join(cells) + " |\n"
    return head + body


def md_panels(tax: dict, panels: list[tuple[str, list[list]]], flags="") -> str:
    """One table per objective, under its heading. Only the earlier protocol can be replayed."""
    return "\n".join(
        f"**{OBJECTIVES[obj]}**\n\n" + md_matrix(tax, grid, flags, replay=obj == LEGACY)
        for obj, grid in panels
    )


def tally(per: list) -> str:
    """Per-solver statuses as counts, least favourable first: '1▼ 2● 12▲'."""
    n = Counter(s for _, s, *_ in per)
    return " ".join(f"{n[s]}{SYMBOL[s]}" for s in RANK if n[s])


def svg_matrix(tax: dict, panels: list[tuple[str, list[list]]], title: str, note: str) -> str:
    """One stacked panel per objective, each its grid as coloured boxes; every status also
    carries its symbol and word. A strip of small squares under the verdict holds one square
    per solver compared: outlined strong ones first, each group worst to best."""
    comps, cw, lw, rh, sq, gap = tax["competitors"], 154, 300, 84, 9, 64
    ncol = len(panels[0][1][0])
    w = lw + cw * ncol + 10
    h = 36 + sum(gap + rh * (len(grid) - 1) for _, grid in panels) + 52
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'font-family="DejaVu Sans, sans-serif" font-size="12" role="img" aria-label="{esc(title)}">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="10" y="22" font-size="18" font-weight="bold" fill="#191919">{esc(title)}</text>']  # fmt: skip
    top = 36
    for obj, grid in panels:
        out.append(f'<text x="10" y="{top + 22}" font-size="15" font-weight="bold" fill="#191919">{esc(OBJECTIVES[obj])}</text>')  # fmt: skip
        for j, b in enumerate(grid[0]):
            out.append(
                f'<text x="{lw + cw * j + cw / 2}" y="{top + 50}" text-anchor="middle" fill="#191919">p {esc(b)}</text>'
            )
        for i, (row, *boxes) in enumerate(grid[1:]):
            y = top + gap - 4 + rh * i
            names = textwrap.wrap(row["label"], width=38)
            for k, name in enumerate(names):
                out.append(
                    f'<text x="14" y="{y + rh / 2 + 4 + 17 * (k - (len(names) - 1) / 2)}" font-weight="bold" fill="#243449">{esc(name)}</text>'
                )
            for j, (s, _c, per) in enumerate(boxes):
                x, ink = lw + cw * j, INK.get(s, "#191919")
                out.append(
                    f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{rh - 4}" rx="5" fill="{FILL[s]}"/>'
                )

                def label(offset, text, weight="normal", x=x, y=y, ink=ink, out=out):
                    out.append(
                        f'<text x="{x + cw / 2}" y="{y + offset}" text-anchor="middle" font-weight="{weight}" fill="{ink}">{esc(text)}</text>'
                    )

                label(21 if per else 46, f"{SYMBOL[s]} {WORD.get(s, s)}", "bold")
                for k, text in enumerate(caption(comps, s, per) or ()):
                    label(39 + 16 * k, text)
                x0 = (
                    x + (cw - sq * len(per)) / 2
                )  # on a white tray, so a square's colour reads true
                if per:
                    out.append(f'<rect x="{x0 - 1}" y="{y + 63}" width="{sq * len(per) + 2}" height="{sq + 2}" fill="#ffffff"/>')  # fmt: skip
                out += [f'<rect x="{x0 + sq * k}" y="{y + 64}" width="{sq - 1}" height="{sq}" fill="{FILL[t]}"'
                        + (' stroke="#191919" stroke-width="1.5"' if strong else "")
                        + f'><title>{esc(comps[comp]["label"])}{" (strong)" if strong else ""}: {t}</title></rect>'
                        for k, (comp, t, strong, _) in enumerate(per)]  # fmt: skip
        top += gap + rh * (len(grid) - 1)
    legend = "   ".join(f"{SYMBOL[s]} {WORD.get(s, s)}" for s in SYMBOL)
    out += [f'<text x="10" y="{h - 30}" fill="#666666">{legend} (only weaker solvers run). One square per competitor: outlined strong ones first, each group worst to best.</text>',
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
    objective = {o: i for i, o in enumerate(OBJECTIVES)}
    sel = verdicts(least_favourable(sel)).assign(
        k=lambda d: d.objective.map(objective) * 10**6 + d.row.map(order) * 1000 + d.bin.map(order)
    )
    head = ("| Objective | Row | p | Deciding competitor | Status | Problems / cases | Success, symbfitrs vs "
            "competitor (supported) | Δ points [95% CI] | Time ratio [95% CI] | Source |\n|---|---|---|---|---|---|---|---|---|---|\n")  # fmt: skip
    body = ""
    for _, r in sel.sort_values("k").iterrows():
        ss, sc = r.get("success_symbfitrs_supported"), r.get("success_competitor_supported")
        succ = f"{fmt(ss, '.0%')} vs {fmt(sc, '.0%')}" if pd.notna(ss) else "–"
        body += (f"| {r.objective} | {rows[r.row]} | {r.bin} | {comps[r.competitor]['label']} ({r.interface}) | "
                 f"{SYMBOL[r.status]} {WORD.get(r.status, r.status)} ({r.grade}) | {r.problems} / {r.cases} | {succ} | "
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


def split_table(cells: pd.DataFrame, tax: dict, split: dict, head: str = "Domain (suite)") -> str:
    comps = tax["competitors"]
    out = [f"| {head} | Objective | p bin | Status | Deciding competitor | Problems / cases "
           "| Success | Time ratio |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    order = {bin_label(lo, hi): i for i, (lo, hi) in enumerate(tax["policy"]["p_bins"])}
    order |= {o: i for i, o in enumerate(OBJECTIVES)}
    for _, c in cells.sort_values(
        ["row", "objective", "bin"], key=lambda k: k.map(order) if k.name != "row" else k
    ).iterrows():
        t = (
            "–"
            if pd.isna(c.get("time_ratio"))
            else f"{c.time_ratio:.2f}× [{c.ratio_lo:.2f}, {c.ratio_hi:.2f}]"
        )
        out.append(f"| {split[c.row][0]} | {c.objective} | {c.bin} | {WORD.get(c.status, c.status)} | {comps[c.competitor]['label']} "
                   f"| {c.problems} / {c.cases} | {c.success_symbfitrs:.0%} vs "
                   f"{c.success_competitor:.0%} | {t} |")  # fmt: skip
    return "\n".join(out)
