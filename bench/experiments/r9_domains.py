"""R9: do the wins survive on #228's new empirical domains?

Hypothesis: on each #228 domain suite symbfitrs keeps ▲ at p ≤ 32. The map pools these suites
into the structured row; here each suite is its own row, scored by the map's own rules
(`bench.competitive.sweep_rows` and `least_favourable`) on the release sweep, so nothing is
re-run and no rule changes.

    uv run python -m bench.experiments.r9_domains [--out docs/competitive/evidence/r9-0.4.0]
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import pandas as pd

from bench.competitive import BASE, bin_label, least_favourable, sweep_rows

# #228 domain -> (label, match rules) in the release sweep. Chemistry sorption has no suite yet;
# economics (pstr_investment) runs in the sweep but its results are not published (data rights).
DOMAINS = {
    s: (label, [{"suite": s}])
    for s, label in {
        "ecoli_growth": "Biology (E. coli growth)",
        "soil_retention": "Soil physics (Hohenbrink retention)",
        "impedance": "Electrical physics (measured impedance)",
        "xps_spectra": "Chemistry (XPS spectra)",
    }.items()
}
SOURCE = "sweep-0.4.0"


def split_cells(tax: dict, split: dict, source: str = SOURCE) -> pd.DataFrame:
    """Least-favourable strict-target status per (split row, p bin); ``split`` maps a row id to
    (label, match rules), replacing the taxonomy's rows."""
    src = next(s for s in tax["source"] if s["id"] == source)
    rows = [dict(id=k, match=m) for k, (_, m) in split.items()]
    reg = pd.DataFrame(sweep_rows(tax | {"row": rows}, src))
    reg = reg[(reg.view == "runtime") & (reg.bin_kind == "p") & (reg.target == "strict")]
    return least_favourable(reg.reindex(columns=[*reg.columns, "rss_ratio"]))  # sweep: no RSS


def table(cells: pd.DataFrame, tax: dict, split: dict, head: str = "Domain (suite)") -> str:
    comps = tax["competitors"]
    out = [f"| {head} | p bin | Status | Least favourable competitor | Problems / cases "
           "| Success | Time ratio |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    order = {bin_label(lo, hi): i for i, (lo, hi) in enumerate(tax["policy"]["p_bins"])}
    for _, c in cells.sort_values(
        ["row", "bin"], key=lambda k: k.map(order) if k.name == "bin" else k
    ).iterrows():
        t = (
            "–"
            if pd.isna(c.time_ratio)
            else f"{c.time_ratio:.2f}× [{c.ratio_lo:.2f}, {c.ratio_hi:.2f}]"
        )
        out.append(f"| {split[c.row][0]} | {c.bin} | {c.status} | {comps[c.competitor]['label']} "
                   f"| {c.problems} / {c.cases} | {c.success_symbfitrs:.0%} vs "
                   f"{c.success_competitor:.0%} | {t} |")  # fmt: skip
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=BASE / "evidence" / "r9-0.4.0")
    a = ap.parse_args(argv)
    tax = tomllib.loads((BASE / "taxonomy.toml").read_text())
    cells = split_cells(tax, DOMAINS)
    a.out.mkdir(parents=True, exist_ok=True)
    cells.drop(columns=["rank", "d", "t", "m"]).to_csv(a.out / "cells.csv", index=False)
    md = table(cells, tax, DOMAINS)
    (a.out / "report.md").write_text(f"# R9 by domain ({SOURCE}, strict target)\n\n{md}\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
