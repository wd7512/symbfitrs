"""R9: do the wins survive on #228's new empirical domains?

Hypothesis: on each #228 domain suite symbfitrs keeps ▲ at p ≤ 32. The map pools these suites
into the structured row; here each suite is its own row, scored by the map's own rules
(`bench.competitive.sweep_rows` and `least_favourable`) on the release sweep, so nothing is
re-run and no rule changes.

    uv run python -m bench.competitive.experiments.r9_domains [--out DIR]
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from bench.competitive import BASE, applications, release_sweep, split_cells, split_table


def report(argv, experiment, title, head, split=None) -> int:
    tax = tomllib.loads((BASE / "taxonomy.toml").read_text())
    src = release_sweep(tax)
    out = BASE / "evidence" / f"{experiment.lower()}-{src['release']}"
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--out", type=Path, default=out)
    out = ap.parse_args(argv).out
    if split is None:
        split = applications(tax)
    cells = split_cells(tax, split)
    out.mkdir(parents=True, exist_ok=True)
    cells.drop(columns="interface").to_csv(out / "cells.csv", index=False)
    md = split_table(cells, tax, split, head)
    (out / "report.md").write_text(f"# {experiment} {title} ({src['id']}, strict target)\n\n{md}\n")
    print(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    return report(argv, "R9", "by domain", "Domain (suite)")


if __name__ == "__main__":
    raise SystemExit(main())
