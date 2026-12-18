"""R8: are the structured-row wins real recoveries or best-found artefacts?

Hypothesis: under known-parameter references the structured p 9–32 strict success (45%) rises
above 70% and the status holds. This splits the map's structured row by the reference type
each suite is already scored against in the release sweep: a known zero loss (noise-free
synthetic) or the best loss found by any solver (measured data). Parameter recovery, the other
half of R8, needs the recovery reports of PR #236 and is not measured here.

    uv run python -m bench.experiments.r8_reference_types [--out docs/competitive/evidence/r8-0.4.0]
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from bench.competitive import BASE
from bench.experiments.r9_domains import SOURCE, split_cells, table

EMPIRICAL = ["stringer2019_gratings", "xps_spectra", "soil_retention", "impedance", "ecoli_growth"]
REFERENCES = {
    "known": (
        "Known zero (synthetic coupled tanh and shapes)",
        [
            {"suite": "synthetic_scale", "models": ["coupled_tanh"]},
            {"suite": "synthetic_scale", "dataset": "shapes"},
        ],
    ),
    "best_found": ("Best found (measured data)", [{"suite": s} for s in EMPIRICAL]),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=BASE / "evidence" / "r8-0.4.0")
    a = ap.parse_args(argv)
    tax = tomllib.loads((BASE / "taxonomy.toml").read_text())
    cells = split_cells(tax, REFERENCES)
    a.out.mkdir(parents=True, exist_ok=True)
    cells.drop(columns=["rank", "d", "t", "m"]).to_csv(a.out / "cells.csv", index=False)
    md = table(cells, tax, REFERENCES, head="Structured row, reference type")
    (a.out / "report.md").write_text(f"# R8 by reference type ({SOURCE}, strict target)\n\n{md}\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
