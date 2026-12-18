"""R8/R9: split views reuse the map's rules, so a split equal to a map row reproduces it."""

import tomllib

import pandas as pd

from bench.competitive import BASE
from bench.experiments.r8_reference_types import REFERENCES
from bench.experiments.r9_domains import DOMAINS, split_cells, table

TAX = tomllib.loads((BASE / "taxonomy.toml").read_text())


def test_split_of_a_map_row_reproduces_the_register():
    row = next(r for r in TAX["row"] if r["id"] == "dense_small")
    sweep = [m for m in row["match"] if not m["suite"].startswith("r1_")]
    cells = split_cells(TAX, {"dense_small": ("Small dense", sweep)})
    reg = pd.read_csv(BASE / "register.csv")
    reg = reg[(reg.view == "runtime") & (reg.bin_kind == "p") & (reg.target == "strict")]
    reg = reg[(reg.row == "dense_small") & (reg.source == "sweep-0.4.0")]
    for _, c in cells.iterrows():
        hit = reg[(reg.bin == c.bin) & (reg.competitor == c.competitor)]
        assert hit.status.iat[0] == c.status


def test_r9_and_r8_tables_cover_every_split():
    for split in (DOMAINS, REFERENCES):
        cells = split_cells(TAX, split)
        assert set(cells.row) == set(split)
        md = table(cells, TAX, split)
        assert all(label in md for label, _ in split.values())
