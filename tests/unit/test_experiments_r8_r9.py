"""R8/R9: split views reuse the map's rules, so a split equal to a map row reproduces it."""

import tomllib

import pandas as pd
import pytest

from bench.competitive import BASE, applications, release_sweep, split_cells, split_table
from bench.competitive.experiments.r8_reference_types import REFERENCES

TAX = tomllib.loads((BASE / "taxonomy.toml").read_text())


def test_split_of_a_map_row_reproduces_the_register():
    row = next(r for r in TAX["row"] if r["id"] == "dense_small")
    sweep = [m for m in row["match"] if not m["suite"].startswith("r1_")]
    cells = split_cells(TAX, {"dense_small": ("Small dense", sweep)})
    reg = pd.read_csv(BASE / "register.csv")
    reg = reg[(reg.view == "runtime") & (reg.bin_kind == "p") & (reg.target == "strict")]
    reg = reg[(reg.row == "dense_small") & (reg.source == release_sweep(TAX)["id"])]
    assert len(cells) and set(cells.objective) == {"recovery", "fixed", "competitive"}
    for _, c in cells[cells.status.ne("weak_field")].iterrows():
        hit = reg[
            (reg.bin == c.bin) & (reg.competitor == c.competitor) & (reg.objective == c.objective)
        ]
        assert hit.status.iat[0] == c.status


def test_r9_and_r8_tables_cover_every_split():
    for split in (applications(TAX), REFERENCES):
        cells = split_cells(TAX, split)
        assert set(cells.row) == set(split)
        md = split_table(cells, TAX, split)
        assert all(label in md for label, _ in split.values())


def test_release_sweep_follows_replacement_and_rejects_ambiguous_sources():
    old = release_sweep(TAX)
    new = old | {"id": "next", "release": "1.0.0"}
    replaced = old | {"superseded_by": new["id"]}
    assert release_sweep({"source": [replaced, new]}) == new
    for sources in ([replaced], [old, new]):
        with pytest.raises(ValueError, match="one active release"):
            release_sweep({"source": sources})
