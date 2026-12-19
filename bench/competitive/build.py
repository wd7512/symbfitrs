"""Write (or ``--check``) every generated file: register, map SVG and doc blocks."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .register import (
    BASE,
    DOC,
    applications,
    least_favourable,
    pilot_rows,
    read_pilot,
    release_sweep,
    split_cells,
    sweep_rows,
    taxonomy,
)
from .render import (
    evidence_table,
    matrix,
    md_matrix,
    pareto_table,
    ram_table,
    split_table,
    svg_matrix,
)


def render(path: Path, blocks: dict[str, str]) -> str:
    doc = path.read_text()
    for name, text in blocks.items():
        pat = re.compile(rf"(<!-- generated:{name} -->\n).*?(<!-- /generated -->)", re.S)
        doc, count = pat.subn(lambda m, text=text: m[1] + text + m[2], doc)
        if count != 1:
            raise SystemExit(f"{path.name}: expected one block {name}")
    return doc


def build(check: bool) -> int:
    tax = taxonomy()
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
        "strong",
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
            "The least favourable strong competitor (declared per row, exact derivatives) or any competitor that beats symbfitrs sets the colour.",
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
