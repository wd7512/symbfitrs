"""Write (or ``--check``) every generated file: register, map SVG and doc blocks."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .register import (
    BASE,
    DOC,
    LEGACY,
    OBJECTIVES,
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
    md_panels,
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
        "objective",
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
    reg = reg.sort_values(lead[:7], kind="stable").reset_index(drop=True)
    cells = least_favourable(reg, per_competitor=True)
    runtime = panels(tax, cells, "runtime", "p", "strict")
    blocks = {
        "runtime-strict": md_panels(tax, runtime),
        "runtime-loose": md_panels(
            tax, panels(tax, cells, "runtime", "p", "loose"), " --target loose"
        ),
        "runtime-np": md_panels(tax, panels(tax, cells, "runtime", "np", "strict")),
        "memory": md_panels(tax, panels(tax, cells, "memory", "p", None), " --view memory"),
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
            "The least favourable strong competitor (declared per row, exact derivatives) or any competitor that beats symbfitrs sets the colour. Rows without evidence for an objective are left out.",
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


def panels(tax: dict, cells: pd.DataFrame, view: str, kind: str, target: str | None) -> list:
    """(objective, grid) for each objective with evidence. On runtime views the pilot (earlier
    protocol, its own target) fills legacy boxes the sweeps left unverified."""
    out = []
    for obj in OBJECTIVES:
        grid = matrix(tax, cells, view, kind, target, obj)
        if obj == LEGACY and view == "runtime":
            pilot = matrix(tax, cells[cells.grade.eq("pilot")], view, kind, None, obj)
            extra = {line[0]["id"]: line for line in pilot[1:]}
            for line in grid[1:]:
                for j, box in enumerate(extra.get(line[0]["id"], [])[1:], 1):
                    if line[j][0] == "unverified" and box[0] != "unverified":
                        line[j] = box
        if kind == "p":  # p ranges don't overlap; observations-per-parameter bins would
            grid = join(grid)
        if len(grid) > 1:
            out.append((obj, grid))
    return out


def join(grid: list[list]) -> list[list]:
    """Fold each row with ``joins`` into its host's line, box by box where the host is n/a.
    ``ids`` keeps the taxonomy row behind each box, for its rerun command."""
    lines = {line[0]["id"]: line for line in grid[1:]}
    for row, *boxes in grid[1:]:
        host = lines.get(row.get("joins", {}).get("row"))
        if not host:
            continue
        mine = [box[0] == "n/a" for box in host[1:]]
        ids = [row["id"] if take else host[0]["id"] for take in mine]
        host[0] = host[0] | {"label": row["joins"]["label"], "ids": ids}
        host[1:] = [
            new if take else old for old, new, take in zip(host[1:], boxes, mine, strict=True)
        ]
        del lines[row["id"]]
    return [grid[0], *lines.values()]
