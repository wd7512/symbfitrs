"""Which comparisons may decide a box.

Each taxonomy row names, before any cell is computed, the competitors that are the state of
the art for that workload (``strong``). A comparison is strong when its competitor is on the
row's list and was given exact derivatives: a finite-difference Jacobian measures the harness
as much as the algorithm. A box whose measured comparisons are all weak has no verdict.
"""

from __future__ import annotations

FINITE_DIFFERENCES = "finite differences"


def is_strong(tax: dict, row: str, competitor: str, interface: str) -> bool:
    declared = next((r.get("strong", []) for r in tax["row"] if r["id"] == row), [])
    return competitor in declared and FINITE_DIFFERENCES not in interface


def home_row(tax: dict, match: list[dict]) -> str:
    """The taxonomy row that holds every rule in ``match`` verbatim (for split tables)."""
    for row in tax["row"]:
        if all(m in row.get("match", []) for m in match):
            return row["id"]
    raise ValueError(f"no taxonomy row holds {match}")
