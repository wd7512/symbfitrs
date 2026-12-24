"""Deterministic quality (PLAN_0_3_0.md §6.2) and the bench signature (§6.3).

The quality run fits every case once with a deadline ``DEADLINE_MULT`` times the case's
budget. Panel and frontier cases end by convergence or stall long before it, so the record
depends only on the code and the data. A case counts as solved only when its fit *finished*
(``converged`` or ``stalled``) at the target: a fit that runs into the stretched deadline
is not a code-determined outcome and never counts.
"""

import hashlib
import json

from bench.metrics import reaches

from .policy import POLICY

DEADLINE_MULT = POLICY["quality"]["deadline_mult"]
RANK_TOL = POLICY["quality"]["rank_tol"]
FINISHED = ("converged", "stalled")


def solved(case: dict, record: dict) -> bool:
    """The Tier 3 target rule, restricted to fits that finished on their own.

    Bug cases about the status (bugs.py) add to it: ``stuck`` also accepts an honest
    "stalled" with a wrong answer, and ``converges`` requires "converged" for a right one.
    """
    if record["status"] not in FINISHED or not record["finite_params"]:
        return False
    if case.get("stuck") and record["status"] == "stalled":
        return True
    if case.get("converges") and record["status"] != "converged":
        return False
    loss = record["loss"]
    if not reaches(loss, 0.0, case["target_loss"], 0.0):
        return False
    if case["truth"] is not None:
        error = record["parameter_error"]
        if error is None or error > case["param_tol"]:
            return False
    if case.get("minimum_norm") is not None:
        error = record["rank_error"]
        if error is None or error > RANK_TOL:
            return False
    return True


def outcomes(cases: list[dict], records: list[dict]) -> dict[str, bool]:
    ids = [case["id"] for case in cases]
    if [record["id"] for record in records] != ids:
        raise ValueError("quality records do not match the case list")
    return {case["id"]: solved(case, record) for case, record in zip(cases, records, strict=True)}


def compare(panel: list[str], frontier: list[str], base: dict, cand: dict) -> dict:
    """Lost and gained cases and the solved count S (panel + frontier) of each side."""
    scored = panel + frontier
    lost = [case for case in panel if base[case] and not cand[case]]
    return {
        "lost": lost,
        "lost_frontier": [case for case in frontier if base[case] and not cand[case]],
        "gained": [case for case in scored if cand[case] and not base[case]],
        "panel_unsolved_by_base": [case for case in panel if not base[case]],
        "s_base": sum(base[case] for case in scored),
        "s_cand": sum(cand[case] for case in scored),
        "panel_size": len(panel),
        "frontier_size": len(frontier),
    }


def unconverged(solved: dict, base: list[dict], cand: list[dict]) -> list[str]:
    """Fits dev solves and calls "converged" that the candidate no longer does."""
    return [
        b["id"]
        for b, c in zip(base, cand, strict=True)
        if solved[b["id"]] and b["status"] == "converged" != c["status"]
    ]


def _round(value, digits=10):
    return None if value is None else float(f"{value:.{digits - 1}e}")


def signature(records: list[dict]) -> str:
    """SHA-256 over each case's status, nfev, steps and loss (10 significant digits)."""
    rows = [[r["id"], r["status"], r["nfev"], r["steps"], _round(r["loss"])] for r in records]
    encoded = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()
