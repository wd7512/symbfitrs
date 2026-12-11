"""Census of non-finite-Jacobian aborts in the LM core (evidence tool, not a solver change).

For each case it records the final status, the best loss against the case's target loss, the
parameter / rank errors the gate would check (``bench/gate/quality.py``, ``worker.py``), the
tracker's non-finite-Jacobian abort count, and the budget left unused when the fit exited.
Aborts are split into three buckets:

``abort_at_target``
    The abort fired after the best point found already met the target loss and every
    tolerance the gate checks (parameter tolerance where ``truth`` is known, ``RANK_TOL``
    where ``minimum_norm`` is known). Such a case would have counted as solved had the fit
    finished instead of aborting.
``abort_before_any_progress``
    The abort fired with no accepted LM step yet (``jacobian_abort_steps == 0``) and the
    best point was not at target.
``abort_after_progress_not_at_target``
    The abort fired after at least one accepted step, but the best point was not at target.

Usage (from the repository root)::

    uv run python -m bench.census --set panel+frontier --available-only
    uv run python -m bench.census --set panel+frontier --json census.json --csv census.csv

``--available-only`` builds only the suites that need no downloaded data (synthetic,
reproducers, mgh, synthetic_scale) and intersects them with the requested set, reporting how
many ids were skipped. Without it the full gate workload is built, which needs
``data/external/`` (see ``bench/fetch.py``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from bench.gate.quality import DEADLINE_MULT, RANK_TOL, solved

PANEL_FILE = Path(__file__).resolve().parent / "panel" / "panel-v1.json"
ABORT_BUCKETS = (
    "abort_at_target",
    "abort_before_any_progress",
    "abort_after_progress_not_at_target",
)


def _finite(value):
    return value if value is not None and math.isfinite(value) else None


def _errors(case, params, finite_params):
    """Parameter and rank errors, computed exactly as ``bench/gate/worker.py`` does."""
    parameter_error = None
    if case.get("truth") is not None and finite_params:
        targets = np.array([case["truth"], *case.get("equivalent_truth", [])], dtype=float)
        relative = np.abs(params - targets) / np.maximum(np.abs(targets), 1)
        parameter_error = _finite(float(np.min(np.max(relative, axis=1))))
    rank_error = None
    if case.get("minimum_norm") is not None and finite_params:
        rank_error = _finite(abs(float(np.linalg.norm(params)) - case["minimum_norm"]))
    return parameter_error, rank_error


def _tolerance_ok(known, error, tol):
    """True/False where the gate checks a tolerance, None where it does not check one."""
    if not known:
        return None
    return error is not None and error <= tol


def make_record(case, result, effective_budget_ms):
    """One census row from a ``symbfitrs`` fit result, against ``case``'s target/tolerances."""
    params = np.asarray(result.params, dtype=float)
    finite_params = bool(len(params) == len(case["p0"]) and np.all(np.isfinite(params)))
    parameter_error, rank_error = _errors(case, params, finite_params)
    loss = _finite(float(result.loss))
    time_ms = _finite(float(result.time_ms))
    n_abort = int(getattr(result, "n_jacobian_abort", 0))
    abort_loss = _finite(float(getattr(result, "jacobian_abort_best_loss", float("inf"))))
    parameter_ok = _tolerance_ok(case.get("truth") is not None, parameter_error, case["param_tol"])
    rank_ok = _tolerance_ok(case.get("minimum_norm") is not None, rank_error, RANK_TOL)
    record = {
        "id": case["id"],
        "status": result.status,
        "message": result.message,
        "loss": loss,
        "best_loss": loss,
        "target_loss": float(case["target_loss"]),
        "at_loss_target": loss is not None and loss <= case["target_loss"],
        "finite_params": finite_params,
        "parameter_error": parameter_error,
        "param_tol": float(case["param_tol"]) if case.get("truth") is not None else None,
        "parameter_ok": parameter_ok,
        "rank_error": rank_error,
        "rank_tol": RANK_TOL if case.get("minimum_norm") is not None else None,
        "rank_ok": rank_ok,
        "minimum_norm": case.get("minimum_norm"),
        "nfev": int(result.nfev),
        "steps": int(result.steps),
        "n_nonfinite": int(getattr(result, "n_nonfinite", 0)),
        "time_ms": time_ms,
        "budget_ms": float(effective_budget_ms),
        "budget_left_ms": None if time_ms is None else float(effective_budget_ms) - time_ms,
        "n_jacobian_abort": n_abort,
        "jacobian_abort_best_loss": abort_loss,
        "jacobian_abort_steps": int(getattr(result, "jacobian_abort_steps", 0)),
    }
    record["gate_solved"] = solved(case, record)
    record["bucket"] = classify(case, record)
    return record


def error_record(case, message, effective_budget_ms):
    """One census row for a case whose fit could not run at all."""
    record = {
        "id": case["id"],
        "status": "error",
        "message": message,
        "loss": None,
        "best_loss": None,
        "target_loss": float(case["target_loss"]),
        "at_loss_target": False,
        "finite_params": False,
        "parameter_error": None,
        "param_tol": float(case["param_tol"]) if case.get("truth") is not None else None,
        "parameter_ok": None,
        "rank_error": None,
        "rank_tol": RANK_TOL if case.get("minimum_norm") is not None else None,
        "rank_ok": None,
        "minimum_norm": case.get("minimum_norm"),
        "nfev": 0,
        "steps": 0,
        "n_nonfinite": 0,
        "time_ms": None,
        "budget_ms": float(effective_budget_ms),
        "budget_left_ms": None,
        "n_jacobian_abort": 0,
        "jacobian_abort_best_loss": None,
        "jacobian_abort_steps": 0,
    }
    record["gate_solved"] = False
    record["bucket"] = classify(case, record)
    return record


def _at_target(record):
    """Whether the best point at abort time met the target loss and checked tolerances."""
    loss = record["jacobian_abort_best_loss"] if record["n_jacobian_abort"] else record["loss"]
    return bool(
        record["finite_params"]
        and loss is not None
        and loss <= record["target_loss"]
        and record["parameter_ok"] is not False
        and record["rank_ok"] is not False
    )


def classify(case, record):
    """The mutually exclusive bucket for one row (see the module docstring)."""
    if record["gate_solved"]:
        return "solved"
    if record["n_jacobian_abort"] > 0:
        if _at_target(record):
            return "abort_at_target"
        if record["jacobian_abort_steps"] == 0:
            return "abort_before_any_progress"
        return "abort_after_progress_not_at_target"
    return "not_solved_no_abort"


def summarize(rows):
    """Counts over census rows: statuses, aborts and the abort split."""
    buckets = Counter(row["bucket"] for row in rows)
    aborts = [row for row in rows if row["n_jacobian_abort"] > 0]
    left = [row["budget_left_ms"] for row in aborts if row["budget_left_ms"] is not None]
    return {
        "cases": len(rows),
        "gate_solved": buckets["solved"],
        "by_status": dict(sorted(Counter(row["status"] for row in rows).items())),
        "by_bucket": dict(sorted(buckets.items())),
        "jacobian_abort_cases": len(aborts),
        "jacobian_aborts_total": sum(row["n_jacobian_abort"] for row in rows),
        "abort_at_target": buckets["abort_at_target"],
        "abort_before_any_progress": buckets["abort_before_any_progress"],
        "abort_after_progress_not_at_target": buckets["abort_after_progress_not_at_target"],
        "failure_nonfinite_jacobian": sum(
            row["status"] == "failure" and row["message"] == "non-finite Jacobian" for row in rows
        ),
        "abort_budget_left_ms": (
            {
                "min": min(left),
                "median": statistics.median(left),
                "max": max(left),
            }
            if left
            else None
        ),
    }


def summary_line(summary):
    """The one-line summary printed after the table."""
    statuses = ",".join(f"{k}={v}" for k, v in summary["by_status"].items())
    return (
        f"SUMMARY cases={summary['cases']} solved={summary['gate_solved']} "
        f"jacobian_abort_cases={summary['jacobian_abort_cases']} "
        f"jacobian_aborts_total={summary['jacobian_aborts_total']} "
        f"abort_at_target={summary['abort_at_target']} "
        f"abort_before_any_progress={summary['abort_before_any_progress']} "
        f"abort_after_progress_not_at_target={summary['abort_after_progress_not_at_target']} "
        f"statuses={statuses}"
    )


def available_cases():
    """Cases buildable without downloaded data: synthetic, reproducers, mgh, synthetic_scale."""
    from bench.gate import workload

    cases = []
    synthetic, _ = workload._synthetic_panel(workload.SYNTHETIC_CASES)
    cases.extend(asdict(case) for case in synthetic)
    cases.extend(asdict(case) for case in workload._reproducers())
    for suite in ("mgh", "synthetic_scale"):
        cases.extend(asdict(case) for case in workload._suite(suite, 25.0))
    return cases


def build_cases(set_name, available_only):
    """Resolve ``set_name`` to case dicts; returns ``(cases, skipped_ids)``."""
    from bench.gate.panel import load as load_panel
    from bench.gate.workload import build_workload

    spec = load_panel()
    if set_name == "workload":
        ids = None
    elif set_name == "panel+frontier":
        ids = spec["panel"] + spec["frontier"]
    else:
        ids = list(spec[set_name])
    if available_only:
        by_id = {case["id"]: case for case in available_cases()}
        if ids is None:
            return list(by_id.values()), []
        return [by_id[cid] for cid in ids if cid in by_id], [cid for cid in ids if cid not in by_id]
    rows = build_workload()
    if ids is None:
        return rows, []
    by_id = {case["id"]: case for case in rows}
    missing = [cid for cid in ids if cid not in by_id]
    if missing:
        raise ValueError(f"ids missing from the workload: {missing[:5]}")
    return [by_id[cid] for cid in ids], []


def run_cases(cases, deadline_mult):
    """Fit every case once at ``budget_ms * deadline_mult`` (the gate quality rule by default)."""
    import symbfitrs

    models, rows = {}, []
    for i, case in enumerate(cases):
        effective = case["budget_ms"] * deadline_mult
        try:
            key = (case["expr"], tuple(case["variables"]), tuple(case["names"] or ()))
            if key not in models:
                models[key] = symbfitrs.compile(case["expr"], case["variables"], case["names"])
            result = models[key].fit(
                np.asarray(case["x"], dtype=float),
                np.asarray(case["y"], dtype=float),
                p0=case["p0"],
                weights=case["weights"],
                budget_ms=effective,
            )
            rows.append(make_record(case, result, effective))
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            rows.append(error_record(case, str(exc), effective))
        if (i + 1) % 200 == 0:
            print(f"census: {i + 1}/{len(cases)} cases", file=sys.stderr, flush=True)
    return rows


def _fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def format_table(rows):
    """The per-case table: status, losses, errors, abort count and budget left."""
    columns = (
        "id",
        "status",
        "loss",
        "target_loss",
        "parameter_error",
        "rank_error",
        "n_jacobian_abort",
        "jacobian_abort_steps",
        "bucket",
        "budget_left_ms",
    )
    lines = [" ".join(columns), " ".join("-" * len(name) for name in columns)]
    for row in rows:
        lines.append(" ".join(_fmt(row[name]) for name in columns))
    return "\n".join(lines)


def write_outputs(rows, summary, meta, json_path, csv_path):
    if json_path is not None:
        payload = {"meta": meta, "summary": summary, "rows": rows}
        json_path.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    if csv_path is not None and rows:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parser():
    result = argparse.ArgumentParser(prog="python -m bench.census")
    result.add_argument(
        "--set",
        choices=("panel", "frontier", "panel+frontier", "stc", "workload"),
        default="panel+frontier",
        help="panel-v1 ids to census (default: panel+frontier, the gate's scored population)",
    )
    result.add_argument(
        "--available-only",
        action="store_true",
        help="only suites needing no downloaded data; skipped ids are reported",
    )
    result.add_argument(
        "--deadline-mult",
        type=float,
        default=DEADLINE_MULT,
        help=f"× the case budget per fit (default: {DEADLINE_MULT}, the gate quality rule)",
    )
    result.add_argument(
        "--table",
        choices=("all", "aborts", "none"),
        default="all",
        help="per-case table on stdout: every case, abort cases only, or none",
    )
    result.add_argument("--json", type=Path, default=None, help="write rows+summary as JSON")
    result.add_argument("--csv", type=Path, default=None, help="write rows as CSV")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        cases, skipped = build_cases(args.set, args.available_only)
    except (FileNotFoundError, ValueError) as exc:
        print(f"census: cannot build the {args.set} cases: {exc}", file=sys.stderr)
        print(
            "fetch the external suites first, or rerun with --available-only:\n"
            "  uv run python -m bench.fetch nist fitbenchmarking stringer2019",
            file=sys.stderr,
        )
        return 2
    skipped_by_prefix = dict(sorted(Counter(cid.split("/")[0] for cid in skipped).items()))
    meta = {
        "set": args.set,
        "available_only": args.available_only,
        "suites": (
            "local-only: synthetic, reproducer, mgh, synthetic_scale"
            if args.available_only
            else "full gate workload"
        ),
        "deadline_mult": args.deadline_mult,
        "rank_tol": RANK_TOL,
        "n_cases": len(cases),
        "skipped": {"total": len(skipped), "by_prefix": skipped_by_prefix},
        "panel_file": str(PANEL_FILE),
    }
    print(
        f"census: set={args.set} cases={len(cases)} skipped={len(skipped)} "
        f"{skipped_by_prefix} deadline_mult={args.deadline_mult}",
        file=sys.stderr,
        flush=True,
    )
    rows = run_cases(cases, args.deadline_mult)
    summary = summarize(rows)
    if args.table == "all":
        print(format_table(rows))
    elif args.table == "aborts":
        print(format_table([row for row in rows if row["n_jacobian_abort"] > 0]))
    print(summary_line(summary))
    write_outputs(rows, summary, meta, args.json, args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
