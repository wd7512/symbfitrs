"""Run the tier CLI against controlled paired fit evidence."""

import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from bench.tiers import __main__ as gate
from bench.tiers.cases import Case
from bench.tiers.worker import pack


@pytest.mark.parametrize(
    "scenario, finding, drift",
    [
        ("clean", None, None),
        ("equivalent", None, None),
        ("residual", None, "median loss"),
        ("parameters", None, "parameter recovery"),
        ("missing", "missing candidate parameter_error", None),
        ("missing_nonfinite", "missing candidate nonfinite", None),
        ("nonfinite_increase", None, "non-finite evaluation count"),
        ("deadline", None, "loss at the deadline"),
        ("rank", "minimum-norm rank-deficient solution worsened", "parameter recovery"),
        ("no_reference", None, None),
    ],
)
def test_quality_through_tier_entry_points(monkeypatch, tmp_path, scenario, finding, drift):
    reference = None if scenario == "no_reference" else [1.0, 2.0]
    case = asdict(
        Case(
            "controlled",
            "a*x + b",
            [[0, 1]],
            [1, 3],
            [1, 2],
            1.0,
            5.0,
            truth=reference,
            equivalent_truth=[[2.0, 1.0]],
            param_tol=0.01,
            minimum_norm=5**0.5 if scenario == "rank" else None,
        )
    )

    def fit_record(case, candidate):
        params = [1.0, 2.0]
        if candidate and scenario == "equivalent":
            params = [2.0, 1.0]
        if candidate and scenario in {"parameters", "rank"}:
            params = [1.001, 2.0]
        fit = SimpleNamespace(
            params=params,
            loss=0.5 if candidate and scenario in {"residual", "deadline"} else 0.1,
            status="deadline" if scenario == "deadline" else "converged",
            time_ms=0.5 if candidate else 1.0,
            n_nonfinite=int(candidate and scenario == "nonfinite_increase"),
        )
        record = pack(case, fit, fit.time_ms)
        if candidate and scenario == "missing":
            del record["parameter_error"]
        if candidate and scenario == "missing_nonfinite":
            record["nonfinite"] = None
        return record

    def measure(args, cases, directory):
        def block(candidate):
            records = [fit_record(current, candidate) for current in cases]
            batch_ms = None
            if args.tier == "tier3":
                records.append(fit_record({**cases[-1], "id": "batch/throughput"}, candidate))
                batch_ms = 1.0 if candidate else 2.0
            return {
                "cases": records,
                "wall_ms": 1.0 if candidate else 2.0,
                "batch_ms": batch_ms,
            }

        pair = (block(False), block(True))
        return [pair] * gate.ROUNDS[args.tier], 1.0, "fixture", ["old", "new"]

    # A separate throughput case satisfies the Tier 3 release checks.
    throughput = {**case, "id": "throughput", "batch": True}
    monkeypatch.setattr(
        gate, "build_cases", lambda tier: [case, throughput] if tier == "tier3" else [case]
    )
    monkeypatch.setattr(gate, "measure", measure)
    monkeypatch.setattr(gate, "resolve", lambda sha: sha)
    monkeypatch.setattr(gate, "loc_at", {"old": 100, "new": 50}.__getitem__)
    for tier in gate.ROUNDS:
        report = tmp_path / f"{tier}.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "bench.tiers",
                "run",
                "--tier",
                tier,
                "--mode",
                "speed",
                "--base-sha",
                "old",
                "--cand-sha",
                "new",
                "--base-python",
                "old/python",
                "--cand-python",
                "new/python",
                "--base-bytes",
                "100",
                "--cand-bytes",
                "50",
                "--summary-md",
                str(report.with_suffix(".md")),
                "--summary-json",
                str(report),
            ],
        )
        assert gate.main() == int(finding is not None)
        summary = json.loads(report.read_text())
        assert summary["speed_failures"] == []
        controlled = summary["cases"]["controlled"]
        findings = [item for item in summary["quality_failures"] if item.startswith("controlled:")]
        if finding:
            assert any(item.startswith(f"controlled: {finding}") for item in findings)
        else:
            assert findings == []
        # Drift on a case that stays solved is reported, never blocking.
        worse = summary["quality_drift"]["worse"]
        assert (f"controlled: {drift}" in worse) if drift else worse == []
        if scenario == "missing_nonfinite":
            assert len(findings) == 1
        if scenario in {"residual", "parameters"}:
            assert controlled["base"]["solved"] and controlled["candidate"]["solved"]
        assert ("parameter_error" in controlled["quality_not_applicable"]) == (
            scenario == "no_reference"
        )


@pytest.mark.parametrize(
    "times, losses, final_loss, expected",
    [
        (None, None, 0.1, 1.0),
        (None, None, 2.0, None),
        (np.array([0.2, 0.4, 0.6]), np.array([2.0, 1.0, 0.1]), 0.1, 0.4),
    ],
)
def test_target_evidence_from_fit(times, losses, final_loss, expected):
    case = {"id": "a", "truth": None, "p0": [1.0], "target_loss": 1.0}
    fit = SimpleNamespace(
        params=[1.0],
        status="stalled",
        loss=final_loss,
        time_ms=1.0,
        history_ms=times,
        history_loss=losses,
    )
    assert pack(case, fit, 2.0)["target_ms"] == expected
    fit.history_ms, fit.history_loss = [0.5], None
    with pytest.raises(ValueError, match="a: fit history times and losses have different lengths"):
        pack(case, fit, 2.0)
