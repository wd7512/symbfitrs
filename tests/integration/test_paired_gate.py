from types import SimpleNamespace

import pytest

from bench.tiers.__main__ import retry_timing
from bench.tiers.ci import options, select
from bench.tiers.report import compare, paired_ratio, solved


def case(case_id):
    return dict(
        id=case_id,
        budget_ms=25.0,
        target_loss=1e-7,
        truth=[1.0],
        param_tol=1e-4,
        batch=False,
        rank_deficient=False,
    )


def observation(case_id, loss, **fields):
    return {
        "id": case_id,
        "loss": loss,
        "parameter_error": 0.0,
        "status": "stalled",
        "finite_params": True,
        "nonfinite": 0,
        "wall_ms": 2.0,
        "rust_ms": 1.0,
        "target_ms": 1.0 if loss is not None and loss <= 1e-7 else None,
        **fields,
    }


def run_options():
    return SimpleNamespace(
        tier="tier1", mode="feature", aa=False, advisory_speed=False, noise=0.015
    )


def test_paired_gain_does_not_hide_a_lost_case():
    cases = [case("a"), case("b")]
    a = {"wall_ms": 3.0, "cases": [observation("a", 0.0), observation("b", 1e-3)]}
    b = {"wall_ms": 2.0, "cases": [observation("a", 1e-3), observation("b", 0.0)]}
    summary = {"measurement_s": 1.0}
    compare(summary, cases, [(a, b)] * 4, run_options())
    assert summary["delta_solved"] == 0
    assert not summary["passed"]
    assert summary["quality_failures"] == [
        "CASE_REGRESSION a",
        "a: candidate did not reach baseline loss target",
    ]
    assert summary["quality_drift"] == {
        "worse": ["a: median loss"],
        "better": ["b: median loss"],
    }


def test_drift_on_unsolved_cases_does_not_block():
    cases = [case("a")]
    base = {"wall_ms": 2.0, "cases": [observation("a", 1e-3, parameter_error=0.2)]}
    cand = {"wall_ms": 2.0, "cases": [observation("a", 2e-3, parameter_error=0.5, nonfinite=3)]}
    summary = {"measurement_s": 1.0}
    compare(summary, cases, [(base, cand)] * 4, run_options())
    assert summary["quality_failures"] == []
    assert summary["quality_drift"]["worse"] == [
        "a: median loss",
        "a: parameter recovery",
        "a: non-finite evaluation count",
    ]


def test_missing_case_is_rejected():
    a = {"wall_ms": 3.0, "cases": [observation("a", 0.0)]}
    b = {"wall_ms": 2.0, "cases": []}
    with pytest.raises(ValueError, match=r"candidate round 1:.*missing \['a'\]"):
        compare({}, [case("a")], [(a, b)] * 4, run_options())


@pytest.mark.parametrize("aa", [False, True])
@pytest.mark.parametrize("evidence", ["miss", "omitted", "contradictory"])
def test_calibration_distinguishes_target_misses_from_missing_evidence(aa, evidence):
    args = run_options()
    args.aa = aa
    base = {"wall_ms": 3.0, "cases": [observation("a", 0.0)]}
    record = observation("a", 1e-3)
    if evidence == "omitted":
        del record["target_ms"]
    elif evidence == "contradictory":
        record.update(loss=0.0, target_ms=None)
    candidate = {"wall_ms": 2.0, "cases": [record]}
    summary = {"measurement_s": 1.0}
    compare(summary, [case("a")], [(base, candidate)] * 4, args)
    assert summary["passed"] == (aa and evidence == "miss")
    findings = summary["quality_failures"]
    assert ("a: candidate did not reach baseline loss target" in findings) == (evidence == "miss")
    assert any("missing candidate target_ms" in note for note in findings) == (evidence != "miss")
    assert ("total solved cases decreased" in findings) == (evidence != "contradictory")


def test_solved_requires_loss_and_parameter_recovery():
    c = case("a")
    assert solved(c, observation("a", 0.0, status="deadline"))
    assert not solved(c, observation("a", 1.0, status="converged"))
    assert not solved(c, observation("a", 0.0, parameter_error=0.1))
    assert not solved(c, observation("a", None))


def test_paired_confidence_values_use_block_ratios():
    stat = paired_ratio([2.0, 20.0, 200.0, 2000.0], [1.0, 10.0, 100.0, 1000.0])
    assert stat["ratio"] == stat["median"] == stat["lcb95"] == 2.0
    assert paired_ratio([2.0, 3.0, 4.0, 5.0], [2.0] * 4)["lcb95"] < stat["lcb95"]


def test_tier1_retries_only_when_the_timing_interval_reaches_the_floor():
    args = run_options()
    wall = {"lcb95": 0.891, "ucb95": 1.058}
    summary = {"failures": ["timing"], "speed_failures": ["timing"], "metrics": {"wall_ms": wall}}
    assert retry_timing(summary, args)
    wall["ucb95"] = 0.981
    assert not retry_timing(summary, args)
    wall["ucb95"] = 1.058
    summary["failures"].append("CASE_REGRESSION a")
    assert not retry_timing(summary, args)


def test_pull_request_and_integration_push_baseline_sources():
    pr = {"pull_request": {"base": {"sha": "base"}, "head": {"sha": "head"}}}
    assert select("pull_request", pr, "branch", "merge") == ("base", "head")
    assert select("push", {"before": "before"}, "dev-2-0", "head") == ("before", "head")
    assert select("workflow_dispatch", {}, "branch", "head") == ("head", "head")
    assert select(
        "workflow_dispatch", {"inputs": {"comparison_base": "base"}}, "branch", "head"
    ) == ("base", "head")
    assert options({"body": "Gate: speed batch_ms\n"}) == ("speed", "batch_ms", "")


def test_tier3_requires_speed_quality_and_smaller_artifact():
    c = {**case("a"), "batch": True}
    base = dict(
        wall_ms=3.0,
        batch_ms=6.0,
        cases=[
            observation("a", 0.0, rust_ms=3.0),
            observation("batch/a", 0.0),
        ],
    )
    cand = dict(
        wall_ms=2.0,
        batch_ms=4.0,
        cases=[
            observation("a", 0.0, rust_ms=2.0),
            observation("batch/a", 0.0),
        ],
    )
    summary = {
        "measurement_s": 1.0,
        "base_loc": 3188,
        "cand_loc": 3000,
        "base_bytes": 100,
        "cand_bytes": 85,
    }
    options = SimpleNamespace(
        tier="tier3", mode="speed", metric="wall_ms", aa=False, advisory_speed=False, noise=0.015
    )
    compare(summary, [c], [(base, cand)] * 12, options)
    assert summary["passed"]

    # The 3,000-line ceiling was removed after v0.2.0 (DECISIONS_0_2_0.md §14).
    summary.update(cand_loc=3500, failures=[])
    compare(summary, [c], [(base, cand)] * 12, options)
    assert summary["passed"], summary["failures"]

    # The wheel-size rule was removed too (§14): a larger wheel passes.
    summary.update(cand_bytes=150, failures=[])
    compare(summary, [c], [(base, cand)] * 12, options)
    assert summary["passed"], summary["failures"]


def tier3_timing(scale):
    """Twelve paired blocks whose candidate takes `scale` times the baseline's time."""
    c = {**case("a"), "batch": True}

    def block(f):
        cases = [observation("a", 0.0, rust_ms=3.0 * f), observation("batch/a", 0.0)]
        return dict(wall_ms=3.0 * f, batch_ms=6.0 * f, cases=cases)

    summary = {"measurement_s": 1.0, "base_loc": 3188, "cand_loc": 3000}
    summary.update(base_bytes=100, cand_bytes=85)
    options = SimpleNamespace(
        tier="tier3", mode="speed", metric="wall_ms", aa=False, advisory_speed=False, noise=0.0
    )
    pairs = [(block(1.0), block(scale * (1 + (-1) ** r * 1e-4))) for r in range(12)]
    compare(summary, [c], pairs, options)
    return summary


def test_tier3_passes_a_release_no_slower_than_the_baseline():
    # 0.5% faster: below the former median > 1.01 rule, which §13 replaced
    summary = tier3_timing(1 / 1.005)
    assert summary["passed"], summary["failures"]
    assert summary["metrics"]["wall_ms"]["median"] < 1.01


def test_tier3_rejects_a_slower_release():
    summary = tier3_timing(1.005)
    assert not summary["passed"]
    assert any("wall_ms: Tier 3 requires LCB >= 1.00" in f for f in summary["failures"])


def test_identical_runtime_establishes_timing_equivalence_without_hiding_quality():
    c = case("a")
    a = {"wall_ms": 1.0, "cases": [observation("a", 0.0)]}
    b = {"wall_ms": 1.1, "cases": [observation("a", 0.0)]}
    summary = {"measurement_s": 1.0, "runtime_sha256": ["same", "same"]}
    compare(summary, [c], [(a, b)] * 4, run_options())
    assert summary["passed"] and summary["identical_runtime"]
    assert summary["speed_failures"]
    b["cases"] = [observation("a", 0.1)]
    compare(summary, [c], [(a, b)] * 4, run_options())
    assert not summary["passed"]
    assert "CASE_REGRESSION a" in summary["failures"]


def tier2_options(mode="feature"):
    return SimpleNamespace(
        tier="tier2", mode=mode, metric="wall_ms", aa=False, advisory_speed=False, noise=0.021
    )


def test_tier2_batch_floor_is_wider_than_the_other_metrics():
    c = {**case("a"), "batch": True}

    def blocks(batch_ms):
        return dict(
            wall_ms=3.0,
            batch_ms=batch_ms,
            cases=[observation("a", 0.0, rust_ms=3.0), observation("batch/a", 0.0)],
        )

    summary = {"measurement_s": 1.0}
    # Operator ruling: 0.95 accepts a 5% increase (0.9524) at the boundary; 5.3% (0.9497) fails.
    compare(summary, [c], [(blocks(6.0), blocks(6.3))] * 8, tier2_options())
    assert summary["batch_floor"] == 0.95
    assert summary["passed"], summary["failures"]

    summary.update(failures=[])
    compare(summary, [c], [(blocks(6.0), blocks(6.318))] * 8, tier2_options())
    assert not summary["passed"]
    assert any("batch_ms lower bound" in note and "0.9500" in note for note in summary["failures"])


def test_tier2_retry_uses_the_batch_floor():
    args = tier2_options()
    summary = {
        "failures": ["batch"],
        "speed_failures": ["batch"],
        "metrics": {
            "wall_ms": {"lcb95": 1.0, "ucb95": 1.0},
            "batch_ms": {"lcb95": 0.94, "ucb95": 0.99},
        },
    }
    assert retry_timing(summary, args)
    summary["metrics"]["batch_ms"]["lcb95"] = 0.89
    assert not retry_timing(summary, args)


def test_aa_gate_applies_the_real_floors_but_plain_aa_is_diagnostic():
    c = {**case("a"), "batch": True}

    def blocks(batch_ms):
        return dict(
            wall_ms=3.0,
            batch_ms=batch_ms,
            cases=[observation("a", 0.0, rust_ms=3.0), observation("batch/a", 0.0)],
        )

    args = tier2_options()
    args.aa, args.aa_gate = True, False
    summary = {"measurement_s": 1.0, "runtime_sha256": ["same", "same"]}
    compare(summary, [c], [(blocks(6.0), blocks(6.318))] * 8, args)
    assert summary["speed_failures"] == []
    assert summary["passed"]  # diagnostic A/A does not apply the floors

    args.aa_gate = True
    summary = {"measurement_s": 1.0, "runtime_sha256": ["same", "same"]}
    compare(summary, [c], [(blocks(6.0), blocks(6.318))] * 8, args)
    assert not summary["passed"]
    assert retry_timing(summary, args)

    args.aa_gate = False
    assert not retry_timing(summary, args)


def test_forced_retry_is_calibration_only():
    args = tier2_options()
    args.aa = args.aa_gate = args.force_retry = True
    assert retry_timing({"failures": [], "speed_failures": []}, args)
    args.aa_gate = False
    assert not retry_timing({"failures": [], "speed_failures": []}, args)


def test_policy_file_holds_the_recorded_thresholds():
    # Moving the thresholds into policy.toml (#129) changed no value.
    from bench.tiers.policy import POLICY

    assert POLICY["rounds"] == {"tier1": 4, "tier2": 8, "tier3": 12}
    assert POLICY["noise"] == {"tier1": 0.015, "tier2": 0.021, "tier3": 0.0}
    assert POLICY["fit_repeats"] == {"tier1": 2, "tier2": 1, "tier3": 1}
    assert POLICY["batch_repeats"] == {"tier1": 1, "tier2": 5, "tier3": 1}
    assert POLICY["speed"] == {
        "confidence": 0.95,
        "min_median": 1.01,
        "min_lcb": 1.0,
        "tier2_batch_floor": 0.95,
    }
    assert POLICY["release"] == {"min_lcb": 1.0}
    assert POLICY["drift"] == {
        "relative": 0.001,
        "loss": 1e-14,
        "deadline_loss": 1e-14,
        "parameter_error": 1e-7,
        "nonfinite_evaluations": 0,
    }
    assert POLICY["quality"] == {"rank_error_slack": 1e-8}


def test_compile_time_is_reported_but_never_gated():
    cases = [case("a")]
    base = {"wall_ms": 2.0, "cases": [observation("a", 0.0, compile_ms=0.1)]}
    slower = [
        {"wall_ms": 2.0, "cases": [observation("a", 0.0, compile_ms=c)]}
        for c in (0.3, 0.31, 0.29, 0.3)
    ]
    summary = {"measurement_s": 1.0}
    compare(summary, cases, [(base, s) for s in slower], run_options())
    assert summary["compile_ms"]["median"] < 0.5
    assert "compile_ms" not in summary["metrics"]
    assert summary["passed"], summary["failures"]
