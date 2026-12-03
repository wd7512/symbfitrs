"""Tests for paired evaluation and dual-gate SPRT (bench/sprt.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from bench.sprt import (
    DualGateConfig,
    SpeedConfig,
    combine_dual_gate,
    evaluate_eb_pairs,
    evaluate_paired_frames,
    evaluate_round_pairs,
    evaluate_speed,
    score_quality_pair,
)


def test_evaluate_speed_accepts_clear_speedup_and_rejects_slowdown():
    cfg = SpeedConfig(alpha=0.05, beta=0.05, min_samples=3)
    mu0, mu1 = math.log(1.0), math.log(1.05)

    # 15% speedup across 5 rounds -> accept
    fast = evaluate_speed([math.log(1.15)] * 5, mu0, mu1, cfg)
    assert fast.status == "accept"
    assert fast.lower > mu0

    # 5% slowdown across 5 rounds -> reject
    slow = evaluate_speed([math.log(0.95)] * 5, mu0, mu1, cfg)
    assert slow.status == "reject"
    assert slow.upper < mu1

    # Below min_samples -> never stops early
    too_few = evaluate_speed([math.log(1.50)] * 2, mu0, mu1, cfg)
    assert too_few.status == "continue"


def test_quality_regression_cannot_be_offset_by_wins():
    cfg = DualGateConfig(require_speedup=False)
    result = combine_dual_gate([0] * 26 + [1] * 100 + [-1], [], cfg)
    assert result.decision == "fail"
    assert result.quality.status == "reject"


def test_score_quality_pair_detects_hard_failures_and_regressions():
    q, fail = score_quality_pair(1e-8, float("nan"), label="p1")
    assert q == -1 and fail is not None and "non-finite" in fail

    q, fail = score_quality_pair(1e-8, 1e-8, base_nonfinite=0, cand_nonfinite=2, label="p2")
    assert q == -1 and fail is not None and "non-finite" in fail

    q, fail = score_quality_pair(
        1e-8, 1e-8, base_status="converged", cand_status="error", label="p3"
    )
    assert q == -1 and fail is not None

    # Target reach loss
    q, fail = score_quality_pair(1e-8, 1e-8, base_ok=[True, True], cand_ok=[True, False])
    assert q == -1 and fail is None

    # Target reach win
    q, fail = score_quality_pair(1e-4, 1e-7, base_ok=[False, False], cand_ok=[True, False])
    assert q == 1 and fail is None

    # Parity within tolerance
    q, fail = score_quality_pair(1.0, 1.0 + 1e-10, base_ok=[True], cand_ok=[True])
    assert q == 0 and fail is None


def test_dual_gate_requires_both_quality_and_speed():
    cfg = DualGateConfig(quality_min_samples=10, speed_min_samples=3, target_speedup=1.05)

    # Faster, but quality regresses -> FAIL
    res_bad_q = combine_dual_gate([-1] * 25, [math.log(1.20)] * 5, cfg)
    assert res_bad_q.decision == "fail"
    assert "quality regression" in res_bad_q.reason

    # Quality intact, but slower -> FAIL
    res_slow = combine_dual_gate([0] * 300, [math.log(0.95)] * 5, cfg)
    assert res_slow.decision == "fail"
    assert "speed gate rejected" in res_slow.reason

    # Quality intact AND faster -> PASS
    res_good = combine_dual_gate([0] * 250 + [1] * 20, [math.log(1.15)] * 5, cfg)
    assert res_good.decision == "pass"
    assert res_good.speedup_geo > 1.10


def test_evaluate_paired_frames_blocks_and_scores():
    rows_b, rows_c = [], []
    for i in range(60):
        rows_b.append(
            {
                "problem": f"p{i}",
                "start": "s0",
                "best_loss": 1e-10,
                "elapsed_ms": 2.0,
                "status": "converged",
                "n_nonfinite": 0,
                "ok_5": True,
            }
        )
        rows_c.append(
            {
                "problem": f"p{i}",
                "start": "s0",
                "best_loss": 1e-10,
                "elapsed_ms": 1.4,
                "status": "converged",
                "n_nonfinite": 0,
                "ok_5": True,
            }
        )
    cfg = DualGateConfig(quality_min_samples=20, speed_min_samples=5)
    res = evaluate_paired_frames(pd.DataFrame(rows_b), pd.DataFrame(rows_c), [5.0], cfg=cfg)
    assert res.decision == "pass"
    assert np.isclose(res.speedup_geo, 2.0 / 1.4, rtol=1e-6)


def test_evaluate_round_pairs_discards_cold_round_1():
    def micro(ms, loss=0.0):
        return {
            "suite": "quick-micro",
            "cases": [{"name": "c0", "median_ms": ms, "loss": loss, "status": "Converged"}],
        }

    # Round 0 is cold slowdown; rounds 1..5 are cleanly faster
    pairs = [(micro(1.0), micro(1.5))] + [(micro(1.0), micro(0.8)) for _ in range(5)]
    cfg = DualGateConfig(quality_min_samples=3, speed_min_samples=3)
    res = evaluate_round_pairs(pairs, cfg=cfg, discard_first=True)
    assert res.quality.n == 1
    assert res.speed.n == 5
    assert np.isclose(res.speedup_geo, 1.25, rtol=1e-6)


def test_evaluate_eb_pairs_detects_accuracy_and_speed_changes():
    base = [
        {
            "suite": "synthetic",
            "setting": "exp",
            "n": 6,
            "seed": s,
            "method": "empirical_bayes",
            "func_median": 0.5,
            "time_s": 1.0,
        }
        for s in range(6)
    ]
    cand = [
        {
            "suite": "synthetic",
            "setting": "exp",
            "n": 6,
            "seed": s,
            "method": "empirical_bayes",
            "func_median": 0.45,
            "time_s": 0.8,
        }
        for s in range(6)
    ]
    cfg = DualGateConfig(quality_min_samples=4, speed_min_samples=4)
    res = evaluate_eb_pairs(base, cand, cfg=cfg)
    assert res.wdl == (6, 0, 0)
    assert res.decision == "pass"


def test_eb_rejects_missing_and_duplicate_cases():
    record = {
        "suite": "synthetic",
        "setting": "exp",
        "n": 6,
        "seed": 1,
        "method": "empirical_bayes",
        "func_median": 0.5,
        "time_s": 1.0,
    }
    with pytest.raises(ValueError, match="missing candidate cases"):
        evaluate_eb_pairs([record, {**record, "seed": 2}], [record])
    with pytest.raises(ValueError, match="duplicate case"):
        evaluate_eb_pairs([record, record], [record])


def test_checkpoint_gain_does_not_offset_loss():
    score, _ = score_quality_pair(1, 1, base_ok=[True, False], cand_ok=[False, True])
    assert score == -1


def test_stringer_quality_uses_absolute_heldout_error():
    record = {
        "suite": "stringer",
        "setting": "example",
        "n": 6,
        "seed": 1,
        "method": "empirical_bayes",
        "func_median": 0.5,
        "heldout_mse_median": 1.0,
        "time_s": 1.0,
    }
    result = evaluate_eb_pairs([record], [{**record, "heldout_mse_median": 2.0}])
    assert result.decision == "fail"
    assert result.wdl == (0, 0, 1)


def test_speed_spends_alpha_across_looks():
    samples = [0.01, 0.02, 0.08, 0.04, 0.05]
    fixed = evaluate_speed(samples, 0, 0, SpeedConfig())
    sequential = evaluate_speed(samples, 0, 0, SpeedConfig(max_looks=8))
    assert fixed.status == "accept"
    assert sequential.status == "continue"
    assert sequential.lower < fixed.lower < fixed.upper < sequential.upper


def test_requested_speedup_is_a_minimum():
    cfg = DualGateConfig(target_speedup=1.05, speed_min_samples=3)
    result = combine_dual_gate([0], [math.log(1.03)] * 3, cfg)
    assert result.decision == "fail"


def _package_summary(losses, elapsed_ms=1.0):
    runs = [
        {
            "budgets": [5.0],
            "targets": [1e-6],
            "cases": [
                {
                    "key": "p::s",
                    "status": "converged",
                    "best_loss": loss,
                    "elapsed_ms": elapsed_ms,
                    "n_nonfinite": 0,
                    "ok": [loss <= 1e-6],
                }
            ],
        }
        for loss in losses
    ]
    middle = sorted(losses)[len(losses) // 2]
    return {
        "suite": "quick-package",
        "reps": len(losses),
        "budgets": [5.0],
        "targets": [1e-6],
        "cases": [
            {
                "key": "p::s",
                "status": "converged",
                "best_loss": middle,
                "elapsed_ms": elapsed_ms,
                "n_nonfinite": 0,
                "ok": [sum(loss <= 1e-6 for loss in losses) > len(losses) // 2],
            }
        ],
        "runs": runs,
    }


def test_package_loss_regression_in_any_repetition_fails():
    base = _package_summary([0.0, 0.0, 0.0])
    cand = _package_summary([0.0, 1.0, 0.0])  # the median still looks clean
    res = evaluate_round_pairs(
        [(base, cand)], DualGateConfig(require_speedup=False), discard_first=False
    )
    assert res.decision == "fail"
    assert res.quality.status == "reject"


def test_warmup_discard_drops_timing_but_keeps_quality():
    def micro(loss):
        return {
            "suite": "quick-micro",
            "cases": [{"name": "c0", "median_ms": 1.0, "loss": loss, "status": "Converged"}],
        }

    # The cold round is both slower and a genuine loss regression.
    pairs = [(micro(0.0), micro(1.0))] + [(micro(0.0), micro(0.0)) for _ in range(3)]
    res = evaluate_round_pairs(
        pairs,
        DualGateConfig(require_speedup=False, quality_min_samples=1),
        discard_first=True,
    )
    assert res.quality.status == "reject"
    assert res.speed.n == 3  # only the timing sample is discarded


def test_deadline_loss_tolerance_applies_to_paired_frames():
    def frame(loss):
        return pd.DataFrame(
            [
                {
                    "problem": "p",
                    "start": "s",
                    "best_loss": loss,
                    "elapsed_ms": 25.0,
                    "status": "deadline",
                    "n_nonfinite": 0,
                }
            ]
        )

    cfg = DualGateConfig(require_speedup=False, quality_min_samples=1)
    jitter = evaluate_paired_frames(frame(0.010), frame(0.0102), [25.0], cfg=cfg)
    assert jitter.decision == "pass"

    regression = evaluate_paired_frames(frame(0.010), frame(0.020), [25.0], cfg=cfg)
    assert regression.decision == "fail"
