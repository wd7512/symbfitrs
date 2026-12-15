"""Float32 deployment rescoring: both losses per candidate, ranked by float32 loss."""

import numpy as np
import pytest

import symbfitrs as sf

X = np.array([0.0, 1.0, 2.0, 3.0])
Y = 1.0 + X
# Candidate 0 reaches y = 1 + x by cancelling 1e8-scale terms differing by 1:
# exact in float64, but a and b cast to the same float32 (spacing 8 at 1e8).
CANCELLING = [100_000_001.0, 100_000_000.0, 1.0]
WELL_CONDITIONED = [1.0, 0.0, 1.001]  # same prediction, slightly off in both precisions
OVERFLOWING = [1e39, 1e39, 1.0]  # finite in float64; inf - inf in float32


def f32_reference(params, x, y, weights=None):
    """Loss of `a - b + c*x` with every step in float32, scored in float64."""
    a, b, c = (np.float32(v) for v in params)
    pred = ((a - b) + c * x.astype(np.float32)).astype(np.float64)
    r = pred - y if weights is None else weights * (pred - y)
    return float(np.mean(r**2))


def test_cancellation_ranking_reverses():
    m = sf.compile("a - b + c*x")
    candidates = [CANCELLING, WELL_CONDITIONED, OVERFLOWING]
    scores = m.rescore(X, Y, candidates)
    assert [s[0] for s in scores] == pytest.approx([0.0, 3.5e-6, 1.0], rel=1e-9)
    # Casting only the final float64 prediction to float32 would miss this: it stays exact.
    cast_only = float(np.mean((m.predict(X, CANCELLING).astype(np.float32) - Y) ** 2))
    assert cast_only == 0.0
    assert scores[0][1] == pytest.approx(1.0)
    assert scores[0][1] == pytest.approx(f32_reference(CANCELLING, X, Y))
    assert scores[1][1] == pytest.approx(f32_reference(WELL_CONDITIONED, X, Y), rel=1e-9)
    # Float64 picks candidate 0; float32 picks candidate 1; overflow is non-finite.
    assert scores[0][0] < scores[1][0] and scores[1][1] < scores[0][1]
    assert not np.isfinite(scores[2][1])
    assert m.best_f32(X, Y, candidates) == 1


def test_well_conditioned_control_matches_float32_reference():
    x = np.linspace(0.0, 2.0, 9)
    y = 1.5 * x**2 + 2.0 * np.exp(-0.7 * x)
    candidates = [[1.5, 2.0, 0.72], [1.4, 2.1, 0.7]]
    m = sf.compile("a*x^2 + b*exp(-c*x)")
    scores = m.rescore(x, y, candidates)
    for params, (_, loss32) in zip(candidates, scores, strict=True):
        a, b, c = (np.float32(v) for v in params)
        xx = x.astype(np.float32)
        pred = (a * xx**2 + b * np.exp(-c * xx)).astype(np.float64)
        assert loss32 == pytest.approx(float(np.mean((pred - y) ** 2)), rel=1e-5)
    # Well conditioned: float32 and float64 agree on the ranking.
    assert (scores[0][0] < scores[1][0]) == (scores[0][1] < scores[1][1])
    assert m.best_f32(x, y, candidates) == 0


def test_weights_apply_to_both_losses():
    m = sf.compile("a - b + c*x")
    w = np.array([1.0, 2.0, 1.0, 0.5])
    scores = m.rescore(X, Y, [CANCELLING, WELL_CONDITIONED], weights=w)
    assert scores[0][1] == pytest.approx(f32_reference(CANCELLING, X, Y, w))
    assert scores[1][1] == pytest.approx(f32_reference(WELL_CONDITIONED, X, Y, w), rel=1e-9)


def test_bad_candidate_length_and_empty_candidates():
    m = sf.compile("a - b + c*x")
    with pytest.raises(ValueError, match="candidate length"):
        m.rescore(X, Y, [[1.0, 2.0]])
    assert m.rescore(X, Y, []) == []
    with pytest.raises(ValueError, match="empty"):
        m.best_f32(X, Y, [])
