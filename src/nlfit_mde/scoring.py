"""Turn raw per-run histories into checkpoint scores.

A loss is credited at checkpoint B only if it became available at t <= B, so late
results (including native-call overruns) are never credited at earlier checkpoints.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def best_at(t: np.ndarray, loss: np.ndarray, budget_ms: float) -> float:
    mask = t <= budget_ms
    return float(loss[mask].min()) if mask.any() else np.inf


def time_to_target(t: np.ndarray, loss: np.ndarray, target: float, cap_ms: float) -> float:
    hit = np.flatnonzero((loss <= target) & (t <= cap_ms))
    return float(t[hit[0]]) if hit.size else np.nan


def best_so_far_curve(t: np.ndarray, loss: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    """Best loss available by each grid time (inf before the first evaluation)."""
    if t.size == 0:
        return np.full(grid_ms.size, np.inf)
    running = np.minimum.accumulate(loss)
    idx = np.searchsorted(t, grid_ms, side="right") - 1
    out = np.where(idx >= 0, running[np.clip(idx, 0, None)], np.inf)
    return out


def ok_col(target: float, budget: float) -> str:
    return f"ok_{target:.0e}_{budget:g}ms"


def score(fits: pd.DataFrame) -> pd.DataFrame:
    """Add best-at-checkpoint, success flags and time-to-target columns."""
    df = fits.copy()
    cap = max(config.BUDGETS_MS)
    hist = [
        (np.asarray(t, float), np.asarray(ls, float))
        for t, ls in zip(df.hist_t_ms, df.hist_loss, strict=True)
    ]
    for b in config.BUDGETS_MS:
        df[f"best_{b}ms"] = [best_at(t, ls, b) for t, ls in hist]
        for tg in config.TARGETS:
            df[ok_col(tg, b)] = df[f"best_{b}ms"] <= tg
    for tg in config.TARGETS:
        df[f"ttt_{tg:.0e}"] = [time_to_target(t, ls, tg, cap) for t, ls in hist]
    df["had_nonfinite"] = df.n_nonfinite > 0
    df["regime"] = np.where(df.high_order_mixture, "high-order mixture", "well-posed")
    return df
