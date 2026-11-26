"""Turn raw per-run histories into checkpoint scores.

Success means ``loss - reference <= target`` where the reference is the known
minimum (0 for noise-free synthetic data, a certified/given value, or the best loss
any solver found when nothing better is known). A loss is credited at checkpoint B
only if it became available at t <= B, so late results (including native-call
overruns) are never credited at earlier checkpoints.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def best_at(t: np.ndarray, loss: np.ndarray, budget_ms: float) -> float:
    mask = t <= budget_ms
    return float(loss[mask].min()) if mask.any() else np.inf


def time_to_target(t: np.ndarray, loss: np.ndarray, threshold: float, cap_ms: float) -> float:
    hit = np.flatnonzero((loss <= threshold) & (t <= cap_ms))
    return float(t[hit[0]]) if hit.size else np.nan


def best_so_far_curve(t: np.ndarray, loss: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    """Best loss available by each grid time (inf before the first evaluation)."""
    if t.size == 0:
        return np.full(grid_ms.size, np.inf)
    running = np.minimum.accumulate(loss)
    idx = np.searchsorted(t, grid_ms, side="right") - 1
    return np.where(idx >= 0, running[np.clip(idx, 0, None)], np.inf)


def ok_col(target: float, budget: float) -> str:
    return f"ok_{target:.0e}_{budget:g}ms"


def fill_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric ``ref`` column: given/zero as recorded, best_found = best loss over all runs."""
    df = df.copy()
    ref = pd.to_numeric(df.ref_loss, errors="coerce")
    best = df.groupby("problem").best_loss.transform("min")
    ref = ref.where(df.ref_mode != "best_found", best)
    df["ref"] = ref.where(df.ref_mode != "none", 0.0).fillna(0.0)
    return df


def score(fits: pd.DataFrame, budgets: list[float], targets: list[float]) -> pd.DataFrame:
    """Add best-at-checkpoint, success flags and time-to-target columns."""
    df = fill_reference(fits)
    cap = max(budgets)
    hist = [
        (np.asarray(t, float), np.asarray(ls, float))
        for t, ls in zip(df.hist_t_ms, df.hist_loss, strict=True)
    ]
    for b in budgets:
        df[f"best_{b:g}ms"] = [best_at(t, ls, b) for t, ls in hist]
        for tg in targets:
            df[ok_col(tg, b)] = (df[f"best_{b:g}ms"] - df.ref) <= tg
    for tg in targets:
        df[f"ttt_{tg:.0e}"] = [
            time_to_target(t, ls, r + tg, cap) for (t, ls), r in zip(hist, df.ref, strict=True)
        ]
    df["had_nonfinite"] = df.n_nonfinite > 0
    df["group"] = df.dataset + "/" + df.model
    return df
