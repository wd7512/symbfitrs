"""A fitting problem: one model, one curve, named starting points, optional reference."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Model


def normalised_loss(r: np.ndarray, y_eff: np.ndarray) -> float:
    """mean(r^2) / max(mean(y^2), 1e-12), with r and y already weighted."""
    with np.errstate(all="ignore"):
        return float(np.dot(r, r)) / r.size / max(float(np.mean(y_eff * y_eff)), 1e-12)


@dataclass
class Problem:
    pid: str
    dataset: str
    model_name: str
    curve: str
    model: Model
    y: np.ndarray
    starts: dict[str, np.ndarray]
    param_scale: np.ndarray  # typical |theta| per parameter (Adam / L-BFGS scaling)
    weights: np.ndarray | None = None
    ref_loss: float | None = None  # known minimum normalised loss, if any
    ref_mode: str = "none"  # zero | given | best_found | none
    ref_params: np.ndarray | None = None  # parameters known to reach ref_loss
    tags: dict = field(default_factory=dict)

    @property
    def p(self) -> int:
        return self.model.p

    @property
    def m(self) -> int:
        return self.model.m

    def loss_at(self, theta: np.ndarray) -> float:
        w = 1.0 if self.weights is None else self.weights
        return normalised_loss(w * (self.model.predict(theta) - self.y), w * self.y)

    def loss_from_sse(self, sse: float) -> float:
        return sse / self.m / max(float(np.mean(self.y * self.y)), 1e-12)


def default_param_scale(starts: dict[str, np.ndarray], bounds: tuple | None = None) -> np.ndarray:
    if bounds is not None:
        lo, hi = bounds
        return np.maximum(np.abs(lo), np.abs(hi))
    s = np.max(np.abs(np.vstack(list(starts.values()))), axis=0)
    return np.where(s > 0, s, 1.0)
