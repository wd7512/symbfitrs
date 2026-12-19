"""A fitting problem: one model, one curve, named starting points, optional reference."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Model
from .reference import Objective, Policy, Target

LOSS_NORMS = ("mean_square", "variance", "sum_of_squares", "mse")


def loss_denominator(y_eff: np.ndarray, norm: str) -> float:
    """Denominator of the loss: loss = sum(r^2) / m / denominator.

    mean_square     mean(y^2)   (benchmark default: normalised MSE)
    variance        var(y)      (NMSE as used by SRBench / SAGE-Fit)
    sum_of_squares  1/m         (loss = plain sum of squares; residual-only problems, MGH)
    mse             1           (plain mean squared error, in the data's units)
    """
    if norm == "mse":
        return 1.0
    if norm == "sum_of_squares":
        return 1.0 / y_eff.size
    if norm == "variance":
        return max(float(np.var(y_eff)), 1e-30)
    return max(float(np.mean(y_eff * y_eff)), 1e-12)


@dataclass
class Problem:
    pid: str
    dataset: str
    model_name: str
    curve: str
    model: Model
    y: np.ndarray
    starts: dict[str, np.ndarray]
    weights: np.ndarray | None = None
    ref_loss: float | None = None  # fixed benchmark value or noise-free diagnostic
    objective: Objective = "competitive"
    source: str = "Experiment minimum across scheduled solvers and starts"
    certified: bool = False
    symmetry: str = "identity"
    param_scale: np.ndarray | None = None
    policy: Policy = field(default_factory=Policy)
    generating_params: np.ndarray | None = None
    fitted_params: np.ndarray | None = None
    loss_norm: str = "mean_square"
    tags: dict = field(default_factory=dict)

    @property
    def p(self) -> int:
        return self.model.p

    @property
    def m(self) -> int:
        return self.model.m

    @property
    def y_eff(self) -> np.ndarray:
        return self.y if self.weights is None else self.weights * self.y

    @property
    def denom(self) -> float:
        return loss_denominator(self.y_eff, self.loss_norm)

    def loss_at(self, theta: np.ndarray) -> float:
        w = 1.0 if self.weights is None else self.weights
        with np.errstate(all="ignore"):
            r = w * (self.model.predict(theta) - self.y)
            return float(np.dot(r, r)) / self.m / self.denom

    def loss_from_sse(self, sse: float) -> float:
        """Loss for an (unweighted or weighted, matching the problem) residual sum of squares."""
        return sse / self.m / self.denom

    def metadata(self) -> dict:
        if self.loss_norm not in LOSS_NORMS:
            raise ValueError(self.loss_norm)
        recovery = self.objective == "recovery"
        if recovery:
            if self.generating_params is None or self.generating_params.shape != (self.p,):
                raise ValueError(f"{self.pid}: missing generating vector")
            scale = np.ones(self.p) if self.param_scale is None else self.param_scale
        else:
            # Raw MSE uses the weighted signal power as its unit. MGH residual-only
            # problems have no signal, and use one unit of published SSE.
            unit = 1.0
            if self.loss_norm in ("mse", "sum_of_squares"):
                unit = float(np.mean(self.y_eff**2)) / self.denom or 1.0
            scale = [unit]
        target = Target(
            objective=self.objective,
            source=self.source,
            certified=self.certified,
            fixed_loss=None if recovery else self.ref_loss,
            truth=self.generating_params if recovery else None,
            symmetry=self.symmetry,
            scale=scale,
            policy=self.policy,
        )
        return {
            "problem": self.pid,
            "dataset": self.dataset,
            "curve": self.curve,
            "model": self.model_name,
            "p": self.p,
            "m": self.m,
            "loss_norm": self.loss_norm,
            "denom": self.denom,
            "weighted": self.weights is not None,
            "target": target.model_dump(mode="json"),
            "tolerances": target.effective(),
            "fitted_reference": self.fitted_params.tolist()
            if self.fitted_params is not None
            else None,
            "identifiability": "assumed modulo symmetry" if recovery else "no recovery claim",
            **{f"tag_{k}": v for k, v in self.tags.items()},
        }
