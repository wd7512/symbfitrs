"""Deterministic problem fixtures: 3 families x 4 parameter counts, 2 starts each.

Inputs live on x in [0, 1]; true parameters are drawn from bounded boxes with
moderate rates / frequencies so fixture generation cannot overflow. Nonlinear
parameters of the mixtures are stratified across their range so terms are distinct
(high-order mixtures are still poorly identifiable, by design).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .models import FAMILY_CLASSES, Model

# Sampling boxes per family: (linear lo, linear hi), (nonlinear lo, nonlinear hi)
EXP_A = (0.5, 1.5)
EXP_B = (0.3, 6.0)  # decay rates; stratified on a log grid
SIN_A = (0.5, 1.5)  # magnitude; sign is random
SIN_B = (1.0, 4.0 * np.pi)  # angular frequencies, up to two cycles on [0, 1]
COUPLED = (-1.5, 1.5)


@dataclass
class Problem:
    pid: str
    family: str
    p: int
    model: Model
    y: np.ndarray
    theta_true: np.ndarray
    starts: dict[str, np.ndarray]

    @property
    def high_order_mixture(self) -> bool:
        return self.family != "coupled_tanh" and self.p >= config.HIGH_ORDER_MIXTURE_P


def _stratified(rng: np.random.Generator, lo: float, hi: float, k: int, log: bool) -> np.ndarray:
    u = (np.arange(k) + rng.uniform(size=k)) / k
    if log:
        return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    return lo + u * (hi - lo)


def _box(family: str, p: int) -> tuple[np.ndarray, np.ndarray]:
    k = p // 2
    if family == "exp_mixture":
        lo = np.r_[np.full(k, EXP_A[0]), np.full(k, EXP_B[0])]
        hi = np.r_[np.full(k, EXP_A[1]), np.full(k, EXP_B[1])]
    elif family == "sin_mixture":
        lo = np.r_[np.full(k, -SIN_A[1]), np.full(k, SIN_B[0])]
        hi = np.r_[np.full(k, SIN_A[1]), np.full(k, SIN_B[1])]
    else:
        lo, hi = np.full(p, COUPLED[0]), np.full(p, COUPLED[1])
    return lo, hi


def _true_params(family: str, p: int, rng: np.random.Generator) -> np.ndarray:
    k = p // 2
    if family == "exp_mixture":
        return np.r_[rng.uniform(*EXP_A, size=k), _stratified(rng, *EXP_B, k, log=True)]
    if family == "sin_mixture":
        a = rng.choice([-1.0, 1.0], size=k) * rng.uniform(*SIN_A, size=k)
        return np.r_[a, _stratified(rng, *SIN_B, k, log=False)]
    return rng.uniform(*COUPLED, size=p)


def _starts(theta_true, lo, hi, family, rng) -> dict[str, np.ndarray]:
    near = theta_true + config.NEAR_SCALE * (hi - lo) * rng.standard_normal(theta_true.size)
    if family == "exp_mixture":  # far: independent draw from the box (log-uniform rates)
        k = theta_true.size // 2
        far = np.r_[
            rng.uniform(lo[:k], hi[:k]),
            np.exp(rng.uniform(np.log(lo[k:]), np.log(hi[k:]))),
        ]
    else:
        far = rng.uniform(lo, hi)
    return {"near": near, "far": far}


def make_problem(family: str, p: int, rng: np.random.Generator) -> Problem:
    m = max(64, 4 * p)
    x = np.linspace(0.0, 1.0, m)
    lo, hi = _box(family, p)
    model = FAMILY_CLASSES[family](family=family, p=p, x=x, lower=lo, upper=hi)
    theta_true = _true_params(family, p, rng)
    y = model.predict(theta_true)  # FP64, noise-free: reference minimum is zero
    if not np.all(np.isfinite(y)):
        raise RuntimeError(f"non-finite fixture for {family} p={p}")
    starts = _starts(theta_true, lo, hi, family, rng)
    return Problem(f"{family}_p{p}", family, p, model, y, theta_true, starts)


def make_benchmark(rng: np.random.Generator) -> list[Problem]:
    return [make_problem(f, p, rng) for f in config.FAMILIES for p in config.PARAM_COUNTS]


def make_warmup_fixture() -> Problem:
    """Tiny separate fixture (own RNG) used only to warm up solver code paths."""
    return make_problem("exp_mixture", 4, np.random.default_rng(config.SEED + 1))
