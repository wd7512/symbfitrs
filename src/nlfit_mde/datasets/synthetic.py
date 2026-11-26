"""Built-in synthetic MDE fixtures: families x parameter counts, near/far starts.

Inputs live on x in [0, 1]; true parameters are drawn from bounded boxes with
moderate rates / frequencies so fixture generation cannot overflow. Nonlinear
parameters of the mixtures are stratified across their range so terms are distinct
(high-order mixtures are still poorly identifiable, by design). Noise-free, so the
reference minimum is zero.
"""

from __future__ import annotations

import numpy as np

from .. import config
from ..models import make_family
from ..problem import Problem

EXP_A = (0.5, 1.5)
EXP_B = (0.3, 6.0)  # decay rates; stratified on a log grid
SIN_A = (0.5, 1.5)  # magnitude; sign is random
SIN_B = (1.0, 4.0 * np.pi)  # angular frequencies, up to two cycles on [0, 1]
COUPLED = (-1.5, 1.5)


def _stratified(rng, lo, hi, k, log):
    u = (np.arange(k) + rng.uniform(size=k)) / k
    if log:
        return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    return lo + u * (hi - lo)


def _box(family: str, p: int) -> tuple[np.ndarray, np.ndarray]:
    k = p // 2
    if family == "exp_mixture":
        return np.r_[np.full(k, EXP_A[0]), np.full(k, EXP_B[0])], np.r_[
            np.full(k, EXP_A[1]), np.full(k, EXP_B[1])
        ]
    if family == "sin_mixture":
        return np.r_[np.full(k, -SIN_A[1]), np.full(k, SIN_B[0])], np.r_[
            np.full(k, SIN_A[1]), np.full(k, SIN_B[1])
        ]
    return np.full(p, COUPLED[0]), np.full(p, COUPLED[1])


def _true_params(family, p, rng):
    k = p // 2
    if family == "exp_mixture":
        return np.r_[rng.uniform(*EXP_A, size=k), _stratified(rng, *EXP_B, k, log=True)]
    if family == "sin_mixture":
        a = rng.choice([-1.0, 1.0], size=k) * rng.uniform(*SIN_A, size=k)
        return np.r_[a, _stratified(rng, *SIN_B, k, log=False)]
    return rng.uniform(*COUPLED, size=p)


def _starts(theta_true, lo, hi, family, rng, near_scale):
    near = theta_true + near_scale * (hi - lo) * rng.standard_normal(theta_true.size)
    if family == "exp_mixture":  # far: independent draw from the box (log-uniform rates)
        k = theta_true.size // 2
        far = np.r_[
            rng.uniform(lo[:k], hi[:k]), np.exp(rng.uniform(np.log(lo[k:]), np.log(hi[k:])))
        ]
    else:
        far = rng.uniform(lo, hi)
    return {"near": near, "far": far}


def make_problem(
    family: str,
    p: int,
    rng: np.random.Generator,
    dataset: str = "synthetic",
    near_scale: float = config.NEAR_SCALE,
) -> Problem:
    x = np.linspace(0.0, 1.0, max(64, 4 * p))
    lo, hi = _box(family, p)
    model = make_family(family, x, p)
    theta_true = _true_params(family, p, rng)
    y = model.predict(theta_true)  # FP64, noise-free
    if not np.all(np.isfinite(y)):
        raise RuntimeError(f"non-finite fixture for {family} p={p}")
    high_order = family != "coupled_tanh" and p >= config.HIGH_ORDER_MIXTURE_P
    return Problem(
        pid=f"{dataset}/{family}_p{p}",
        dataset=dataset,
        model_name=family,
        curve="0",
        model=model,
        y=y,
        starts=_starts(theta_true, lo, hi, family, rng, near_scale),
        param_scale=np.maximum(np.abs(lo), np.abs(hi)),
        ref_loss=0.0,
        ref_mode="zero",
        tags={"family": family, "regime": "high-order mixture" if high_order else "well-posed"},
        ref_params=theta_true,
    )


def build(spec, rng: np.random.Generator) -> list[Problem]:
    return [
        make_problem(f, p, rng, spec.name, spec.near_scale)
        for f in spec.families
        for p in spec.param_counts
    ]


def make_warmup_fixture() -> Problem:
    """Tiny separate fixture (own RNG) used only to warm up solver code paths."""
    return make_problem("exp_mixture", 4, np.random.default_rng(config.SEED + 1), dataset="warmup")
