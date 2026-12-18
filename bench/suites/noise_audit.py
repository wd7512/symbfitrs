"""Noise-robustness audit: the gate's equation families x noise types x relative scales.

The gate's synthetic panel is noise-free (target loss 1e-16). This suite keeps its eight
equation families and crosses them with explicit noise bins. Noise scale is relative to the
clean signal RMS: ``y = f(x; theta_true) + scale * rms(f) * eps``, where ``eps`` is standard
normal (Gaussian) or standard Cauchy (Cauchy scale ``gamma = scale * rms(f)``). The
``none`` baseline is emitted once per family (scale is not applicable).

Reference semantics follow the #235/#236 taxonomy: ``ref_mode="given"`` with
``ref_loss = loss_at(theta_true)`` on the noisy observations and ``ref_params=theta_true``,
so reports show both loss-to-reference and parameter recovery (LRE) of the generator.
"""

from __future__ import annotations

import numpy as np

from .. import config
from ..models import SymbolicModel
from ..problem import Problem

# Mirror of the gate's _synthetic / _multivariate equations (bench/gate/workload.py), in
# SymPy grammar. ``to_expr`` exports them in the fitter's grammar via ``symbolic_form``.
EQUATIONS = {
    "linear": ("a*x + b*x**2 + c", ("x",), ("a", "b", "c")),
    "exp": ("a*exp(-b*x) + c", ("x",), ("a", "b", "c")),
    "gaussian": ("a*exp(-b*(x-c)**2) + d", ("x",), ("a", "b", "c", "d")),
    "rational": ("a/(1+b*x) + c", ("x",), ("a", "b", "c")),
    "damped": ("a*exp(-b*x)*sin(c*x) + d", ("x",), ("a", "b", "c", "d")),
    "sigmoid": ("a/(1+exp(-b*(x-c))) + d", ("x",), ("a", "b", "c", "d")),
    "power": ("a*x**b + c", ("x",), ("a", "b", "c")),
    "multi": ("a*x + b*y + c*tanh(k*z)", ("x", "y", "z"), ("a", "b", "c", "k")),
}


def _noise(rng, clean: np.ndarray, noise: str, scale_rel: float) -> np.ndarray:
    if noise == "none":
        return clean.copy()
    if noise not in config.NOISE_AUDIT_TYPES:
        raise ValueError(f"unknown noise type {noise!r}; choose from {config.NOISE_AUDIT_TYPES}")
    rms = float(np.sqrt(np.mean(clean * clean)))
    if not np.isfinite(rms) or rms <= 0:
        raise RuntimeError(f"signal RMS is {rms!r}; cannot scale noise")
    if noise == "gaussian":
        eps = rng.standard_normal(clean.size)
    else:
        eps = rng.standard_cauchy(clean.size)
    return clean + scale_rel * rms * eps


def make_problem(
    family: str,
    noise: str,
    scale_rel: float,
    size: int,
    rng: np.random.Generator,
    dataset: str = "noise_audit",
    curve: int | None = None,
) -> Problem:
    if family not in EQUATIONS:
        raise ValueError(f"unknown noise-audit family {family!r}; choose from {tuple(EQUATIONS)}")
    if noise != "none" and scale_rel <= 0:
        raise ValueError(f"noise scale must be positive, got {scale_rel!r}")
    expr, variables, params = EQUATIONS[family]
    n = len(params)
    if family == "multi":
        x = rng.uniform(-1.0, 1.0, (size, len(variables)))
    else:
        x = np.linspace(0.05, 2.0, size)
    truth = rng.uniform(0.3, 1.7, 4)[:n]
    start = truth * rng.uniform(0.87, 1.13, n)
    model = SymbolicModel(family, expr, list(params), list(variables), x)
    clean = model.predict(truth)
    if not np.all(np.isfinite(clean)):
        raise RuntimeError(f"non-finite clean fixture for {family} size={size}")
    y = _noise(rng, clean, noise, scale_rel)
    if not np.all(np.isfinite(y)):
        raise RuntimeError(f"non-finite fixture for {family} {noise} scale={scale_rel} size={size}")
    scale_label = "none" if noise == "none" else f"{scale_rel:g}"
    name = f"{family}_{noise}_{scale_label}_n{size}"
    if curve is not None:
        name = f"{name}/{curve}"
    pb = Problem(
        pid=f"{dataset}/{name}",
        dataset=dataset,
        model_name=family,
        curve=name,
        model=model,
        y=y,
        starts={"near": start},
        ref_mode="given",
        ref_params=truth,
        tags={"family": family, "noise": noise, "scale": scale_label},
    )
    pb.ref_loss = pb.loss_at(truth)
    if not np.isfinite(pb.ref_loss):
        raise RuntimeError(f"non-finite reference loss for {pb.pid}")
    return pb


def build(spec, rng: np.random.Generator) -> list[Problem]:
    if any(scale <= 0 for scale in spec.scales):
        raise ValueError("noise scales must be positive")
    if any(size < 2 for size in spec.sizes):
        raise ValueError("sizes must be at least 2")
    out = []
    for family in spec.families:
        for noise in spec.noise_types:
            scales = (0.0,) if noise == "none" else spec.scales
            for scale_rel in scales:
                for size in spec.sizes:
                    for c in range(spec.n_curves):
                        curve = None if spec.n_curves == 1 else c
                        out.append(
                            make_problem(family, noise, scale_rel, size, rng, spec.name, curve)
                        )
    return out
