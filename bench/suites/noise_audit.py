"""Matched synthetic curves for measuring sensitivity to observation noise."""

import math
from itertools import product

import numpy as np

from .. import config
from ..models import SymbolicModel
from ..problem import Problem
from ._det import loss, solve
from .synthetic import recovery_margin

# Parameter sets that give the same curve (bench/scoring.py, docs/benchmarks.md).
SYMMETRY = {"biexponential": "exp_mixture", "multi": "interaction", "periodic": "phase"}


def polish(problem, theta, steps=1000):
    """The least-squares optimum nearest ``theta``: Levenberg-Marquardt with normal equations
    summed by ``math.fsum``, so the result is the same on every platform to the last digits
    the gate pins. Noise moves the optimum away from the generator, and that optimum, not the
    generator, is what a solver can be asked to reach. Returns (theta, loss, converged):
    converged when the gradient vanishes relative to the Jacobian and residual sizes."""
    theta = np.asarray(theta, float).copy()
    best, damping = loss(problem, theta), 1e-3
    for _ in range(steps):
        resid = (problem.model.predict(theta) - problem.y).tolist()
        cols = problem.model.jacobian(theta).T.tolist()
        gram = [[math.fsum(a * b for a, b in zip(u, v, strict=True)) for v in cols] for u in cols]
        grad = [math.fsum(a * r for a, r in zip(u, resid, strict=True)) for u in cols]
        while damping < 1e12:
            lhs = [[g + (damping * g if i == j else 0.0) for j, g in enumerate(row)]
                   for i, row in enumerate(gram)]  # fmt: skip
            step = solve(lhs, [-g for g in grad])
            trial = theta + np.array(step) if step is not None else theta
            value = loss(problem, trial) if step is not None else math.inf
            if value <= best:
                damping = max(damping / 10, 1e-15)
                break
            damping *= 10
        else:
            break  # no descent left at any damping
        moved = max(abs(d) / max(abs(t), 1e-12) for d, t in zip(step, trial, strict=True))
        theta, best = trial, value
        if moved < 1e-15:
            break
    jac = problem.model.jacobian(theta)
    resid = problem.model.predict(theta) - problem.y
    size = np.linalg.norm(jac) * np.linalg.norm(resid)
    with np.errstate(all="ignore"):
        grad = np.abs(jac.T @ resid).max()
    converged = bool(np.isfinite(theta).all() and np.isfinite(size) and grad <= 1e-8 * size)
    return theta, best, converged


EQUATIONS = {
    "linear": ("a*x + b*x**2 + c", ("x",), ("a", "b", "c")),
    "exp": ("a*exp(-b*x) + c", ("x",), ("a", "b", "c")),
    "gaussian": ("a*exp(-b*(x-c)**2) + d", ("x",), ("a", "b", "c", "d")),
    "rational": ("a/(1+b*x) + c", ("x",), ("a", "b", "c")),
    "damped": ("a*exp(-b*x)*sin(c*x) + d", ("x",), ("a", "b", "c", "d")),
    "sigmoid": ("a/(1+exp(-b*(x-c))) + d", ("x",), ("a", "b", "c", "d")),
    "power": ("a*x**b + c", ("x",), ("a", "b", "c")),
    "multi": ("a*x + b*y + c*tanh(k*z)", ("x", "y", "z"), ("a", "b", "c", "k")),
    "logarithmic": ("a*log(1+b*x) + c", ("x",), ("a", "b", "c")),
    "lorentzian": ("a/(1+b*(x-c)**2) + d", ("x",), ("a", "b", "c", "d")),
    # Amplitudes before rates, the layout the exchangeable-terms symmetry expects.
    "biexponential": ("a*exp(-b*x) + c*exp(-d*x)", ("x",), ("a", "c", "b", "d")),
    "periodic": ("a*sin(b*x+c) + d", ("x",), ("a", "b", "c", "d")),
}


def _perturbation(rng, clean, noise):
    """A single draw shared across relative scales."""
    n = clean.size
    rms = np.sqrt(np.mean(clean**2))
    if noise == "none":
        return np.zeros_like(clean)
    if noise == "gaussian":
        return rms * rng.standard_normal(n)
    if noise == "cauchy":
        return rms * rng.standard_cauchy(n)
    if noise == "uniform":
        return rms * rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    if noise == "laplace":
        return rms * rng.laplace(scale=1 / np.sqrt(2), size=n)
    if noise == "multiplicative":
        return clean * rng.standard_normal(n)
    raise ValueError(f"unknown noise type {noise!r}")


def build(spec, rng: np.random.Generator) -> list[Problem]:
    if not spec.scales or any(not np.isfinite(s) or s <= 0 for s in spec.scales):
        raise ValueError("noise scales must be positive and finite")
    if not spec.sizes or min(spec.sizes) < 2:
        raise ValueError("sizes must be at least 2")
    if not spec.noise_types or not spec.families:
        raise ValueError("noise types and families must be nonempty")
    out = []
    for family, size, curve in product(spec.families, spec.sizes, range(spec.n_curves)):
        if family not in EQUATIONS:
            raise ValueError(f"unknown noise-audit family {family!r}")
        expr, variables, params = EQUATIONS[family]
        x = (
            rng.uniform(-1, 1, (size, len(variables)))
            if len(variables) > 1
            else np.linspace(0.05, 2.0, size)
        )
        truth = rng.uniform(0.3, 1.7, len(params))
        if family == "periodic":
            truth[1] *= 8  # cover several cycles
        start = truth * rng.uniform(0.87, 1.13, len(params))
        model = SymbolicModel(family, expr, list(params), list(variables), x)
        clean = model.predict(truth)
        streams = dict(
            zip(config.NOISE_AUDIT_TYPES, rng.spawn(len(config.NOISE_AUDIT_TYPES)), strict=True)
        )
        for noise in spec.noise_types:
            if noise not in streams:
                raise ValueError(f"unknown noise type {noise!r}")
            delta = _perturbation(streams[noise], clean, noise)
            for scale in [0] if noise == "none" else spec.scales:
                label = str(scale) if scale else "none"
                name = f"{family}/{noise}/{label}/n{size}/{curve}"
                pb = Problem(
                    pid=f"{spec.name}/{name}",
                    dataset=spec.name,
                    model_name=family,
                    curve=name,
                    model=model,
                    y=clean + scale * delta,
                    starts={"near": start},
                    objective="recovery",
                    symmetry=SYMMETRY.get(family, "identity"),
                    param_scale=np.abs(truth),
                    tags={"family": family, "noise": noise, "scale": label,
                          "generator": truth.tolist()},
                )  # fmt: skip
                if noise == "none":
                    pb.generating_params, pb.ref_loss = truth, 0.0
                    pb.source = "Noise-audit generator (noise-free control)"
                else:
                    with np.errstate(all="ignore"):  # rejected damped trials may overflow
                        optimum, value, converged = polish(pb, truth)
                        jac = model.jacobian(optimum)
                    finite = np.isfinite(optimum).all() and np.isfinite(jac).all()
                    margin = (
                        recovery_margin(model, optimum, pb.param_scale, pb.y) if finite else 0.0
                    )
                    pb.tags |= {"converged": converged, "recovery_margin": margin}
                    if converged and margin > 1:
                        pb.generating_params, pb.ref_loss = optimum, value
                        pb.source = (
                            "Least-squares optimum of the noisy sample nearest the generator"
                        )
                    else:  # no stable optimum to recover: judged against the best found
                        pb.objective, pb.symmetry = "competitive", "identity"
                if pb.ref_loss is not None and not np.isfinite(pb.ref_loss):
                    raise RuntimeError(f"non-finite reference for {pb.pid}")
                out.append(pb)
    return out
