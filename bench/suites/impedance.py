"""Measured complex impedance as a real, modulus-weighted least-squares problem."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..models import SymbolicModel
from ..problem import Problem

# Git blob digests of the original bytes, not hashes of rounded arrays.
BLOBS = {
    "Samsung_pointwise.csv": "4f5c8ea1c6e6937576b97bd3c452ac62e4003526",
    "LGM50_pointwise.csv": "f7d32f4225a0b530309bc70454c5f9960f114dd0",
    "rlc_circuit.json": "a342fa1bd78a543cdf0df6c63ac032c2d87040b3",
}


def read_source(path):
    raw = path.read_bytes()
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != BLOBS[path.name]:
        raise ValueError(f"{path}: source blob mismatch")
    if path.suffix == ".json":
        data = json.loads(raw)
        if data["class_"] != "Impedance":
            raise ValueError("expected measured Impedance export")
        f = np.asarray(data["f"], float)
        z = np.asarray(data["z_real"], float) + 1j * np.asarray(data["z_imag"], float)
    else:
        data = pd.read_csv(path)
        f = data["f"].to_numpy(float)
        # Reference EC301 instrument only; the same cell measured by the prototype
        # is not another independent experimental sample. Original units: milliohm.
        z = (data["ec_re"].to_numpy(float) + 1j * data["ec_im"].to_numpy(float)) * 1e-3
    if (
        f.ndim != 1
        or z.shape != f.shape
        or len(f) < 32
        or len(np.unique(f)) != len(f)
        or not np.isfinite(f).all()
        or not np.isfinite(z).all()
        or np.any(f <= 0)
        or np.any(abs(z) <= 0)
    ):
        raise ValueError(f"{path}: invalid impedance spectrum")
    return f, z


def stacked(w, z):
    n = len(w)
    x = np.column_stack(
        [np.tile(w, 2), np.repeat([1.0, 0.0], n), np.repeat([0.0, 1.0], n)]
    )
    y = np.concatenate([z.real, z.imag])
    weights = np.tile(1.0 / abs(z), 2)
    return x, y, weights


def relaxation_model(x, k, logs=None):
    """Voigt RC sum plus series R and L; x is omega / max(omega)."""
    linear = ["r0", "ell", *[f"a{j}" for j in range(k)]]
    names = linear.copy()
    terms = ["u*r0", "v*x*ell"]
    for j in range(k):
        if logs is None:
            name = f"t{j}"
            names.append(name)
            q = f"(x*exp({name}))"
        else:
            q = f"(x*{float(np.exp(logs[j]))!r})"
        terms.append(f"a{j}*(u-v*{q})/(1+{q}**2)")
    return SymbolicModel(
        f"voigt_{k}", " + ".join(terms), names, ["x", "u", "v"], x, linear=linear
    )


def conditional_start(model, y, weights, nonlinear):
    nlin = model.p - len(nonlinear)
    theta = np.concatenate([np.zeros(nlin), nonlinear])
    design = model.jacobian(theta)[:, :nlin] * weights[:, None]
    theta[:nlin], *_ = np.linalg.lstsq(design, y * weights, rcond=None)
    return theta


def battery_problems(spec, f, z, sid, rng):
    omega = 2 * np.pi * f
    x, y, weights = stacked(omega / omega.max(), z)
    span = float(np.log(omega.max() / omega.min()))
    for k in spec.relaxation_counts:
        logs = (np.arange(k) + 0.5) * span / k
        fixed = relaxation_model(x, k, logs)
        optimum = conditional_start(fixed, y, weights, np.empty(0))
        # Neither timed start is the independently computed optimum.
        start = np.zeros(fixed.p)
        start[0] = np.median(z.real)
        far = start + rng.normal(0, 0.1 * np.median(abs(z)), size=fixed.p)
        name = f"fixed_rc{k}"
        pb = Problem(
            pid=f"{spec.name}/{name}/{sid}",
            dataset=spec.name,
            model_name=name,
            curve=sid,
            model=fixed,
            y=y,
            weights=weights,
            starts={"estimate": start, "perturbed": far},
            ref_mode="given",
            tags={"relaxations": k, "reference": "weighted_ols"},
        )
        pb.ref_loss = pb.loss_at(optimum)
        yield pb
        free = relaxation_model(x, k)
        near = conditional_start(free, y, weights, logs)
        far = conditional_start(free, y, weights, logs + rng.uniform(-0.5, 0.5, k))
        name = f"free_rc{k}"
        yield Problem(
            pid=f"{spec.name}/{name}/{sid}",
            dataset=spec.name,
            model_name=name,
            curve=sid,
            model=free,
            y=y,
            weights=weights,
            starts={"estimate": near, "perturbed": far},
            ref_mode="best_found",
            tags={"relaxations": k, "reference": "competitive"},
        )


def circuit_problem(spec, f, z):
    x, y, weights = stacked(2 * np.pi * f, z)
    # Z = (R+jwL)/(1+jwC(R+jwL)); R, L, C are positive (log coordinates).
    d = "(1-x**2*exp(l+c))"
    q = "(x*exp(r+c))"
    expr = f"(u*exp(r)+v*(x*exp(l)*{d}-exp(r)*{q}))/({d}**2+{q}**2)"
    model = SymbolicModel(
        "parallel_rlc", expr, ["r", "l", "c"], ["x", "u", "v"], x, linear=[]
    )
    return Problem(
        pid=f"{spec.name}/parallel_rlc/bayreuth",
        dataset=spec.name,
        model_name="parallel_rlc",
        curve="bayreuth",
        model=model,
        y=y,
        weights=weights,
        starts={
            "estimate": np.log([10.0, 0.005, 2.2e-6]),
            "perturbed": np.log([5.0, 0.004, 3.0e-6]),
        },
        ref_mode="best_found",
        tags={"reference": "competitive", "circuit": "C_parallel_RL"},
    )


def build(spec, rng):
    out = []
    for name in BLOBS:
        f, z = read_source(spec.path / name)
        if name.endswith(".json"):
            out.append(circuit_problem(spec, f, z))
        else:
            out.extend(battery_problems(spec, f, z, name.removesuffix("_pointwise.csv"), rng))
    return out
