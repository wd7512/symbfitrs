"""Measured complex impedance as a real, modulus-weighted least-squares problem."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from io import BytesIO

import numpy as np
import pandas as pd

from ..models import SymbolicModel
from ..problem import Problem
from ._det import loss as _det_loss
from ._det import ols as _det_ols

# Git blob digests of the original bytes, not hashes of rounded arrays.
BLOBS = {
    "Samsung_pointwise.csv": "4f5c8ea1c6e6937576b97bd3c452ac62e4003526",
    "LGM50_pointwise.csv": "f7d32f4225a0b530309bc70454c5f9960f114dd0",
    "rlc_circuit.json": "a342fa1bd78a543cdf0df6c63ac032c2d87040b3",
}


def parse_source(raw, name):
    """Parse verified bytes; reject malformed spectra without silent filtering."""
    try:
        if name.endswith(".json"):
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("class_") != "Impedance":
                raise ValueError("expected measured Impedance export")
            missing = {"f", "z_real", "z_imag"} - data.keys()
            if missing:
                raise ValueError(f"missing JSON fields: {sorted(missing)}")
            f = np.asarray(data["f"], float)
            real = np.asarray(data["z_real"], float)
            imag = np.asarray(data["z_imag"], float)
        else:
            data = pd.read_csv(BytesIO(raw))
            missing = {"f", "ec_re", "ec_im"} - set(data.columns)
            if missing:
                raise ValueError(f"missing CSV columns: {sorted(missing)}")
            f = data["f"].to_numpy(float)
            # Reference EC301 readings only; original units are milliohm.
            real = data["ec_re"].to_numpy(float)
            imag = data["ec_im"].to_numpy(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from exc
    if f.ndim != 1 or real.shape != f.shape or imag.shape != f.shape:
        raise ValueError(f"{name}: frequency and impedance arrays must have identical 1D shapes")
    if len(f) < 32:
        raise ValueError(f"{name}: fewer than 32 frequencies")
    if len(np.unique(f)) != len(f):
        raise ValueError(f"{name}: duplicate frequencies")
    z = real + 1j * imag
    if not name.endswith(".json"):
        z *= 1e-3
    if not np.isfinite(f).all() or not np.isfinite(z).all():
        raise ValueError(f"{name}: nonfinite frequency or impedance")
    if np.any(f <= 0) or np.any(abs(z) <= 0):
        raise ValueError(f"{name}: nonpositive frequency or zero impedance")
    # Preserve the pinned acquisition order; repeated frequencies are rejected.
    return f, z


def read_source(path):
    if path.name not in BLOBS:
        raise ValueError(f"{path}: unknown impedance source")
    if not path.is_file():
        raise FileNotFoundError(f"{path}: missing fixture; see bench/IMPEDANCE.md")
    raw = path.read_bytes()
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != BLOBS[path.name]:
        raise ValueError(f"{path}: source blob mismatch")
    return parse_source(raw, path.name)


def _exp_det(value):
    """exp() correctly rounded via Decimal: bit-identical on every platform.

    Libm/SVML exp differs by 1 ulp between CPU kernels; correctly-rounded
    Decimal exp at 50 digits, converted to float, does not. Gate-digest case
    values (embedded model constants, conditional-start designs) must not
    depend on the runner's libm.
    """
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal(float(value)).exp())


def _ln_det(value):
    """ln() correctly rounded via Decimal (see _exp_det)."""
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal(float(value)).ln())


def _hypot_det(real, imag):
    """sqrt(re^2 + im^2) correctly rounded via Decimal (see _exp_det)."""
    with localcontext() as ctx:
        ctx.prec = 50
        return float((Decimal(float(real)) ** 2 + Decimal(float(imag)) ** 2).sqrt())


def stacked(w, z):
    n = len(w)
    x = np.column_stack([np.tile(w, 2), np.repeat([1.0, 0.0], n), np.repeat([0.0, 1.0], n)])
    y = np.concatenate([z.real, z.imag])
    moduli = np.array([_hypot_det(r, i) for r, i in zip(z.real, z.imag, strict=True)])
    weights = np.tile(1.0 / moduli, 2)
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
            q = f"(x*{_exp_det(logs[j])!r})"
        terms.append(f"a{j}*(u-v*{q})/(1+{q}**2)")
    return SymbolicModel(f"voigt_{k}", " + ".join(terms), names, ["x", "u", "v"], x, linear=linear)


def conditional_start(model, y, weights, nonlinear, exps):
    """Conditional OLS start with an analytic linear design.

    ``exps`` holds exp(relaxation coordinate) per RC term, computed with
    ``_exp_det``; building the design from the formula (rather than finite
    symbolic Jacobian evaluation through libm exp) keeps it bit-identical
    across platforms, as the pinned gate digest requires.
    """
    nlin = model.p - len(nonlinear)
    theta = np.concatenate([np.zeros(nlin), nonlinear])
    xcol, u, v = model.x[:, 0], model.x[:, 1], model.x[:, 2]
    cols = [u, v * xcol]
    for e in exps:
        q = xcol * e
        cols.append((u - v * q) / (1.0 + q * q))
    design = np.column_stack(cols) * weights[:, None]
    theta[:nlin] = _det_ols(design, y * weights)
    return theta


def battery_problems(spec, f, z, sid, rng):
    omega = 2 * np.pi * f
    x, y, weights = stacked(omega / omega.max(), z)
    span = _ln_det(float(omega.max() / omega.min()))
    moduli = np.array([_hypot_det(r, i) for r, i in zip(z.real, z.imag, strict=True)])
    for k in spec.relaxation_counts:
        logs = (np.arange(k) + 0.5) * span / k
        fixed = relaxation_model(x, k, logs)
        optimum = conditional_start(fixed, y, weights, np.empty(0), [_exp_det(v) for v in logs])
        # Neither timed start is the independently computed optimum.
        start = np.zeros(fixed.p)
        start[0] = np.median(z.real)
        far = start + rng.normal(0, 0.1 * float(np.median(moduli)), size=fixed.p)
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
            objective="fixed",
            source="Weighted least squares at fixed relaxation times",
            tags={"relaxations": k, "reference": "weighted_ols"},
        )
        pb.ref_loss = _det_loss(pb, optimum)
        yield pb
        free = relaxation_model(x, k)
        near = conditional_start(free, y, weights, logs, [_exp_det(v) for v in logs])
        far_logs = logs + rng.uniform(-0.5, 0.5, k)
        far = conditional_start(free, y, weights, far_logs, [_exp_det(v) for v in far_logs])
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
            tags={"relaxations": k, "reference": "competitive"},
        )


def circuit_problem(spec, f, z):
    x, y, weights = stacked(2 * np.pi * f, z)
    # Z = (R+jwL)/(1+jwC(R+jwL)); R, L, C are positive (log coordinates).
    d = "(1-x**2*exp(l+c))"
    q = "(x*exp(r+c))"
    expr = f"(u*exp(r)+v*(x*exp(l)*{d}-exp(r)*{q}))/({d}**2+{q}**2)"
    model = SymbolicModel("parallel_rlc", expr, ["r", "l", "c"], ["x", "u", "v"], x, linear=[])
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
