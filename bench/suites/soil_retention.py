"""Measured water-retention curves from Hohenbrink et al. (2023).

Only RetMeas.csv, not the published fitted curves or parameters. pF is log10
of suction in cm; theta is volumetric water content. This is a weighted
retention-only optimisation experiment (WP4 dewpoint points carry the larger
term weight, as in the paper), not a reproduction of the paper's joint
retention/conductivity fit.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..models import SymbolicModel
from ..problem import Problem

# In both models r and a are conditionally linear, c is the log10 suction scale.
# The log-shape parameter s ensures positive slope; in VG, n=1+exp(s)>1.
# The offset and amplitude are deliberately unconstrained, like Stringer.
EQUATIONS = {
    "van_genuchten": (
        "r + a*(1 + exp(log(10)*(1+exp(s))*(x-c)))**(-exp(s)/(1+exp(s)))",
        0.0,
    ),
    "logistic": ("r + a/(1 + exp(log(10)*exp(s)*(x-c)))", 0.0),
}


def load_curves(path, sha256=None, wp4_weight=10.0):
    if not path.is_file():
        raise FileNotFoundError(f"{path}: download RetMeas.csv from doi:10.5880/fidgeo.2023.012")
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256.lower():
        raise ValueError(f"{path}: SHA-256 mismatch")
    data = pd.read_csv(path, sep=None, engine="python", dtype={"Sample_ID": str})
    required = {"Sample_ID", "MeasType", "pF", "theta"}
    if missing := required - set(data.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    # Do not use AirEntry-derived points. Keep measured evaporation/dewpoint rows.
    data = data.loc[data["MeasType"].isin(["HyProp", "WP4"])].copy()
    for col in ("pF", "theta"):
        if not pd.api.types.is_numeric_dtype(data[col]):
            data[col] = pd.to_numeric(
                data[col].astype("string").str.replace(",", ".", regex=False), errors="raise"
            )
    data = data.dropna(subset=["Sample_ID", "pF", "theta"])
    data = data[np.isfinite(data["pF"]) & np.isfinite(data["theta"])].copy()
    # Term weights: WP4 dewpoint points weigh `wp4_weight`, HyProp points 1.
    # Problem weights multiply residuals, so store the square root.
    data["residual_weight"] = np.sqrt(np.where(data["MeasType"] == "WP4", wp4_weight, 1.0))
    curves = {}
    for sample, rows in data.groupby("Sample_ID", sort=True):
        rows = rows.sort_values("pF", kind="stable")
        x, y = rows["pF"].to_numpy(float), rows["theta"].to_numpy(float)
        w = rows["residual_weight"].to_numpy(float)
        if np.unique(x).size >= 8 and np.ptp(y) > 0:
            curves[str(sample)] = (x, y, w)
    if not curves:
        raise ValueError(f"{path}: no eligible measured curves")
    return curves


def build(spec, rng: np.random.Generator):
    curves = load_curves(spec.path, spec.sha256, spec.wp4_weight)
    ids = sorted(curves)
    if spec.max_samples is not None and len(ids) > spec.max_samples:
        indices = np.sort(rng.choice(len(ids), spec.max_samples, replace=False))
        ids = [ids[i] for i in indices]
    out = []
    for sample in ids:
        x, y, w = curves[sample]
        r = float(np.min(y))
        a = float(np.ptp(y))
        c = float(x[np.argmin(np.abs(y - (r + 0.5 * a)))])
        for name, (expr, s) in EQUATIONS.items():
            model = SymbolicModel(name, expr, ["r", "a", "c", "s"], ["x"], x, linear=["r", "a"])
            near = np.array([r, a, c, s])
            # Deterministic displaced start, same for all solvers.
            far = np.array([r, 0.5 * a, c + 1.0, s - 1.0])
            out.append(
                Problem(
                    pid=f"{spec.name}/{name}/{sample}",
                    dataset=spec.name,
                    model_name=name,
                    curve=sample,
                    model=model,
                    y=y,
                    weights=w,
                    starts={"estimate": near, "displaced": far},
                    objective="competitive",
                    loss_norm=spec.loss_norm,
                    tags={"sample_id": sample},
                )
            )
    return out
