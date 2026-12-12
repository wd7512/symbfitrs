"""Measured spectral peak decomposition with competing peak counts.

Adapted from Shinotsuka et al. (2020), equations 1–4. This benchmark
uses an affine background, not the paper's integral Shirley background.
Unconstrained Gaussian/Lorentzian coefficients allow exact variable projection;
signed components are not a physically constrained chemical-state analysis.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..models import SymbolicModel
from ..problem import Problem


def equation(k, family):
    """Return symbolic expression, ordered parameters and linear subset."""
    if k < 1 or family not in {"gaussian", "lorentzian", "pseudo_voigt"}:
        raise ValueError("invalid peak model")
    names = ["b", "slope"]
    linear = list(names)
    terms = ["b", "slope*x"]
    for j in range(k):
        c, w = f"c{j}", f"w{j}"
        z = f"((x-{c})/exp({w}))"
        if family in {"gaussian", "pseudo_voigt"}:
            a = f"g{j}"
            names.append(a)
            linear.append(a)
            terms.append(f"{a}*exp(-log(2)*{z}**2)")
        if family in {"lorentzian", "pseudo_voigt"}:
            a = f"l{j}"
            names.append(a)
            linear.append(a)
            terms.append(f"{a}/(1+{z}**2)")
        names.extend([c, w])
    return " + ".join(terms), names, linear


def load_curves(path):
    """Read explicitly attributed, checksum-pinned prepared measurement CSVs."""
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != 1 or not manifest.get("source_doi"):
        raise ValueError("invalid XPS manifest")
    if manifest.get("license") not in {"CC-BY-4.0", "CC0-1.0"}:
        raise ValueError("XPS source licence must be verified")
    curves = {}
    for entry in manifest["spectra"]:
        name = entry["id"]
        if name in curves or not entry.get("source_member"):
            raise ValueError("duplicate spectrum ID or missing source provenance")
        csv = (path.parent / entry["file"]).resolve()
        if not csv.is_relative_to(path.parent.resolve()):
            raise ValueError("spectrum path escapes manifest directory")
        if hashlib.sha256(csv.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name}: checksum mismatch")
        data = pd.read_csv(csv)
        x = data["energy_ev"].to_numpy(float)
        y = data["intensity"].to_numpy(float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        if np.unique(x).size < 64 or np.ptp(y) <= 0:
            raise ValueError(f"{name}: insufficient measured spectral points")
        order = np.argsort(x, kind="stable")
        curves[name] = (x[order], y[order])
    if not curves:
        raise ValueError("no eligible measured spectra")
    return curves


def initial_params(names, x, y, k):
    # Estimate the affine background from endpoints; use observed peaks and
    # fill missing centres deterministically on a grid.
    b = float((y[0] + y[-1]) / 2)
    slope = float((y[-1] - y[0]) / (x[-1] - x[0]))
    detrended = y - (b + slope * x)
    peaks, _ = find_peaks(detrended)
    peaks = sorted(peaks, key=lambda i: (-detrended[i], i))[:k]
    centres = [float(x[i]) for i in peaks]
    grid = np.linspace(-0.85, 0.85, max(2 * k, 3))
    while len(centres) < k:
        c = max(grid, key=lambda v: min((abs(v - u) for u in centres), default=2.0))
        centres.append(float(c))
    centres.sort()
    values = {"b": b, "slope": slope}
    for j, c in enumerate(centres):
        height = max(float(detrended[np.argmin(abs(x - c))]), float(np.ptp(y)) / (4 * k))
        values.update({
            f"c{j}": c,
            f"w{j}": float(np.log(0.5 / k)),
            f"g{j}": height / (2 if f"l{j}" in names else 1),
            f"l{j}": height / (2 if f"g{j}" in names else 1),
        })
    return np.array([values[n] for n in names])


def build(spec, rng: np.random.Generator):
    curves = load_curves(spec.path)
    ids = sorted(curves)
    if len(ids) > spec.max_spectra:
        indices = np.sort(rng.choice(len(ids), spec.max_spectra, replace=False))
        ids = [ids[i] for i in indices]
    out = []
    for sid in ids:
        energy, y = curves[sid]
        # Fixed affine transformation of energy only; preserve raw intensities.
        x = 2 * (energy - energy.min()) / np.ptp(energy) - 1
        for k in spec.peak_counts:
            for family in ("gaussian", "lorentzian", "pseudo_voigt"):
                expr, names, linear = equation(k, family)
                if len(names) >= np.unique(x).size:
                    continue
                name = f"{family}_{k}"
                model = SymbolicModel(name, expr, names, ["x"], x, linear=linear)
                near = initial_params(names, x, y, k)
                far = near.copy()
                for i, param in enumerate(names):
                    if param.startswith("c"):
                        far[i] += rng.uniform(-0.2, 0.2)
                    elif param.startswith("w"):
                        far[i] += rng.uniform(-0.5, 0.5)
                out.append(
                    Problem(
                        pid=f"{spec.name}/{name}/{sid}",
                        dataset=spec.name,
                        model_name=name,
                        curve=sid,
                        model=model,
                        y=y,
                        starts={"estimate": near, "perturbed": far},
                        ref_mode="best_found",
                        loss_norm=spec.loss_norm,
                        tags={"spectrum": sid, "peaks": k, "family": family},
                    )
                )
    return out
