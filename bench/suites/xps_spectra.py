"""Measured spectral peak decomposition with competing peak counts.

Adapted from Shinotsuka et al. (2020), equations 1-4: Gaussian, Lorentzian
and (sum-type) pseudo-Voigt peaks ``h * (r*L + (1-r)*G)`` sharing centre and
HWHM per peak. This benchmark uses an affine background, not the paper's
integral Shirley background, and leaves the mixing ratio ``r`` unbounded
(the paper bounds it in [0, 1] through its prior), so fits are numerical
benchmarks, not physically constrained chemical-state analyses.

Duplicate energies are averaged (not double-weighted). A spectrum is
eligible with at least 64 distinct energies and non-constant intensity;
ineligible spectra are skipped individually.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from ..models import SymbolicModel
from ..problem import Problem

MIN_POINTS = 64
DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def equation(k, family):
    """Return symbolic expression, ordered parameters and linear subset.

    ``exp(w)`` is the half width at half maximum: Gaussian and Lorentzian
    terms both equal 1/2 of their height at ``x = c +/- exp(w)``.
    """
    if k < 1 or family not in {"gaussian", "lorentzian", "pseudo_voigt"}:
        raise ValueError(f"invalid peak model: k={k!r} family={family!r}")
    names = ["b", "slope"]
    linear = list(names)
    terms = ["b", "slope*x"]
    for j in range(k):
        h, c, w = f"h{j}", f"c{j}", f"w{j}"
        z = f"((x-{c})/exp({w}))"
        gauss = f"exp(-log(2)*{z}**2)"
        lorentz = f"1/(1+{z}**2)"
        if family == "gaussian":
            terms.append(f"{h}*{gauss}")
            names.extend([h, c, w])
        elif family == "lorentzian":
            terms.append(f"{h}*{lorentz}")
            names.extend([h, c, w])
        else:
            r = f"r{j}"
            terms.append(f"{h}*({r}*{lorentz}+(1-{r})*{gauss})")
            names.extend([h, c, w, r])
        linear.append(h)
    return " + ".join(terms), names, linear


def _averaged(x, y):
    """Sort by energy and average intensities at duplicate energies."""
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size == x.size:
        return ux, y
    sums = np.bincount(inv, weights=y)
    return ux, sums / np.bincount(inv)


def load_curves(path):
    """Read checksum-pinned prepared measurement CSVs named by a manifest.

    Ineligible spectra (fewer than 64 distinct energies or constant
    intensity) are skipped; a manifest with no eligible spectrum fails.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"XPS manifest not found: {path}. Prepare the measured source with "
            "`uv run python -m bench.fetch_xps` (see bench/XPS.md)"
        )
    try:
        manifest = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"XPS manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("XPS manifest must be a JSON object")
    if manifest.get("schema") != 1:
        raise ValueError(f"XPS manifest schema must be 1, got {manifest.get('schema')!r}")
    doi = manifest.get("source_doi")
    if not isinstance(doi, str) or not DOI_RE.match(doi):
        raise ValueError(f"XPS manifest source_doi must be a DOI, got {doi!r}")
    if manifest.get("license") not in {"CC-BY-4.0", "CC0-1.0"}:
        raise ValueError(
            f"XPS source licence must be CC-BY-4.0 or CC0-1.0, got {manifest.get('license')!r}"
        )
    spectra = manifest.get("spectra")
    if not isinstance(spectra, list) or not spectra:
        raise ValueError("XPS manifest spectra must be a non-empty list")
    curves = {}
    seen_ids = set()  # all encountered IDs, including ineligible spectra
    for entry in spectra:
        if not isinstance(entry, dict):
            raise ValueError(f"XPS manifest spectrum entry must be an object, got {entry!r}")
        for key in ("id", "file", "source_member", "sha256"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(f"XPS manifest spectrum missing {key!r}: {entry!r}")
        name = entry["id"]
        if name in seen_ids:
            raise ValueError(f"duplicate spectrum ID: {name}")
        seen_ids.add(name)
        csv = (path.parent / entry["file"]).resolve()
        if not csv.is_relative_to(path.parent.resolve()):
            raise ValueError(f"{name}: spectrum path escapes the manifest directory")
        if not csv.exists():
            raise ValueError(
                f"{name}: spectrum file missing ({csv}); run `uv run python -m bench.fetch_xps`"
            )
        if hashlib.sha256(csv.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name}: checksum mismatch")
        data = pd.read_csv(csv)
        if list(data.columns) != ["energy_ev", "intensity"]:
            raise ValueError(
                f"{name}: CSV columns must be ['energy_ev', 'intensity'], got {list(data.columns)}"
            )
        try:
            x = pd.to_numeric(data["energy_ev"], errors="raise").to_numpy(float)
            y = pd.to_numeric(data["intensity"], errors="raise").to_numpy(float)
        except ValueError as exc:
            raise ValueError(f"{name}: non-numeric energy/intensity data: {exc}") from exc
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = _averaged(x[keep], y[keep]) if keep.any() else (x[:0], y[:0])
        if x.size < MIN_POINTS or float(np.ptp(y)) <= 0:
            continue  # ineligible spectrum: skipped individually, see module docstring
        curves[name] = (x, y)
    if not curves:
        raise ValueError(
            "no eligible measured spectra (need >=64 distinct energies, non-constant intensity)"
        )
    return curves


def initial_params(names, x, y, k):
    """Estimate starts on the normalised axis from the observed spectrum.

    The affine background is fitted through medians of the outer 5% of
    points. Centres come from height-ordered peaks of the detrended
    spectrum (prominence >= 2% of its range); widths are measured at half
    prominence where a peak is detected and filled deterministically
    between detected peaks otherwise. Identical for every solver.
    """
    n = len(x)
    edge = max(1, n // 20)
    xl, xr = float(np.median(x[:edge])), float(np.median(x[-edge:]))
    yl, yr = float(np.median(y[:edge])), float(np.median(y[-edge:]))
    slope = (yr - yl) / (xr - xl) if xr > xl else 0.0
    b = yl - slope * xl
    detrended = y - (b + slope * x)
    span = float(np.ptp(x)) or 1.0
    med_dx = float(np.median(np.diff(x))) if n > 1 else span
    # Detect on a lightly smoothed copy so apex noise does not split one
    # physical peak into several centres; heights still use raw detrended data.
    smoothed = np.convolve(detrended, np.full(5, 0.2), mode="same") if n >= 5 else detrended.copy()
    peaks, _ = find_peaks(
        smoothed,
        prominence=0.02 * float(np.ptp(smoothed)) if n else 0.0,
        distance=max(1, n // 50),
    )
    peaks = sorted(peaks, key=lambda i: (-detrended[i], i))[:k]
    detected = {float(x[i]): i for i in peaks}
    widths = {}
    if len(peaks):
        w_samples, _, _, _ = peak_widths(smoothed, peaks, rel_height=0.5)
        for i, ws in zip(peaks, w_samples, strict=True):
            widths[float(x[i])] = max(float(ws) / 2 * med_dx, 2 * med_dx)
    default_width = float(np.median(list(widths.values()))) if widths else span / (4 * k)
    centres = list(detected)
    grid = np.linspace(-0.85, 0.85, max(2 * k, 3))
    while len(centres) < k:
        c = max(grid, key=lambda v: min((abs(v - u) for u in centres), default=2.0))
        centres.append(float(c))
    centres.sort()
    values = {"b": float(b), "slope": float(slope)}
    floor = float(np.ptp(detrended)) / (4 * k) if k else 0.0
    for j, c in enumerate(centres):
        height = max(float(detrended[np.argmin(abs(x - c))]), floor)
        hwhm = float(np.clip(widths.get(c, default_width), 2 * med_dx, span / 2))
        values.update({f"h{j}": height, f"c{j}": c, f"w{j}": float(np.log(hwhm)), f"r{j}": 0.5})
    return np.array([values[name] for name in names])


def _perturbed(names, near, rng):
    """Scale-aware far start: shift centres by ~1 HWHM, rescale widths.

    Only the nonlinear parameters move (linear coefficients are eliminated
    by variable projection, so moving them would not define a different
    start). ``r`` moves by +/-0.5 and may leave [0, 1]; see module docstring.

    RNG order (documented, changing it invalidates prior evidence): for
    each problem in build order, for each peak in index order, one uniform
    for ``c``, one for ``w`` and, for pseudo-Voigt only, one for ``r``.
    """
    far = near.copy()
    pos = {name: i for i, name in enumerate(names)}
    for name in names:
        j = name[1:]
        if name.startswith("c"):
            far[pos[name]] += rng.uniform(-1.0, 1.0) * float(np.exp(near[pos[f"w{j}"]]))
        elif name.startswith("w"):
            far[pos[name]] += rng.uniform(-0.7, 0.7)
        elif name.startswith("r"):
            far[pos[name]] += rng.uniform(-0.5, 0.5)
    return far


def jacobian_diagnostics(problem, theta):
    """Rank and unscaled condition number of the analytic Jacobian at ``theta``.

    The condition number is computed in raw parameter units (no column
    scaling), so it is sensitive to the parameterisation's scales; treat it
    as a within-suite diagnostic, not a cross-suite invariant. Flags
    redundant or poorly identifiable peaks (e.g. coincident peaks or
    near-collinear components) that loss values alone would hide.
    """
    jac = np.asarray(problem.model.jacobian(np.asarray(theta, float)), float)
    if jac.ndim != 2 or not np.isfinite(jac).all():
        return {"rank": 0, "p": problem.p, "condition": float("inf")}
    s = np.linalg.svd(jac, compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return {"rank": 0, "p": problem.p, "condition": float("inf")}
    rank = int(np.linalg.matrix_rank(jac))
    condition = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    return {"rank": rank, "p": problem.p, "condition": condition}


def _sample_ids(ids, max_spectra, rng):
    """Region-stratified sample: round-robin over regions (suffix after '__').

    Guarantees doublet regions (Ni2p, Al2p, Si2p) enter the sample whenever
    the cap reaches them. RNG order: per round, one ``rng.permutation`` of
    the sorted region list, then one ``rng.choice`` per region in that
    order (choice over the region's remaining sorted IDs).
    """
    by_region = {}
    for sid in ids:
        by_region.setdefault(sid.split("__", 1)[-1], []).append(sid)
    regions = sorted(by_region)
    selected = []
    remaining = {r: list(v) for r, v in by_region.items()}
    while len(selected) < min(max_spectra, len(ids)):
        for region in rng.permutation(regions):
            if len(selected) >= max_spectra:
                break
            pool = remaining[str(region)]
            if not pool:
                continue
            pick = pool.pop(int(rng.choice(len(pool))))
            selected.append(pick)
    return sorted(selected)


def build(spec, rng: np.random.Generator):
    """Sample spectra deterministically, then expand competing models.

    RNG order: the stratified rounds in ``_sample_ids``, then per problem
    (spectrum, peak count, family order) the far-start uniforms documented
    in ``_perturbed``.
    """
    curves = load_curves(spec.path)
    ids = sorted(curves)
    if len(ids) > spec.max_spectra:
        ids = _sample_ids(ids, spec.max_spectra, rng)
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
                far = _perturbed(names, near, rng)
                out.append(
                    Problem(
                        pid=f"{spec.name}/{name}/{sid}",
                        dataset=spec.name,
                        model_name=name,
                        curve=sid,
                        model=model,
                        y=y,
                        starts={"estimate": near, "perturbed": far},
                        objective="competitive",
                        loss_norm=spec.loss_norm,
                        tags={
                            "spectrum": sid,
                            "region": sid.split("__", 1)[-1],
                            "peaks": k,
                            "family": family,
                        },
                    )
                )
    if not out:
        raise ValueError(
            "no XPS problems could be built (every model has p >= m for the sampled spectra)"
        )
    return out
