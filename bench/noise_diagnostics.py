"""Noise-audit diagnostics. Reported beside the scored objectives, never gated.

A noisy case is scored against the least-squares optimum of its sample. These columns say
how that fit relates to the noise-free problem underneath:

- ``generator_error``: worst coordinate error against the generating parameters, relative
  to max(|generator|, 1), after the same symmetry alignment the scorer uses.
- ``curve_error``: RMS distance between the fitted and the clean curve, relative to the
  clean signal's RMS. Fitting noise shows up here, not in the loss.
- ``beats_optimum``: the final loss is below the stored optimum's. The reference is a
  local optimum nearest the generator, so another basin can fit the sample better.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .experiment import ExperimentConfig
from .manifest import data_digest
from .scoring import parameter_error
from .suites import build_problems
from .suites.noise_audit import SYMMETRY


def _problems(meta):
    raw = meta["config"]
    if not any(ds.get("kind") == "noise_audit" for ds in raw.get("datasets", [])):
        return {}
    # Only the datasets and seed rebuild problems. Native fitter runs add solvers that the
    # Python roster does not list, so validate with a roster it accepts.
    cfg = ExperimentConfig.model_validate(raw | {"solvers": ["scipy_lm"]})
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    planned = {row["problem"]: row["data_sha256"] for row in meta["schedule"]}
    out = {}
    for pb in problems:
        if pb.dataset != "noise_audit" or pb.pid not in planned:
            continue
        if planned.get(pb.pid) != data_digest(pb):
            raise ValueError(f"{pb.pid}: rebuilt data differ from the scheduled run")
        out[pb.pid] = pb
    return out


def diagnostics(meta, fits) -> pd.DataFrame | None:
    """One row per final-cap noise-audit fit, or None when the run has none."""
    problems = _problems(meta)
    if not problems:
        return None
    cap = meta["config"]["budgets_ms"][-1]
    rows = []
    for fit in fits:
        pb = problems.get(fit["problem"])
        if pb is None or fit["budget_ms"] != cap:
            continue
        generator = np.array(pb.tags["generator"])
        clean = pb.model.predict(generator)
        row = {
            "problem": pb.pid,
            "solver": fit["solver"],
            "start": fit["start"],
            "family": pb.tags["family"],
            "noise": pb.tags["noise"],
            "scale": pb.tags["scale"],
            "objective": pb.objective,
            "generator_error": np.inf,
            "curve_error": np.inf,
            "beats_optimum": False,
        }
        theta = fit["best_theta"]
        if theta is not None:
            symmetry = SYMMETRY.get(pb.tags["family"], "identity")
            target = SimpleNamespace(truth=generator, symmetry=symmetry)
            row["generator_error"] = parameter_error(theta, target, 1.0, 1.0)
            with np.errstate(all="ignore"):
                gap = pb.model.predict(np.array(theta)) - clean
                row["curve_error"] = float(np.sqrt(np.mean(gap**2) / np.mean(clean**2)))
            if pb.objective == "recovery" and pb.ref_loss and fit["best_loss"] is not None:
                row["beats_optimum"] = fit["best_loss"] < pb.ref_loss * (1 - 1e-9)
        rows.append(row)
    return pd.DataFrame(rows)


def summary(table: pd.DataFrame) -> list[str]:
    """Median errors and optimum beats by solver and noise law, as markdown lines."""
    noisy = table[table.noise != "none"]
    grouped = noisy.groupby(["solver", "noise", "scale"])
    stats = grouped.agg(
        fits=("problem", "size"),
        generator_error=("generator_error", "median"),
        curve_error=("curve_error", "median"),
        beats_optimum=("beats_optimum", "sum"),
    )
    lines = [
        "## Noise diagnostics (not gated)",
        "",
        "Final-cap medians. Generator error is relative to max(|generator|, 1); curve error"
        " is relative to the clean signal RMS. Cauchy is reported, not gated. Per fit:"
        " noise_diagnostics.csv.",
        "",
        "| Solver | Noise | Scale | Fits | Generator error | Curve error | Beat stored optimum |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for (solver, noise, scale), r in stats.iterrows():
        lines.append(
            f"| {solver} | {noise} | {scale} | {int(r.fits)} | {r.generator_error:.3g} |"
            f" {r.curve_error:.3g} | {int(r.beats_optimum)} |"
        )
    return [*lines, ""]
