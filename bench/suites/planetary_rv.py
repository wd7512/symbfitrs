"""Reference kernel for weighted multi-Keplerian radial-velocity regression.

A draft benchmark kernel, not registered until all solver paths support it.
Time is in days; log periods use days, velocities use m/s.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def eccentric_anomaly(mean_anomaly, eccentricity):
    """Solve E - e sin(E) = M by monotone bisection for 0 <= e < 1."""
    m = (np.asarray(mean_anomaly, dtype=float) + np.pi) % (2 * np.pi) - np.pi
    e = float(eccentricity)
    if not 0 <= e < 1:
        raise ValueError("eccentricity must be in [0, 1)")
    lo, hi = m - e, m + e
    for _ in range(55):
        mid = (lo + hi) / 2
        negative = mid - e * np.sin(mid) < m
        lo = np.where(negative, mid, lo)
        hi = np.where(negative, hi, mid)
    return (lo + hi) / 2


def design(time, instrument, nonlinear, n_instruments):
    """Columns for linear cos/sin orbital amplitudes and instrument offsets.

    Each planet has three nonlinear coordinates: log period, logit
    eccentricity and mean anomaly at the shared epoch.
    """
    t = np.asarray(time, dtype=float)
    ids = np.asarray(instrument)
    z = np.asarray(nonlinear, dtype=float)
    if (
        t.ndim != 1
        or ids.shape != t.shape
        or ids.dtype.kind not in "iu"
        or np.any((ids < 0) | (ids >= n_instruments))
        or z.ndim != 1
        or z.size % 3
    ):
        raise ValueError("invalid RV design dimensions")
    columns = []
    for log_p, logit_e, phase in z.reshape(-1, 3):
        period = np.exp(log_p)
        e = min(float(expit(logit_e)), np.nextafter(1.0, 0.0))
        anomaly = eccentric_anomaly(2 * np.pi * t / period + phase, e)
        denom = 1 - e * np.cos(anomaly)
        cos_nu = (np.cos(anomaly) - e) / denom
        sin_nu = np.sqrt(1 - e * e) * np.sin(anomaly) / denom
        columns.extend([cos_nu + e, sin_nu])
    columns.extend((ids == j).astype(float) for j in range(n_instruments))
    return np.column_stack(columns)


def predict(time, instrument, nonlinear, linear, n_instruments):
    return design(time, instrument, nonlinear, n_instruments) @ np.asarray(linear)
