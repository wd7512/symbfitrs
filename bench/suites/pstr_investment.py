"""Reference design for panel smooth-transition regression with firm effects.

Not registered until identical within-transformed residuals are supported by
both benchmark runners. No firm effects are fitted as extra parameters.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def within(values, groups):
    """Subtract each firm's mean, preserving observation order."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    if v.ndim not in (1, 2) or g.ndim != 1 or len(g) != len(v) or not len(g):
        raise ValueError("invalid panel dimensions")
    _, ids, counts = np.unique(g, return_inverse=True, return_counts=True)
    a = v.reshape(len(v), -1)
    sums = np.zeros((len(counts), a.shape[1]))
    np.add.at(sums, ids, a)
    return (a - sums[ids] / counts[ids, None]).reshape(v.shape)


def design(x, groups, q, transition_cols, nonlinear):
    """Within-transform the full design AFTER multiplying by the transition.

    With no nonlinear coordinates this is linear fixed effects. Otherwise
    nonlinear = (log gamma, threshold) defines one logistic regime.
    """
    x = np.asarray(x, dtype=float)
    q = np.asarray(q, dtype=float)
    z = np.asarray(nonlinear, dtype=float)
    if x.ndim != 2 or q.shape != (len(x),) or z.shape not in ((0,), (2,)):
        raise ValueError("invalid PSTR dimensions")
    if not z.size:
        return within(x, groups)
    gamma = np.exp(z[0])
    g = expit(gamma * (q - z[1]))
    return within(np.column_stack((x, x[:, transition_cols] * g[:, None])), groups)


def predict(x, groups, q, transition_cols, nonlinear, linear):
    return design(x, groups, q, transition_cols, nonlinear) @ np.asarray(linear)
