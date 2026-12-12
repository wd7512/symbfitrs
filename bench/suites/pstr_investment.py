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


def contrast_model(x, y, groups, q, transition_cols, nonlinear=True):
    """Exact row-wise symbolic representation of the profiled panel objective.

    For each firm, H has orthonormal rows and H.T @ H = I - 11.T/T.
    Scale by sqrt((T-1)/T), so mean squared residual equals the original
    within-transformed MSE, not merely a proportional objective.
    """
    from ..models import SymbolicModel

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)
    groups = np.asarray(groups)
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or q.shape != y.shape
        or groups.shape != y.shape
        or not len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("invalid finite panel data")
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    t = int(counts[0])
    if t < 2 or np.any(counts != t):
        raise ValueError("contrast model requires a balanced panel of at least two periods")
    transition_cols = list(transition_cols)
    if len(set(transition_cols)) != len(transition_cols) or any(
        j < 0 or j >= x.shape[1] for j in transition_cols
    ):
        raise ValueError("invalid transition columns")
    order = np.argsort(ids, kind="stable")
    xx = x[order].reshape(-1, t, x.shape[1])
    yy = y[order].reshape(-1, t)
    qq = q[order].reshape(-1, t)
    h = np.zeros((t - 1, t))
    for j in range(1, t):
        h[j - 1, :j] = 1 / np.sqrt(j * (j + 1))
        h[j - 1, j] = -j / np.sqrt(j * (j + 1))
    h *= np.sqrt((t - 1) / t)
    n = len(counts) * (t - 1)
    data = (h @ xx).reshape(n, x.shape[1])
    target = (yy @ h.T).reshape(n)
    variables = [f"x{j}" for j in range(x.shape[1])]
    params = [f"b{j}" for j in range(x.shape[1])]
    terms = [f"b{j}*x{j}" for j in range(x.shape[1])]
    linear = list(params)
    if nonlinear:
        qcols = np.repeat(qq[:, None, :], t - 1, axis=1).reshape(n, t)
        variables.extend(f"q{i}" for i in range(t))
        parts = [data, qcols]
        for j, col in enumerate(transition_cols):
            c = (xx[:, None, :, col] * h[None, :, :]).reshape(n, t)
            parts.append(c)
            variables.extend(f"z{j}_{i}" for i in range(t))
            gate = " + ".join(
                f"z{j}_{i}*(1+tanh(exp(s)*(q{i}-c)/2))/2" for i in range(t)
            )
            terms.append(f"d{j}*({gate})")
            linear.append(f"d{j}")
        params = [*linear, "s", "c"]
        data = np.column_stack(parts)
    model = SymbolicModel(
        "pstr" if nonlinear else "fixed_effects",
        " + ".join(terms),
        params,
        variables,
        data,
        linear=linear,
    )
    return model, target
