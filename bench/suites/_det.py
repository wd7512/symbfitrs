"""Platform-deterministic least squares for gate-workload case construction.

The gate pin digest rounds case floats to six significant digits, so loader
computations that feed starts or references must not depend on BLAS kernel
last-digit differences (``matmul``/``lstsq``/``dot`` vary between CPU
kernels). Normal-equation entries summed with ``math.fsum`` are correctly
rounded regardless of order, and the elimination here is fixed-order IEEE
arithmetic, so results are bit-identical across platforms. Falls back to
``np.linalg.lstsq`` only for (near-)singular designs.
"""

from __future__ import annotations

import math

import numpy as np


def solve(matrix, rhs):
    """Solve a small dense system by Gaussian elimination; None if singular."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    scale = max((abs(matrix[i][i]) for i in range(n)), default=0.0) or 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= 1e-13 * scale:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(col + 1, n):
            factor = aug[r][col] / aug[col][col]
            if factor:
                for k in range(col, n + 1):
                    aug[r][k] -= factor * aug[col][k]
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = aug[i][n] - math.fsum(aug[i][j] * out[j] for j in range(i + 1, n))
        out[i] = total / aug[i][i]
    return out


def ols(design, target):
    """Least squares via fsum-accumulated normal equations (see module docstring)."""
    a = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float)
    cols = [a[:, j].tolist() for j in range(a.shape[1])]
    values = y.tolist()
    n = len(cols)
    gram = [
        [math.fsum(x * z for x, z in zip(cols[i], cols[j], strict=True)) for j in range(n)]
        for i in range(n)
    ]
    rhs = [math.fsum(x * t for x, t in zip(cols[i], values, strict=True)) for i in range(n)]
    beta = solve(gram, rhs)
    if beta is None:
        fallback, *_ = np.linalg.lstsq(a, y, rcond=None)
        return fallback
    return np.array(beta)


def loss(problem, theta):
    """``Problem.loss_at`` with the residual sum accumulated by ``math.fsum``."""
    weights = problem.weights
    resid = problem.model.predict(theta) - problem.y
    if weights is not None:
        resid = weights * resid
    sse = math.fsum(float(v) * float(v) for v in resid)
    y_eff = problem.y if weights is None else weights * problem.y
    values = y_eff.tolist()
    if problem.loss_norm == "mse":
        denom = 1.0
    elif problem.loss_norm == "sum_of_squares":
        denom = 1.0 / len(values)
    elif problem.loss_norm == "variance":
        mean = math.fsum(values) / len(values)
        denom = max(math.fsum((v - mean) * (v - mean) for v in values) / len(values), 1e-30)
    else:
        denom = max(math.fsum(v * v for v in values) / len(values), 1e-12)
    return sse / len(values) / denom
