"""Model interface shared by every solver.

A model maps parameters ``theta`` (p,) to predictions (m,) on fixed inputs ``x``
and provides an analytic Jacobian (m, p). Models that are conditionally linear in a
subset of parameters (``linear_idx``) can be used by VarPro:

    f(x; alpha, beta) = Phi(beta) @ alpha + c(beta)

The default ``separable`` / ``nonlinear_jacobian`` are derived from ``predict`` and
``jacobian``; specialised models may override them for speed.
"""

from __future__ import annotations

import numpy as np


class Model:
    def __init__(self, name: str, x: np.ndarray, param_names: list[str], linear_idx=()):
        self.name = name
        self.x = np.asarray(x, dtype=float)
        self.param_names = list(param_names)
        self.linear_idx = np.asarray(sorted(linear_idx), dtype=int)
        mask = np.ones(self.p, bool)
        mask[self.linear_idx] = False
        self.nonlinear_idx = np.flatnonzero(mask)

    # ---- shape ----
    @property
    def p(self) -> int:
        return len(self.param_names)

    @property
    def m(self) -> int:
        return self.x.shape[0]

    @property
    def n_linear(self) -> int:
        return self.linear_idx.size

    # ---- kernels (override) ----
    def predict(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # ---- separable structure (VarPro) ----
    def split(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return theta[self.linear_idx], theta[self.nonlinear_idx]

    def join(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        theta = np.empty(self.p)
        theta[self.linear_idx] = alpha
        theta[self.nonlinear_idx] = beta
        return theta

    def separable(self, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Phi(beta), c(beta)) such that f = Phi @ alpha + c."""
        theta = self.join(np.zeros(self.n_linear), beta)
        return self.jacobian(theta)[:, self.linear_idx], self.predict(theta)

    def nonlinear_jacobian(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """df/dbeta at (alpha, beta), shape (m, n_nonlinear)."""
        return self.jacobian(self.join(alpha, beta))[:, self.nonlinear_idx]

    def describe(self) -> str:
        lin = [self.param_names[i] for i in self.linear_idx]
        return f"{self.name}: p={self.p}, m={self.m}, linear={lin or 'none'}"
