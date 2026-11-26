"""Equation families with analytic Jacobians.

Every model exposes the same kernels (``predict`` / ``jacobian``) and, when it is
separable, the basis kernels VarPro needs. ``predict`` and ``jacobian`` of the
mixtures are built from the same basis kernels, so all solvers share one code path.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Model:
    """Base model: theta (p,) -> prediction (m,)."""

    family: str
    p: int
    x: np.ndarray
    lower: np.ndarray  # bounds of the sampling box (not enforced during fitting)
    upper: np.ndarray
    param_scale: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.param_scale = np.maximum(np.abs(self.lower), np.abs(self.upper))

    @property
    def m(self) -> int:
        return self.x.size

    @property
    def n_linear(self) -> int:
        return 0

    def predict(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass
class MixtureModel(Model):
    """f(x) = sum_k a_k * phi(b_k x); theta = [a_1..a_K, b_1..b_K].

    Conditionally linear in ``a``: VarPro eliminates it.
    """

    @property
    def n_terms(self) -> int:
        return self.p // 2

    @property
    def n_linear(self) -> int:
        return self.n_terms

    def split(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = self.n_terms
        return theta[:k], theta[k:]

    @staticmethod
    def join(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        return np.concatenate([alpha, beta])

    # --- basis kernels (overridden per family) ---
    def basis(self, beta: np.ndarray) -> np.ndarray:
        """Phi[i, k] = phi(b_k, x_i), shape (m, K)."""
        raise NotImplementedError

    def basis_and_deriv(self, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Phi, dPhi/db) where column k of dPhi depends only on b_k."""
        raise NotImplementedError

    # --- shared kernels ---
    def predict(self, theta: np.ndarray) -> np.ndarray:
        alpha, beta = self.split(theta)
        return self.basis(beta) @ alpha

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        alpha, beta = self.split(theta)
        phi, dphi = self.basis_and_deriv(beta)
        return np.hstack([phi, dphi * alpha])


@dataclass
class ExpMixture(MixtureModel):
    def basis(self, beta):
        return np.exp(-np.outer(self.x, beta))

    def basis_and_deriv(self, beta):
        phi = self.basis(beta)
        return phi, -self.x[:, None] * phi


@dataclass
class SinMixture(MixtureModel):
    def basis(self, beta):
        return np.sin(np.outer(self.x, beta))

    def basis_and_deriv(self, beta):
        arg = np.outer(self.x, beta)
        return np.sin(arg), self.x[:, None] * np.cos(arg)


@dataclass
class CoupledTanh(Model):
    """f(x) = tanh(sum_k theta_k * phi_k(x)), phi_k(x) = cos(k pi x) / sqrt(p).

    Non-separable: no conditionally linear parameters.
    """

    design: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        k = np.arange(self.p)
        self.design = np.cos(np.pi * np.outer(self.x, k)) / np.sqrt(self.p)

    def predict(self, theta):
        return np.tanh(self.design @ theta)

    def jacobian(self, theta):
        f = np.tanh(self.design @ theta)
        return (1.0 - f * f)[:, None] * self.design


FAMILY_CLASSES: dict[str, type[Model]] = {
    "exp_mixture": ExpMixture,
    "sin_mixture": SinMixture,
    "coupled_tanh": CoupledTanh,
}
