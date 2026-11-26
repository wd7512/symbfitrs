"""F: Variable projection + LM (Kaufman Jacobian).

For a separable model f = Phi(beta) @ alpha the linear parameters are eliminated:
alpha(beta) solves min ||Phi alpha - y|| via a rank-revealing SVD (no explicit
inverse). The outer LM sees the full residual r = Phi alpha(beta) - y, which is
the original residual at the reconstructed theta = [alpha, beta], so it is scored
exactly like every other solver; the inner solve is included in fev time.

Kaufman's approximation to the projected Jacobian:
    J = (I - U U^T) dPhi/dbeta[alpha]
where U spans range(Phi). Models without linear parameters fall back to plain LM.
"""

from __future__ import annotations

import numpy as np

from .base import Solver
from .least_squares import run_least_squares


class VarProLM(Solver):
    name = "varpro_lm"
    iteration_meaning = "interval between Jacobian evaluations (outer MINPACK LM)"

    def label(self, model) -> str:
        return self.name if model.n_linear > 0 else f"{self.name} (LM fallback)"

    def run(self, theta0, ev):
        model = ev.model
        if model.n_linear == 0:
            return run_least_squares(ev.residual, ev.jacobian, theta0, ev, "lm")

        y = ev.y
        cache: dict = {}

        def inner(beta):
            key = beta.tobytes()
            if cache.get("key") == key:
                return cache
            with ev.timed("fev"):
                phi, dphi = model.basis_and_deriv(beta)
                if not np.all(np.isfinite(phi)):  # overflowing trial: reject, don't crash SVD
                    ev.counters.n_nonfinite += 1
                    inf = np.full(y.size, np.inf)
                    cache.update(
                        key=key,
                        U=np.zeros((y.size, 0)),
                        alpha=np.zeros(phi.shape[1]),
                        dphi=np.zeros_like(phi),
                        r=inf,
                    )
                    return cache
                U, sv, Vt = np.linalg.svd(phi, full_matrices=False)
                tol = (
                    (sv[0] if sv.size and np.isfinite(sv[0]) else 0.0)
                    * max(phi.shape)
                    * np.finfo(float).eps
                )
                rank = int(np.sum(sv > tol))
                U = U[:, :rank]
                alpha = Vt[:rank].T @ ((U.T @ y) / sv[:rank])
                r = phi @ alpha - y
                ev.record(model.join(alpha, beta), r)
            cache.update(key=key, U=U, alpha=alpha, dphi=dphi, r=r)
            return cache

        def residual(beta):
            if not np.all(np.isfinite(beta)):
                return np.full(y.size, np.inf)
            return inner(beta)["r"]

        def jacobian(beta):
            c = inner(beta)
            with ev.timed("jev"):
                D = c["dphi"] * c["alpha"]
                J = D - c["U"] @ (c["U"].T @ D)
            return J

        _, beta0 = model.split(theta0)
        return run_least_squares(residual, jacobian, beta0.copy(), ev, "lm")
