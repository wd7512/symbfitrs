"""Diagnostics for a fitted model: rank, conditioning, covariance and warnings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _core


def parse_bounds(params, bounds):
    """(lower, upper) in parameter order; None is unbounded on that side."""
    lower, upper = [-np.inf] * len(params), [np.inf] * len(params)
    for name, (lo, hi) in bounds.items():
        if name not in params:
            raise ValueError(f"unknown parameter {name!r}; expected one of {list(params)}")
        lo = -np.inf if lo is None else float(lo)
        hi = np.inf if hi is None else float(hi)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError(f"bounds for {name!r} are NaN")
        if lo > hi:
            raise ValueError(f"bounds for {name!r}: lower {lo} exceeds upper {hi}")
        if lo == hi and not np.isfinite(lo):
            raise ValueError(f"bounds for {name!r} fix a parameter at infinity")
        i = params.index(name)
        lower[i], upper[i] = lo, hi
    return lower, upper


@dataclass(frozen=True)
class Diagnostics:
    """`Model.diagnose` output; see the method for the meaning of each field."""

    names: tuple[str, ...]
    free: tuple[str, ...]
    fixed: tuple[str, ...]
    at_bound: tuple[str, ...]
    rank: int
    cond: float
    cond_unscaled: float
    singular_values: np.ndarray
    unidentified: tuple[dict[str, float], ...]
    sigma: float
    dof: int
    cov: np.ndarray | None
    stderr: np.ndarray | None
    corr: np.ndarray | None
    warnings: tuple[str, ...]

    @property
    def identifiable(self) -> bool:
        """Every free parameter is determined by the data (J has full column rank)."""
        return self.rank == len(self.free)


def _direction(names, v, scale) -> dict[str, float]:
    """A direction in the column-scaled coordinates as a unit vector in parameter space."""
    d = v / scale
    d = d / np.linalg.norm(d)
    big = np.abs(d) >= 1e-3 * np.abs(d).max()
    if d[np.argmax(big)] < 0:  # the dominant coefficient is positive
        d = -d
    return {n: float(c) for n, c, k in zip(names, d, big, strict=True) if k}


def _joined(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# fmt: off
def _warnings(  # noqa: PLR0913
        names, free, free_names, jf, unidentified, ill, worst, cond, corr, corr_warn,
        at_bound, dof, weights):
    warns = []
    for d in unidentified:
        if len(d) > 1:
            warns.append(f"{_joined(d)} are not identifiable: only a combination of them "
                         "is determined by the data")
        else:
            name = next(iter(d))
            active = np.any(jf[:, free_names.index(name)])
            warns.append(f"{name} is not separately identifiable from the other parameters"
                         if active else
                         f"{name} has no effect on the model at these parameters")
    if ill:
        warns.append(f"ill-conditioned (condition number {cond:.1e}): {_joined(worst)} "
                     "are poorly determined together")
    if corr is not None:
        pairs = [f"{names[i]}/{names[j]} {corr[i, j]:+.4f}"
                 for k, i in enumerate(free) for j in free[k + 1:]
                 if abs(corr[i, j]) > corr_warn]
        if pairs:
            warns.append("strongly correlated (each is poorly determined on its own): "
                         + ", ".join(pairs))
    warns += [f"{names[i]} is on a bound: left out of the covariance" for i in at_bound]
    if dof <= 0 and weights is None:
        warns.append("no degrees of freedom left to estimate the noise level")
    return tuple(warns)


def diagnose(  # noqa: PLR0913
        model, x, y, result, *, weights=None, bounds=None, cond_warn=1e8, corr_warn=0.999):
    """How well the data determine the parameters of a fit: rank, conditioning,
    non-identifiable combinations, covariance and standard errors (see `Diagnostics`).

    `result` is a `FitResult` or a parameter vector in `params` order. Pass the `weights`
    and `bounds` the fit used; nothing here runs during `fit`."""
    p = len(names := tuple(model.params))
    theta = np.array(getattr(result, "params", result), dtype=float)
    if theta.shape != (p,) or not np.all(np.isfinite(theta)):
        raise ValueError(f"expected {p} finite parameters, got {theta}")
    y = np.asarray(y, dtype=float).ravel()
    m = y.size
    with np.errstate(all="ignore"):
        jac, res = model.jacobian(x, theta), model.predict(x, theta) - y
    if jac.shape != (m, p):
        raise ValueError(f"x and y disagree: {jac.shape[0]} points in x, {m} in y")
    if weights is not None:
        w = np.asarray(weights, dtype=float).ravel()
        if w.size != m:
            raise ValueError(f"weights must have {m} values")
        jac, res = jac * w[:, None], res * w
    if not (np.all(np.isfinite(jac)) and np.all(np.isfinite(res))):
        raise ValueError("the Jacobian or residuals are not finite at these parameters")
    lo, hi = parse_bounds(names, bounds or {})
    fixed = [i for i in range(p) if lo[i] == hi[i]]
    # The solver's test: a parameter is on a bound only when it equals it (fits clamp exactly).
    at_bound = [i for i in range(p) if i not in fixed and (theta[i] <= lo[i] or theta[i] >= hi[i])]
    free = [i for i in range(p) if i not in fixed and i not in at_bound]
    free_names = tuple(names[i] for i in free)
    nf = len(free)

    jf = jac[:, free]
    norms = np.linalg.norm(jf, axis=0)
    scale = np.where(norms > 0, norms, 1.0)
    if nf:
        _, s, vt = np.linalg.svd(jf / scale, full_matrices=m < nf)
        s_raw = np.linalg.svd(jf, compute_uv=False)
    else:
        s, vt, s_raw = np.zeros(0), np.zeros((0, 0)), np.zeros(0)
    # The solver's own rank cut-off (src/constants.rs), so diagnostics and fits agree on rank.
    tol = (s[0] if s.size else 0.0) * max(m, nf) * _core.RANK_RTOL
    rank = int(np.sum(s > tol))
    if rank == nf and nf:
        cond, cond_raw = float(s[0] / s[-1]), float(s_raw[0] / s_raw[-1])
    else:
        cond, cond_raw = (np.inf, np.inf) if nf else (1.0, 1.0)
    unidentified = tuple(_direction(free_names, v, scale) for v in vt[rank:nf])
    ill = bool(rank == nf and nf and cond > cond_warn)
    worst = _direction(free_names, vt[nf - 1], scale) if ill else {}

    dof = m - rank
    sigma2 = 1.0 if weights is not None else float(res @ res) / dof if dof > 0 else np.nan
    cf = None
    if nf and np.isfinite(sigma2) and rank == nf:
        vs = vt[:nf].T / s[:nf]
        cf = sigma2 * (vs @ vs.T) / np.outer(scale, scale)
    cov = None
    if cf is not None and np.all(np.isfinite(cf)):
        cov = np.full((p, p), np.nan)
        cov[np.ix_(free, free)] = 0.5 * (cf + cf.T)
    stderr = corr = None
    if cov is not None:
        stderr = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        with np.errstate(all="ignore"):
            corr = cov / np.outer(stderr, stderr)

    return Diagnostics(
        names, free_names, tuple(names[i] for i in fixed), tuple(names[i] for i in at_bound),
        rank, cond, cond_raw, s, unidentified,
        float(np.sqrt(sigma2)) if np.isfinite(sigma2) else np.nan,
        dof, cov, stderr, corr,
        _warnings(names, free, free_names, jf, unidentified, ill, worst, cond, corr,
                  corr_warn, at_bound, dof, weights),
    )
# fmt: on
