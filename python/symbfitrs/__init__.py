"""Fast nonlinear least-squares fitting of symbolic expressions on millisecond CPU budgets.

model = symbfitrs.compile("a*exp(-b*x) + c")
result = model.fit(x, y, budget_ms=5)

results = symbfitrs.Pool(threads=8).fit_many([(expr_or_model, x, y), ...], budget_ms=5)
eb = symbfitrs.empirical_bayes(model, [(x1, y1), (x2, y2), ...])  # many curves, shared prior
d = model.diagnose(x, y, result)  # on request: conditioning, identifiability, standard errors
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version

import numpy as np

from . import _core

__all__ = [
    "Diagnostics",
    "EmpiricalBayesResult",
    "FitResult",
    "Model",
    "Pool",
    "ProfileResult",
    "compile",
    "empirical_bayes",
]
__version__ = version("symbfitrs")


@dataclass(frozen=True)
class FitResult:
    """Best parameters found and how the fit ended.

    `status` is "converged", "stalled" (no further progress), "max_steps" (`max_steps` accepted
    updates taken), "deadline" (budget spent; `params`
    is the best so far), "failure" or "error" (the job could not run; see `message`).
    """

    names: tuple[str, ...]
    params: np.ndarray
    loss: float  # mean squared (weighted) residual at params
    status: str
    message: str = ""
    nfev: int = 0
    time_ms: float = 0.0
    n_nonfinite: int = 0  # evaluations with a non-finite loss (skipped)
    # each improvement of the best loss: when (ms since the call) and the new best
    history_ms: np.ndarray = field(default_factory=lambda: np.array([]))
    history_loss: np.ndarray = field(default_factory=lambda: np.array([]))
    # accepted optimizer updates completed; with `trace=True`, the full parameter vector (in
    # `names` order) at step 0 and after each accepted update: (steps + 1, n_params). Step 0 is
    # the start; linear parameters that the solver eliminates are already solved exactly at it.
    steps: int = 0
    trace: np.ndarray | None = None
    # with several starts (a 2-D `p0`), every start's final loss and parameters, in start order;
    # `params`, `loss`, `status`, `steps`, the history and the trace are the best start's. Starts
    # that end at clearly different losses, or at the same loss with different parameters, show
    # that the fit has more than one optimum.
    start_losses: np.ndarray = field(default_factory=lambda: np.array([]))
    start_params: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    @property
    def success(self) -> bool:
        return self.status in ("converged", "stalled") and bool(np.isfinite(self.loss))

    def __getitem__(self, name: str) -> float:
        return float(self.params[self.names.index(name)])

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.params.tolist(), strict=True))


@dataclass(frozen=True)
class ProfileResult:
    """`Model.profile` output: the best fit at every point of the grid of fixed parameters.

    `loss` has one axis per fixed parameter (`fixed` order, values in `grids`); `params` adds a
    last axis with every parameter in `names` order, the fixed ones included; `status` is each
    point's fit status. A point whose fit could not run has NaN loss and parameters."""

    fixed: tuple[str, ...]
    grids: tuple[np.ndarray, ...]
    loss: np.ndarray
    params: np.ndarray
    status: np.ndarray
    names: tuple[str, ...]

    def best(self) -> dict[str, float]:
        """The grid point with the lowest loss, as {name: value} for every parameter. Raises
        ValueError when no point has a finite loss."""
        if not np.isfinite(self.loss).any():
            raise ValueError("no grid point has a finite loss")
        i = np.unravel_index(np.nanargmin(self.loss), self.loss.shape)
        return dict(zip(self.names, self.params[i].tolist(), strict=True))


@dataclass(frozen=True)
class Diagnostics:
    """`Model.diagnose` output: how well the data determine the parameters at a fit.

    Built from the (weighted) Jacobian J at the parameters. Parameters fixed by `lo == hi` or
    sitting on a bound are listed in `fixed` and `at_bound` and left out; everything else is
    about the remaining `free` parameters.

    - `rank`: numerical rank of J (singular values ≤ smax · max(m, n) · eps count as zero, the
      solver's own rule). `rank < len(free)` means some parameter combination is not
      identifiable: the model's output does not change along it.
    - `unidentified`: one {name: coefficient} per such direction (a unit vector in parameter
      space; coefficients below 1e-3 of the largest are dropped). `{"b": 0.71, "c": -0.71}` says
      only b + c is determined.
    - `cond`: condition number of J with unit-norm columns (so a difference of units or scale
      alone does not count), inf when rank-deficient; `cond_unscaled` is the plain one.
      `singular_values` are the column-scaled ones, largest first.
    - `sigma`: noise level used for `cov`. Without weights or a prior, σ² = SSE / (m − rank) from
      the residuals (as `curve_fit` with `absolute_sigma=False`); with weights, the weights are
      taken as 1/σ and σ = 1 (as `absolute_sigma=True`); with a prior the objective's own scale
      is used, σ = 1. `dof` = m − rank.
    - `cov`, `stderr`, `corr`: σ² (JᵀJ)⁻¹ (plus the prior's precision, if given) in `names`
      order, NaN in the rows of fixed and bounded parameters; None when the data leave a
      direction undetermined and there is no prior to fix it, or when the result is not finite.
    - `warnings`: plain-language findings; empty when nothing looks wrong.

    These are local, linearised statements at one point: they do not detect other optima (use
    several starts) and standard errors assume the model is right and the noise is Gaussian."""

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
    if d[np.argmax(big)] < 0:  # the first named parameter's coefficient is positive
        d = -d
    return {n: float(c) for n, c, k in zip(names, d, big, strict=True) if k}


def _joined(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _bytes(a, n: int | None, what: str) -> bytes:
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.ndim != 1 or (n is not None and a.size != n):
        raise ValueError(f"{what} must be 1-D" + (f" with {n} values" if n is not None else ""))
    return a.tobytes()


def _columns(x, variables: Sequence[str]) -> list:
    """x as one array per variable: an array (one variable), a (k, m) array, a sequence of k
    arrays, or a mapping from variable name to array."""
    if isinstance(x, dict):
        missing = [v for v in variables if v not in x]
        if missing:
            raise ValueError(f"x has no column for {missing}")
        return [x[v] for v in variables]
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1 and len(variables) == 1:
        return [a]
    if a.ndim == 2 and a.shape[0] == len(variables):
        return list(a)
    raise ValueError(f"x must give {len(variables)} column(s) for variables {list(variables)}")


def _args(variables, x, y, weights, first):
    """(x columns, y, weights) as bytes for the Rust side, plus `first`, the first start."""
    yb = _bytes(y, None, "y")
    m = len(yb) // 8
    xs = [_bytes(c, m, f"x[{v!r}]") for v, c in zip(variables, _columns(x, variables), strict=True)]
    w = None if weights is None else _bytes(weights, m, "weights")
    return xs, yb, w, first


def _starts(p0):
    """p0 as (first start, further starts): a 1-D p0 is one start, a 2-D one a start per row."""
    if p0 is None:
        return None, []
    if type(p0) is list or type(p0) is tuple:  # the common case, without a round trip through NumPy
        try:  # noqa: SIM105 (a plain try is free; contextlib.suppress is not)
            return [float(v) for v in p0], []
        except TypeError:  # nested (one start per row): NumPy below
            pass
    a = np.asarray(p0, dtype=np.float64)
    if a.ndim == 1:
        return a.tolist(), []
    if a.ndim == 2 and len(a) > 0:
        return a[0].tolist(), a[1:].tolist()
    raise ValueError("p0 must be 1-D (one start) or 2-D (one start per row)")


Bounds = Mapping[str, tuple[float | None, float | None]]


def _bounds(params: Sequence[str], bounds: Bounds | None, strict: bool = True):
    """{name: (lo, hi)} as (lower, upper) lists in `params` order; (None, None) = no bounds.
    With `strict`, a name that is not in `params` is an error; otherwise it is skipped."""
    if not bounds:
        return None, None
    unknown = [n for n in bounds if n not in params]
    if unknown and strict:
        raise ValueError(f"bounds for unknown parameters {unknown}")
    if len(unknown) == len(bounds):
        return None, None
    lo, hi = [], []
    for n in params:
        a, b = bounds.get(n, (None, None))
        lo.append(-np.inf if a is None else float(a))
        hi.append(np.inf if b is None else float(b))
        if not (lo[-1] <= hi[-1] and lo[-1] < np.inf and hi[-1] > -np.inf):  # also catches NaN
            raise ValueError(
                f"bounds for {n!r} must have lower <= upper, lower < inf, upper > -inf"
            )
    return lo, hi


def _prior(p: int, prior):
    """(mean, cov) -> (mean, L row-major) with Lᵀ L = cov⁻¹, for the Rust side; None stays None."""
    if prior is None:
        return None
    mean, cov = prior
    mean = np.asarray(mean, dtype=float).ravel()
    cov = np.atleast_2d(np.asarray(cov, dtype=float))
    if mean.shape != (p,) or cov.shape != (p, p):
        raise ValueError(f"prior must be (mean of {p} values, {p} x {p} covariance)")
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))):
        raise ValueError("the prior mean and covariance must be finite")
    if not np.array_equal(cov, cov.T):
        cov = 0.5 * cov + 0.5 * cov.T
    try:
        c = np.linalg.cholesky(cov)
        factor = np.linalg.solve(c, np.eye(p))  # cov = C Cᵀ, so L = C⁻¹
    except np.linalg.LinAlgError as e:
        raise ValueError("the prior covariance must be symmetric positive definite") from e
    return (mean.tolist(), factor.ravel().tolist())


def _stack_columns(per_curve: list) -> list:
    """Concatenate each variable's column over curves (columns as returned by `_columns`)."""
    return [np.concatenate([np.asarray(c[j], dtype=float) for c in per_curve])
            for j in range(len(per_curve[0]))]  # fmt: skip


def _result(raw) -> FitResult:
    (
        names,
        params,
        loss,
        status,
        message,
        nfev,
        n_nonfinite,
        time_ms,
        hist_ms,
        hist_loss,
        steps,
        (trace, start_losses, start_params),
    ) = raw
    names = tuple(names)
    # Built without FitResult.__init__: a frozen dataclass sets each of its 14 fields through
    # object.__setattr__, which is a measurable share of a sub-millisecond fit.
    r = object.__new__(FitResult)
    r.__dict__.update(
        names=names,
        params=np.array(params, dtype=float),
        loss=loss,
        status=status,
        message=message,
        nfev=nfev,
        time_ms=time_ms,
        n_nonfinite=n_nonfinite,
        history_ms=np.array(hist_ms, dtype=float),
        history_loss=np.array(hist_loss, dtype=float),
        steps=steps,
        trace=None if trace is None else np.array(trace, dtype=float).reshape(-1, len(names)),
        start_losses=np.array(start_losses, dtype=float),
        start_params=np.array(start_params, dtype=float).reshape(len(start_losses), len(names)),
    )
    return r


class Model:
    """A compiled expression: parsed, differentiated and split into linear and nonlinear
    parameters once, then fitted any number of times."""

    def __init__(self, core: _core.Model, expr: str | None = None) -> None:
        self._core = core
        self._expr = expr  # kept so that `profile` can recompile with parameters fixed

    @property
    def params(self) -> list[str]:
        return self._core.params

    @property
    def variables(self) -> list[str]:
        return self._core.variables

    @property
    def linear(self) -> list[str]:
        """Parameters solved exactly at every step (the model is jointly linear in them)."""
        return [self.params[i] for i in self._core.linear]

    def predict(self, x, params) -> np.ndarray:
        """f(x; params) at every data point."""
        cols = _columns(x, self.variables)
        m = np.asarray(cols[0]).size if cols else 1
        xs = [_bytes(c, m, f"x[{v!r}]") for v, c in zip(self.variables, cols, strict=True)]
        return np.array(self._core.predict(xs, [float(v) for v in params]))

    def jacobian(self, x, params) -> np.ndarray:
        """∂f/∂θ at every data point, shape (m, p), columns in `params` order."""
        cols = _columns(x, self.variables)
        m = np.asarray(cols[0]).size if cols else 1
        xs = [_bytes(c, m, f"x[{v!r}]") for v, c in zip(self.variables, cols, strict=True)]
        flat = self._core.jacobian(xs, [float(v) for v in params])
        return np.array(flat).reshape(-1, len(self.params))

    def diagnose(
        self,
        x,
        y,
        result,
        *,
        weights=None,
        bounds: Bounds | None = None,
        prior=None,
        cond_warn: float = 1e8,
        corr_warn: float = 0.999,
    ) -> Diagnostics:
        """How well the data determine the parameters of a fit: rank, conditioning,
        non-identifiable combinations, covariance and standard errors (see `Diagnostics`).

        `result` is a `FitResult` (with several starts, its best start) or a parameter vector
        in `params` order. Pass the `weights`, `bounds` and `prior` the fit used. Nothing here
        runs during `fit`: it costs one Jacobian evaluation and one SVD when called.

        Warnings are given for a rank-deficient Jacobian, a column-scaled condition number
        above `cond_warn`, a pair of parameters correlated beyond ±`corr_warn`, parameters on
        a bound, and no degrees of freedom left for the noise estimate."""
        names = tuple(self.params)
        p = len(names)
        theta = np.asarray(result.params if isinstance(result, FitResult) else result, float)
        if theta.shape != (p,):
            raise ValueError(f"expected {p} parameters, got shape {theta.shape}")
        if not np.all(np.isfinite(theta)):
            raise ValueError("cannot diagnose non-finite parameters")
        y = np.asarray(y, dtype=float).ravel()
        m = y.size
        with np.errstate(all="ignore"):
            jac = self.jacobian(x, theta)
            res = self.predict(x, theta) - y
        if jac.shape != (m, p):
            raise ValueError(f"x and y disagree: {jac.shape[0]} points in x, {m} in y")
        if weights is not None:
            w = np.asarray(weights, dtype=float).ravel()
            if w.size != m:
                raise ValueError(f"weights must have {m} values")
            jac = jac * w[:, None]
            res = res * w
        if not (np.all(np.isfinite(jac)) and np.all(np.isfinite(res))):
            raise ValueError("the Jacobian or residuals are not finite at these parameters")

        lo, hi = _bounds(names, bounds) if bounds else (None, None)
        fixed, at_bound = [], []
        if lo is not None:
            for i in range(p):
                if lo[i] == hi[i]:
                    fixed.append(i)
                elif any(np.isfinite(b) and np.isclose(theta[i], b, rtol=1e-10, atol=1e-12)
                         for b in (lo[i], hi[i])):  # fmt: skip
                    at_bound.append(i)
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
        tol = (s[0] if s.size else 0.0) * max(m, nf) * np.finfo(float).eps
        rank = int(np.sum(s > tol))
        if rank == nf and nf:
            cond, cond_raw = float(s[0] / s[-1]), float(s_raw[0] / s_raw[-1])
        else:
            cond, cond_raw = (np.inf, np.inf) if nf else (1.0, 1.0)
        unidentified = tuple(_direction(free_names, v, scale) for v in vt[rank:nf])

        dof = m - rank
        if weights is None and prior is None:
            sigma2 = float(res @ res) / dof if dof > 0 else np.nan
        else:
            sigma2 = 1.0

        cov = cf = prec = None
        if prior is not None:
            _, factor = _prior(p, prior)
            factor = np.asarray(factor).reshape(p, p)[:, free]
            prec = factor.T @ factor
        if nf and np.isfinite(sigma2):
            if prec is None and rank == nf:
                # σ² D⁻¹ V Σ⁻² Vᵀ D⁻¹ from the SVD of the scaled Jacobian, no explicit inverse
                vs = vt[:nf].T / s[:nf]
                cf = sigma2 * (vs @ vs.T) / np.outer(scale, scale)
            elif prec is not None:
                with contextlib.suppress(np.linalg.LinAlgError):
                    cf = np.linalg.inv(jf.T @ jf / sigma2 + prec)
            if cf is not None and np.all(np.isfinite(cf)):
                cov = np.full((p, p), np.nan)
                cov[np.ix_(free, free)] = 0.5 * (cf + cf.T)
        stderr = corr = None
        if cov is not None:
            stderr = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            with np.errstate(all="ignore"):
                corr = cov / np.outer(stderr, stderr)

        warns = []
        for d in unidentified:
            if len(d) == 1:
                name = next(iter(d))
                if np.any(jf[:, free_names.index(name)]):
                    warns.append(f"{name} is not separately identifiable from the other parameters")
                else:
                    warns.append(f"{name} has no effect on the model at these parameters")
            else:
                why = " (the prior fixes the rest)" if prior is not None else ""
                warns.append(f"{_joined(d)} are not identifiable: only a combination of them is "
                             f"determined by the data{why}")  # fmt: skip
        if rank == nf and nf and cond > cond_warn:
            worst = _direction(free_names, vt[nf - 1], scale)
            warns.append(f"ill-conditioned (condition number {cond:.1e}): {_joined(worst)} "
                         "are poorly determined together")  # fmt: skip
        if corr is not None:
            pairs = [f"{names[i]}/{names[j]} {corr[i, j]:+.4f}"
                     for k, i in enumerate(free) for j in free[k + 1:]
                     if abs(corr[i, j]) > corr_warn]  # fmt: skip
            if pairs:
                warns.append("strongly correlated (each is poorly determined on its own): "
                             + ", ".join(pairs))  # fmt: skip
        for i in at_bound:
            warns.append(f"{names[i]} is on a bound: left out of the covariance")
        if dof <= 0 and weights is None and prior is None:
            warns.append("no degrees of freedom left to estimate the noise level")

        return Diagnostics(
            names=names,
            free=free_names,
            fixed=tuple(names[i] for i in fixed),
            at_bound=tuple(names[i] for i in at_bound),
            rank=rank,
            cond=cond,
            cond_unscaled=cond_raw,
            singular_values=s,
            unidentified=unidentified,
            sigma=float(np.sqrt(sigma2)) if np.isfinite(sigma2) else np.nan,
            dof=dof,
            cov=cov,
            stderr=stderr,
            corr=corr,
            warnings=tuple(warns),
        )

    def fit(
        self,
        x,
        y,
        *,
        p0=None,
        weights=None,
        budget_ms: float = 5.0,
        trace: bool = False,
        max_steps: int | None = None,
        bounds: Bounds | None = None,
        method: str = "lm",
        lr: float | None = None,
        prior=None,
    ) -> FitResult:
        """Minimise Σ (w (f(x; θ) − y))² from `p0` (default: all ones) within `budget_ms`.

        `p0` may be 2-D, one start per row: each start is fitted in turn, with an equal share of
        the budget that is left when it begins, and the lowest loss is kept (`start_losses` and
        `start_params` report every start). With many starts and a small budget the last starts
        may get no time at all: their loss is NaN.

        `bounds={name: (lo, hi)}` (None = unbounded on that side) keeps every iterate inside the
        box: a parameter on a bound is held there while its gradient points out of the box, and
        every start is first moved into the box. Use it instead of clipping inside the
        expression, where the clipped region has zero gradient and a parameter that lands there
        cannot come back. `lo == hi` fixes a parameter. Bounding a linear parameter turns
        variable projection off.

        `trace=True` also returns θ at step 0 (the start) and after every accepted update;
        `max_steps` stops after that many accepted updates (status "max_steps"). With several
        starts, the status, steps and trace are the best start's.

        `method="adam"` runs Adam (exact gradients, bias-corrected moments, β = 0.9 / 0.999,
        ε = 1e-8) on every parameter instead of Levenberg–Marquardt with variable projection;
        `lr` is its learning rate (default 1e-3). Every Adam update counts as a step. It is far
        slower to converge than LM on least squares; it is there for comparison and for losses
        where a first-order method is wanted.

        `prior=(mean, cov)` adds a Gaussian prior N(mean, cov) on the parameters (in `params`
        order): the fit minimises Σ (w (f − y))² + (θ − mean)ᵀ cov⁻¹ (θ − mean), the MAP estimate
        when `weights` are 1/σ. `loss` then includes the prior term. Variable projection is
        turned off. See `empirical_bayes` for estimating the prior from many curves."""
        first, more = _starts(p0)
        lower, upper = _bounds(self.params, bounds) if bounds else (None, None)
        raw = self._core.fit(
            *_args(self.variables, x, y, weights, first),
            float(budget_ms),
            trace,
            max_steps,
            more,
            lower,
            upper,
            method,
            lr,
            None if prior is None else _prior(len(self.params), prior),
        )
        return _result(raw)

    def profile(
        self,
        x,
        y,
        fix: Mapping[str, Sequence[float]],
        *,
        p0=None,
        weights=None,
        budget_ms: float = 5.0,
        threads: int | None = None,
        **fit_kwargs,
    ) -> ProfileResult:
        """Fit with the parameters named in `fix` held at every point of their grid.

        `fix` maps each fixed parameter to its grid values; the grid is their outer product, in
        the order given. Every point is fitted from `p0` (in `params` order; the fixed entries
        are ignored) within `budget_ms`, on a `Pool` of `threads`. Further keyword arguments go
        to `Pool.fit_many` for every point (entries of a `bounds` mapping for fixed parameters
        are dropped). The fixed parameters are passed to one compiled model as data, so the
        whole grid needs a single compile. A profile log-likelihood under Gaussian noise of
        variance s² is −n·loss / (2 s²)."""
        if self._expr is None:
            raise ValueError("profile needs a Model made by symbfitrs.compile")
        fixed = list(fix)
        unknown = [n for n in fixed if n not in self.params]
        if unknown or not fixed:
            raise ValueError(f"fix must name parameters of the model; unknown: {unknown}")
        free = [n for n in self.params if n not in fixed]
        if not free:
            raise ValueError("fix leaves no parameter to fit; use predict to evaluate the model")
        model = compile(self._expr, [*self.variables, *fixed], free)
        grids = [np.asarray(fix[n], dtype=np.float64).ravel() for n in fixed]
        shape = tuple(len(g) for g in grids)
        cols = [np.asarray(c, dtype=np.float64) for c in _columns(x, self.variables)]
        m = np.asarray(y).size
        start = None
        if p0 is not None:
            a = np.asarray(p0, dtype=np.float64)
            start = a[..., [self.params.index(n) for n in free]]
        if fit_kwargs.get("bounds"):
            fit_kwargs["bounds"] = {k: v for k, v in fit_kwargs["bounds"].items() if k not in fixed}
        points = list(np.ndindex(*shape))
        jobs = []
        for idx in points:
            data = cols + [np.full(m, g[i]) for g, i in zip(grids, idx, strict=True)]
            jobs.append((model, data, y, start, weights))
        res = Pool(threads).fit_many(
            jobs,
            variables=[*self.variables, *fixed],
            budget_ms=budget_ms,
            progress=False,
            **fit_kwargs,
        )
        loss = np.full(shape, np.nan)
        params = np.full((*shape, len(self.params)), np.nan)
        status = np.empty(shape, dtype=object)
        for idx, r in zip(points, res, strict=True):
            status[idx] = r.status
            if not r.params.size:
                continue
            loss[idx] = r.loss
            for n in free:
                params[(*idx, self.params.index(n))] = r[n]
            for n, g, i in zip(fixed, grids, idx, strict=True):
                params[(*idx, self.params.index(n))] = g[i]
        return ProfileResult(tuple(fixed), tuple(grids), loss, params, status, tuple(self.params))

    def __repr__(self) -> str:
        return f"Model(params={self.params}, variables={self.variables}, linear={self.linear})"


def compile(  # noqa: A001 (the natural name for the API)
    expr: str, variables: Sequence[str] = ("x",), params: Sequence[str] | None = None
) -> Model:
    """Parse `expr`. Names in `variables` are data; every other name is a parameter, in order
    of first appearance unless `params` gives the order. Supports + - * / ^ (or **), exp, log,
    sqrt, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, atan2, abs, sign, erf, erfc, max,
    min, pow, wrap (angle to [−π, π] via atan2(sin x, cos x), NumPy-compatible), step (1 for x ≥ 0),
    expwerfc(a, b) = exp(a)·erfc(b) and pi. Raises ValueError on a malformed expression."""
    core = _core.compile(expr, list(variables), None if params is None else list(params))
    return Model(core, expr)


class Pool:
    """Fits many (model, data) jobs on `threads` threads (default: all cores)."""

    def __init__(self, threads: int | None = None) -> None:
        self.threads = threads or os.cpu_count() or 1

    def fit_many(
        self,
        jobs: Iterable[tuple],
        *,
        variables: Sequence[str] = ("x",),
        budget_ms: float = 5.0,
        progress: bool = True,
        trace: bool = False,
        max_steps: int | None = None,
        bounds: Bounds | None = None,
        method: str = "lm",
        lr: float | None = None,
        prior=None,
    ) -> list[FitResult]:
        """Each job is (model, x, y), (model, x, y, p0) or (model, x, y, p0, weights), where
        model is a compiled Model or an expression over `variables`. Results come back in job
        order; a job that cannot run gets status "error" instead of stopping the batch. Each
        job's budget starts when a thread picks it up. Repeated expressions are compiled once.
        A 2-D `p0` gives that job several starts, as in `Model.fit`. `trace`, `max_steps` and
        `bounds` apply to every job; each job uses the entries of `bounds` that name its model's
        parameters, so one mapping serves a batch of different expressions. A name in `bounds`
        that is a parameter of no job's model raises ValueError when every model can be read
        (it is most likely a typo).
        `method` and `lr` choose the solver for every job, as in `Model.fit`. `prior=(mean, cov)`
        applies one Gaussian prior to every job (whose models must all have its p parameters)."""
        variables = list(variables)
        raw, errors = [], {}
        params_of: dict[tuple, list[str]] = {}
        seen: set[str] = set()  # parameter names of the jobs whose model could be read
        unreadable = False  # an unreadable model leaves its bounds names unknown
        for i, job in enumerate(jobs):
            model_read = False
            try:
                model, x, y, *rest = job
                if isinstance(model, Model):
                    src, names, params = model._core, model.variables, model.params
                elif isinstance(model, str):
                    src, names, params = model, variables, None
                    if bounds:  # bounds are by name, so the expression's parameters are needed here
                        key = (model, tuple(variables))
                        if key not in params_of:
                            params_of[key] = compile(model, variables).params
                        params = params_of[key]
                else:
                    raise TypeError("a fit job needs a compiled Model or an expression string")
                if bounds:
                    seen.update(params)  # before the rest of the job is validated
                model_read = True
                if len(rest) > 2:
                    raise ValueError("a fit job accepts at most five items")
                p0, weights = (*rest, None, None)[:2]
                lower, upper = (None, None)
                if bounds:
                    lower, upper = _bounds(params, bounds, strict=False)
                first, more = _starts(p0)
                pr = None
                if prior is not None:
                    n_params = len(params) if params is not None else len(prior[0])
                    pr = _prior(n_params, prior)
                raw.append(
                    (src, names, *_args(names, x, y, weights, first), more, (lower, upper, pr))
                )
            except (TypeError, ValueError, OverflowError) as e:
                if not model_read:
                    unreadable = True
                errors[i] = str(e)
                raw.append(("", variables, [], b"", None, None, [], (None, None, None)))
        # A malformed job must not abort the batch; without all its parameters a bound name
        # cannot be judged a typo. With readable models, typos in bounds are still reported.
        if bounds and not unreadable and seen and (unused := [n for n in bounds if n not in seen]):
            raise ValueError(f"bounds for parameters that no job's model has: {unused}")
        bar = None
        if progress:
            from tqdm.auto import tqdm

            bar = tqdm(total=len(raw), unit="fit")
        try:
            out = _core.fit_many(
                raw,
                float(budget_ms),
                self.threads,
                bar.update if bar else None,
                trace,
                max_steps,
                method,
                lr,
            )
        finally:
            if bar is not None:
                bar.close()
        return [
            _result(ok)
            if ok is not None and i not in errors
            else FitResult((), np.array([]), float("nan"), "error", errors.get(i, err))
            for i, (ok, err) in enumerate(out)
        ]


@dataclass(frozen=True)
class EmpiricalBayesResult:
    """A population prior N(`mean`, `cov`) estimated from many curves, and each curve's fit.

    `fits` are the MAP fits under the final prior (their `loss` includes the prior term);
    `independent` are the first, unregularised fits. `sigma` is each curve's noise level
    (estimated from its independent fit unless weights were given), `posterior_cov` the Laplace
    posterior covariance at each curve's MAP fit, `history` the (mean, cov) after each EM
    iteration and `converged` whether the prior stopped changing within `tol`. Curves whose
    independent fit failed are left out of the estimate (`used` marks the ones kept); they still
    get a MAP fit. Any fit with a finite estimate gets local curvature, whatever its status
    ("deadline", "stalled", ...); `posterior_cov` is NaN when the final fit has no finite
    parameters/loss or a non-finite Jacobian/curvature. Inside EM, unusable curvature falls back
    to the current prior covariance so the prior update stays finite."""

    names: tuple[str, ...]
    mean: np.ndarray
    cov: np.ndarray
    fits: list[FitResult]
    independent: list[FitResult]
    sigma: np.ndarray
    posterior_cov: np.ndarray
    used: np.ndarray
    iterations: int
    converged: bool
    history: list[tuple[np.ndarray, np.ndarray]] = field(repr=False)

    @property
    def params(self) -> np.ndarray:
        """MAP parameters, one row per curve (NaN for a curve whose fit failed)."""
        p = len(self.names)
        return np.array([f.params if f.params.shape == (p,) else np.full(p, np.nan)
                         for f in self.fits])  # fmt: skip


def empirical_bayes(
    model,
    curves: Sequence[tuple],
    *,
    variables: Sequence[str] = ("x",),
    p0=None,
    budget_ms: float = 20.0,
    threads: int | None = None,
    max_iter: int = 20,
    tol: float = 1e-4,
    ridge: float = 1e-9,
    progress: bool = False,
    init: str = "independent",
) -> EmpiricalBayesResult:
    """Fit one model to many curves with a shared Gaussian prior estimated from the curves
    themselves (empirical Bayes; Laplace-approximation EM).

    `curves` holds (x, y) or (x, y, weights) per curve, with weights 1/σ if the noise is known.
    Steps:

    1. every curve is fitted on its own (from `p0`, default all ones); without weights its noise
       is estimated as σ² = SSE / (m − p) and the curve is weighted by 1/σ from then on;
    2. the prior starts at the median of the independent estimates, with a diagonal covariance
       from their median absolute deviations (robust to the curves whose fits wander off);
    3. EM: every curve is refitted to its MAP estimate under the prior (E step, from both its
       previous estimate and the prior mean, keeping the better),
       with Laplace posterior covariance C_i = (J_iᵀ W_i J_i + cov⁻¹)⁻¹; then
       mean = avg θ_i and cov = avg[(θ_i − mean)(θ_i − mean)ᵀ + C_i] (M step), plus
       `ridge` · trace(cov)/p on the diagonal to keep it positive definite;
    4. stop when mean and cov change by less than `tol` (relative) or after `max_iter` rounds.

    `init="pooled"` starts instead from one fit to all curves' data together: every MAP refit
    starts from it, and (without weights) each curve's noise is its mean squared residual under
    it. Better when single curves are so short that most independent fits are degenerate (a
    spike through a few points), which would anchor the prior and make σ far too small. It
    over-shrinks curves that are well determined on their own, since the pooled residuals
    include the real differences between curves (`bench/eb.py` measures both).

    The prior is Gaussian, so write positive or sign-symmetric parameters (a width that enters
    squared, a rate that must stay positive) on a log scale, e.g. `exp(-((x - mu)*exp(-lw))^2)`:
    with `w` itself, fits that land on `w` and `-w` pull the prior's width towards zero.

    Every fit gets `budget_ms` and runs on a `Pool(threads)`. Shrinkage helps most when single
    curves are noisy or barely identify their parameters; with plenty of clean data the prior is
    broad and the MAP fits match the independent ones."""
    if not isinstance(model, Model):
        model = compile(model, variables)
    p = len(model.params)
    pool = Pool(threads)
    xs, ys, ws = [], [], []
    for c in curves:
        x, y, *rest = c
        xs.append(x)
        ys.append(np.asarray(y, dtype=float))
        ws.append(None if not rest or rest[0] is None else np.asarray(rest[0], dtype=float))
    n = len(ys)
    if n < 2:
        raise ValueError("empirical Bayes needs at least two curves")
    start = np.ones(p) if p0 is None else np.asarray(p0, dtype=float)

    def fit_all(theta, weights, prior):
        jobs = [(model, xs[i], ys[i], theta[i], weights[i]) for i in range(n)]
        return pool.fit_many(jobs, budget_ms=budget_ms, progress=progress, prior=prior)

    def has_estimate(result):
        return (
            result.params.shape == (p,)
            and np.all(np.isfinite(result.params))
            and np.isfinite(result.loss)
        )

    independent = fit_all([start] * n, ws, None)
    sigma = np.ones(n)
    for i, r in enumerate(independent):
        if ws[i] is None:
            dof = max(ys[i].size - p, 1)
            sse = r.loss * ys[i].size  # loss is the mean of the squared residuals
            sigma[i] = np.sqrt(sse / dof) if np.isfinite(sse) and sse > 0 else 1.0
    weights = [
        ws[i] if ws[i] is not None else np.full(ys[i].size, 1.0 / max(sigma[i], 1e-300))
        for i in range(n)
    ]
    used = np.array([has_estimate(r) for r in independent])
    if used.sum() < 2:
        raise ValueError("fewer than two curves could be fitted on their own")
    theta = np.array([r.params if used[i] else start for i, r in enumerate(independent)])

    def regularise(cov):
        """Symmetric with eigenvalues at least ridge · trace/p; None if not finite."""
        cov = 0.5 * (cov + cov.T)
        if not np.all(np.isfinite(cov)):
            return None
        vals, vecs = np.linalg.eigh(cov)
        floor = ridge * max(np.trace(cov) / p, 1e-300)
        return (vecs * np.maximum(vals, floor)) @ vecs.T + floor * np.eye(p)

    if init == "pooled":
        # one fit to every curve's (weighted) data: the population's typical shape, even when
        # single curves are too short to fit; every MAP refit then starts from it
        xs_all = _stack_columns([_columns(x, model.variables) for x in xs])
        r = model.fit(xs_all, np.concatenate(ys), p0=start, weights=np.concatenate(weights),
                      budget_ms=budget_ms * 10)  # fmt: skip
        if np.all(np.isfinite(r.params)):
            theta[:] = r.params
            for i in range(n):  # noise from the pooled fit, which cannot overfit one short curve
                if ws[i] is None:
                    res = model.predict(xs[i], r.params) - ys[i]
                    s2 = float(np.mean(res * res)) if np.all(np.isfinite(res)) else np.nan
                    if np.isfinite(s2) and s2 > 0:
                        sigma[i] = np.sqrt(s2)
                        weights[i] = np.full(ys[i].size, 1.0 / sigma[i])
        mean = theta[0].copy()
        spread = np.array([f.params for f, u in zip(independent, used, strict=True) if u])
    elif init == "independent":
        # robust start (median, MAD): a few independent fits that wander off would otherwise
        # make the first prior so broad that EM needs many rounds to tighten it
        mean = np.median(theta[used], axis=0)
        spread = theta[used]
    else:
        raise ValueError(f"init must be 'independent' or 'pooled', not {init!r}")
    mad = 1.4826 * np.median(np.abs(spread - mean), axis=0)
    cov = regularise(np.diag(np.maximum(mad, 1e-12 * np.maximum(np.abs(mean), 1.0)) ** 2))
    if cov is None:
        raise ValueError("the curves' fits are not finite enough to start a prior from")

    def prior_precision(mean, cov):
        # the same factor the MAP fits get from _prior: Lᵀ L = cov⁻¹, no explicit inv(cov)
        _, flat = _prior(p, (mean, cov))
        factor = np.asarray(flat).reshape(p, p)
        return factor.T @ factor

    def posterior_cov(i, params, cov, prec, fallback):
        with np.errstate(all="ignore"):
            jac = model.jacobian(xs[i], params) * weights[i][:, None]
            if np.all(np.isfinite(jac)):
                with contextlib.suppress(np.linalg.LinAlgError):
                    c = np.linalg.solve(jac.T @ jac + prec, np.eye(p))
                    if np.all(np.isfinite(c)):
                        return c
        return fallback  # the prior inside EM; NaN in the reported result

    history, converged = [], False
    post = np.full((n, p, p), np.nan)
    iterations = 0
    for _ in range(max_iter):
        iterations += 1
        # two starts per curve, its previous estimate and the prior mean, the lower MAP objective
        # kept: a curve stuck on a flat, far-off region (an overflowed width) comes back
        fits = fit_all([np.vstack([t, mean]) for t in theta], weights, (mean, cov))
        prec = prior_precision(mean, cov)
        for i, r in enumerate(fits):
            if has_estimate(r):
                theta[i] = r.params  # otherwise the curve keeps its previous estimate
            if used[i]:
                post[i] = posterior_cov(i, theta[i], cov, prec, cov)
        ok = used & np.all(np.isfinite(theta), axis=1) & np.all(np.isfinite(post), axis=(1, 2))
        if ok.sum() < 2:
            break  # nothing left to estimate the prior from: keep the last one
        new_mean = theta[ok].mean(axis=0)
        d = theta[ok] - new_mean
        new_cov = regularise((d.T @ d + post[ok].sum(axis=0)) / ok.sum())
        if new_cov is None:
            break  # an overflowed update: keep the last finite prior (converged stays False)
        dm = np.linalg.norm(new_mean - mean) / max(np.linalg.norm(mean), 1e-300)
        dc = np.linalg.norm(new_cov - cov) / max(np.linalg.norm(cov), 1e-300)
        mean, cov = new_mean, new_cov
        history.append((mean.copy(), cov.copy()))
        if dm < tol and dc < tol:
            converged = True
            break
    fits = fit_all(theta, weights, (mean, cov))  # final MAP fits under the final prior
    prec = prior_precision(mean, cov)
    for i, r in enumerate(fits):
        post[i] = posterior_cov(i, r.params, cov, prec, np.nan) if has_estimate(r) else np.nan
    return EmpiricalBayesResult(
        tuple(model.params), mean, cov, fits, independent, sigma, post, used, iterations, converged,
        history,
    )  # fmt: skip
