"""Fast nonlinear least-squares fitting of symbolic expressions on millisecond CPU budgets.

model = symbfitrs.compile("a*exp(-b*x) + c")
result = model.fit(x, y, budget_ms=5)

results = symbfitrs.Pool(threads=8).fit_many([(expr, x, y), ...], budget_ms=5)
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version

import numpy as np

from . import _core
from .diagnose import Diagnostics, diagnose
from .diagnose import parse_bounds as _bounds
from .profile import ProfileResult, profile

__all__ = ["Diagnostics", "FitResult", "Model", "Pool", "ProfileResult", "compile"]
__version__ = version("symbfitrs")


@dataclass(frozen=True)
class FitResult:
    """Best parameters found and how the fit ended.

    `status` is "converged", "stalled" (no further progress), "deadline" (budget spent; `params`
    is the best so far), "max_steps" (stopped after `max_steps` accepted steps), "failure" or
    "error" (the job could not run; see `message`). With `trace=True`, `trace` holds the start
    and every accepted iterate, one row per step in `names` order.
    """

    names: tuple[str, ...]
    params: np.ndarray
    loss: float  # mean squared (weighted) residual at params
    status: str
    message: str = ""
    nfev: int = 0
    time_ms: float = 0.0
    steps: int = 0
    n_nonfinite: int = 0
    # (history, trace, starts) as Rust returned them, or None when all three are: one field
    # keeps the frozen dataclass as cheap to build as before. starts None means one start.
    _extra: tuple | None = field(default=None, repr=False)

    @property
    def trace(self) -> np.ndarray | None:
        rows = self._extra and self._extra[1]
        return None if rows is None else np.asarray(rows, dtype=float).reshape(-1, len(self.names))

    @property
    def start_losses(self) -> np.ndarray:
        starts = self._extra and self._extra[2]
        return np.asarray([self.loss] if starts is None else starts[0], dtype=float)

    @property
    def start_params(self) -> np.ndarray:
        starts = self._extra and self._extra[2]
        rows = [self.params] if starts is None else starts[1]
        return np.asarray(rows, dtype=float).reshape(-1, len(self.names))

    @property
    def history_ms(self) -> np.ndarray:
        history = self._extra and self._extra[0]
        return np.asarray(history[0] if history else [])

    @property
    def history_loss(self) -> np.ndarray:
        history = self._extra and self._extra[0]
        return np.asarray(history[1] if history else [])

    @property
    def converged(self) -> bool:
        return self.status == "converged"

    @property
    def success(self) -> bool:
        return self.status in ("converged", "stalled") and bool(np.isfinite(self.loss))

    def __getitem__(self, name: str) -> float:
        return float(self.params[self.names.index(name)])

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.params.tolist(), strict=True))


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


def _args(variables, x, y, weights, p0):
    yb = _bytes(y, None, "y")
    m = len(yb) // 8
    xs = [_bytes(c, m, f"x[{v!r}]") for v, c in zip(variables, _columns(x, variables), strict=True)]
    w = None if weights is None else _bytes(weights, m, "weights")
    return xs, yb, w, _starts(p0)


def _starts(p0) -> list[float] | list[list[float]] | None:
    """One start as a flat list, several as a list of rows."""
    if p0 is None:
        return None
    if getattr(p0, "ndim", 1) == 1:
        try:  # one start, the common case: no array round trip
            return [float(v) for v in p0]
        except TypeError:  # nested lists: several starts
            pass
    a = np.asarray(p0, dtype=np.float64)
    if a.ndim not in (1, 2):
        raise ValueError("p0 must be 1-D (one start) or 2-D (one start per row)")
    return a.tolist()


def _max_steps(k):
    if k is not None and (int(k) != k or k < 0):
        raise ValueError("max_steps must be a non-negative integer")
    return None if k is None else int(k)


def _prior(prior):
    """(mean, cov) as a mean list and a row-major covariance list; Rust checks the shapes."""
    if prior is None:
        return None
    mean, cov = prior
    return [float(v) for v in np.ravel(mean)], [float(v) for v in np.ravel(cov)]


def _result(raw) -> FitResult:
    names, params, loss, status, message, (nfev, ms, steps, nonfinite, history, trace, st) = raw
    extra = None if history is None and trace is None and st is None else (history, trace, st)
    stats = nfev, ms, steps, nonfinite, extra
    return FitResult(tuple(names), np.asarray(params), loss, status, message, *stats)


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

    def fit(  # noqa: PLR0913
        self,
        x,
        y,
        *,
        p0=None,
        weights=None,
        budget_ms: float = 5.0,
        bounds=None,
        trace: bool = False,
        max_steps: int | None = None,
        prior=None,
    ) -> FitResult:
        """Minimise Σ (w (f(x; θ) − y))² from `p0` (default: all ones) within `budget_ms`.

        `bounds={name: (lo, hi)}` keeps every parameter inside its box; None leaves a side
        unbounded, and lo == hi fixes a parameter.
        `prior=(mean, cov)` adds a Gaussian prior: the fit minimises Σ (w r)² + (θ − mean)ᵀ cov⁻¹
        (θ − mean), `loss` includes the prior term, and variable projection is off.
        A 2-D `p0` fits each row in turn with an equal share of the budget left; the lowest loss
        wins and `start_losses` / `start_params` report every start.
        `trace=True` returns the start and every accepted iterate in
        `FitResult.trace`; `max_steps=k` stops after k accepted steps with status "max_steps".
        """
        lower, upper = (None, None) if bounds is None else _bounds(self.params, bounds)
        data = _args(self.variables, x, y, weights, p0)
        steps = _max_steps(max_steps)
        raw = data, float(budget_ms), False, lower, upper, trace, steps, _prior(prior)
        return _result(self._core.fit(*raw))

    def fit_with_history(  # noqa: PLR0913
        self, x, y, *, p0=None, weights=None, budget_ms: float = 5.0, bounds=None
    ) -> FitResult:
        """Fit, record elapsed times and strictly improving losses, and allow `bounds`."""
        lower, upper = (None, None) if bounds is None else _bounds(self.params, bounds)
        data = _args(self.variables, x, y, weights, p0)
        return _result(self._core.fit(data, float(budget_ms), True, lower, upper))

    def _evaluate(self, x, params, jacobian):
        cols = [_bytes(c, None, "x") for c in _columns(x, self.variables)]
        values = self._core.evaluate(cols, list(map(float, params)), jacobian)
        return np.asarray(values).reshape(len(values), len(cols[0]) // 8 if cols else 1)

    def predict(self, x, params) -> np.ndarray:
        """Evaluate the model at the supplied parameters."""
        return self._evaluate(x, params, False)[0]

    def jacobian(self, x, params) -> np.ndarray:
        """Return one observation per row and one parameter per column."""
        return self._evaluate(x, params, True).T

    def diagnose(  # noqa: PLR0913
        self,
        x,
        y,
        result,
        *,
        weights=None,
        bounds=None,
        cond_warn: float = 1e8,
        corr_warn: float = 0.999,
    ) -> Diagnostics:
        """How well the data determine the parameters of a fit: rank, conditioning,
        non-identifiable combinations, covariance and standard errors (see `Diagnostics`)."""
        return diagnose(
            self,
            x,
            y,
            result,
            weights=weights,
            bounds=bounds,
            cond_warn=cond_warn,
            corr_warn=corr_warn,
        )

    # fmt: off
    def profile(  # noqa: PLR0913
        self, x, y, fix, *, p0=None, weights=None, bounds=None, budget_ms: float = 5.0,
        threads: int | None = None,
    ) -> ProfileResult:
        """The best fit at every point of a grid of fixed parameters (see `ProfileResult`)."""
        return profile(self, x, y, fix, p0=p0, weights=weights, bounds=bounds,
                       budget_ms=budget_ms, threads=threads)
    # fmt: on

    def __repr__(self) -> str:
        return f"Model(params={self.params}, variables={self.variables}, linear={self.linear})"


def compile(  # noqa: A001 (the natural name for the API)
    expr: str, variables: Sequence[str] = ("x",), params: Sequence[str] | None = None
) -> Model:
    """Parse `expr`. Names in `variables` are data; every other name is a parameter, in order
    of first appearance unless `params` gives the order. Supports + - * / ^ (or **), exp, log,
    sqrt, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, abs, sign, erf, erfc, max, min, pow
    and pi. Raises ValueError on a malformed expression."""
    core = _core.compile(expr, list(variables), None if params is None else list(params))
    return Model(core, expr)


class Pool:
    """Fits many (expression, data) jobs on `threads` threads (default: all cores)."""

    def __init__(self, threads: int | None = None) -> None:
        self.threads = threads or os.cpu_count() or 1

    def fit_many(  # noqa: PLR0913
        self,
        jobs: Iterable[tuple],
        *,
        variables: Sequence[str] = ("x",),
        budget_ms: float = 5.0,
        progress: bool = True,
        record_history: bool = False,
        bounds=None,
        trace: bool = False,
        max_steps: int | None = None,
        prior=None,
    ) -> list[FitResult]:
        """Jobs are (expr_or_model, x, y[, p0[, weights]]). Results come back in job order; a job
        that cannot run gets status "error" instead of stopping the batch. Each job's budget
        starts when a thread picks it up. Repeated expressions are compiled once.

        `bounds={name: (lo, hi)}` applies to every job whose parameters include `name`; a name
        that matches no job raises ValueError.
        """
        variables = list(variables)
        bounds = None if bounds is None else dict(bounds)
        seen, raw, errors, params_cache = set(), [], {}, {}
        for i, (expr, x, y, *rest) in enumerate(jobs):
            try:
                if isinstance(expr, Model):
                    model, names, params = expr._core, expr.variables, expr.params
                    expr = ""
                else:
                    model, names = None, variables
                    if bounds is None:
                        params = []
                    else:
                        key = (expr, tuple(names))
                        if key not in params_cache:
                            params_cache[key] = _core.compile(expr, names, None).params
                        params = params_cache[key]
                job_bounds = None
                if bounds is not None:
                    seen.update(params)
                    relevant = {k: v for k, v in bounds.items() if k in params}
                    if relevant:
                        job_bounds = _bounds(params, relevant)
                start = rest[0] if rest else None
                weights = rest[1] if len(rest) > 1 else None
                raw.append((model, expr, names, _args(names, x, y, weights, start), job_bounds))
            except (ValueError, TypeError) as e:  # e.g. a 2-D p0: only this job fails
                errors[i] = str(e)
                raw.append((None, "", [], ([], b"", None, None), None))
        if bounds is not None:
            missing = sorted(set(bounds) - seen)
            if missing:
                raise ValueError(f"no job has parameter {missing[0]!r}")
        bar = None
        if progress:
            from tqdm.auto import tqdm

            bar = tqdm(total=len(raw), unit="fit")
        try:
            options = (
                float(budget_ms),
                record_history,
                bool(trace),
                _max_steps(max_steps),
                _prior(prior),
            )
            out = _core.fit_many(raw, options, self.threads, bar.update if bar else None)
        finally:
            if bar is not None:
                bar.close()
        return [
            _result(ok)
            if ok is not None and i not in errors
            else FitResult(
                (),
                np.array([]),
                float("nan"),
                "error",
                errors.get(i, err),
                _extra=(None, None, ([], [])),
            )
            for i, (ok, err) in enumerate(out)
        ]
