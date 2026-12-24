"""Fast nonlinear least-squares fitting of symbolic expressions on millisecond CPU budgets.

model = symbfitrs.compile("a*exp(-b*x) + c")
result = model.fit(x, y, budget_ms=5)

results = symbfitrs.Pool(threads=8).fit_many([(expr, x, y), ...], budget_ms=5)"""

from __future__ import annotations

import functools
import os
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version

import numpy as np

from . import _core
from .diagnose import Diagnostics, diagnose
from .diagnose import parse_bounds as _bounds
from .profile import ProfileResult, profile

__all__ = ["BoundsReport", "Diagnostics", "FitResult", "Model", "Pool", "ProfileResult", "compile"]
__version__ = version("symbfitrs")
_STACK_SIZE = threading.Lock()  # one setting for the whole process


@dataclass(frozen=True)
class FitResult:
    """Best parameters found and how the fit ended.

    `status` is "converged", "stalled" (no further progress), "deadline", "max_iterations" or
    "max_nfev" (that limit spent; `params` is the best so far), "failure" or "error" (see
    `message`). When converged, `reason` names the stopping criterion ("ftol", "xtol", "gtol",
    "exact" or "linear"); empty otherwise. With `trace=True`, `trace` holds the winning start's
    initial point and every accepted iterate, one row per step in `names` order.

    With a 2-D `p0`, `nfev`, `n_nonfinite` and `time_ms` cover every start, while `steps`,
    `status`, `message`, `reason`, `history_*` and `trace` describe the start that won (its
    `history_*` times are local to that start); `start_losses` / `start_params` report each.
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
    reason: str = ""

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
        return np.array(rows, dtype=float, ndmin=2)  # an error result has one empty row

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
        """True when a stopping test was met and the loss is finite, as in SciPy.

        It does not promise the best answer: compare ``loss`` with your application’s
        tolerance. A ``stalled`` fit is not a success, but ``params`` still holds the
        best values found.
        """
        return self.converged and bool(np.isfinite(self.loss))

    def __getitem__(self, name: str) -> float:
        return float(self.params[self.names.index(name)])

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.params.tolist(), strict=True))


@dataclass(frozen=True)
class BoundsReport:
    feasible: bool
    worst_index: int | None
    worst_value: float | None
    worst_violation: float
    n_nonfinite: int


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
    # One start is the common case: convert it as before multi-start. A list skips the ndim
    # lookup; a nested list fails float() and goes to _starts.
    if p0 is not None and (type(p0) is list or getattr(p0, "ndim", 1) == 1):
        try:
            return xs, yb, w, [float(v) for v in p0]
        except TypeError:
            pass
    return xs, yb, w, None if p0 is None else _starts(p0)


def _starts(p0) -> list[float] | list[list[float]]:
    """Several starts (or an array start) as nested or flat lists; `_args` handles None."""
    a = np.asarray(p0, dtype=np.float64)
    if a.ndim not in (1, 2) or not len(a):
        raise ValueError("p0 must be 1-D (one start) or 2-D (one start per row, at least one)")
    return a.tolist()


def _max_steps(k, max_iterations):
    # `max_steps` is the accepted-step cap `max_iterations` under its #183 name; it wins.
    if k is not None and (int(k) != k or k < 0):
        raise ValueError("max_steps must be a non-negative integer")
    return max_iterations if k is None else int(k)


def _transforms(params, transforms):
    # Names are checked here; the kind and the logit interval are validated by
    # the Rust side (an unknown kind or lo >= hi is a ValueError from the fit).
    out = [None] * len(params)
    for name, spec in transforms.items():
        if name not in params:
            raise ValueError(f"unknown parameter {name!r} in transforms; expected one of {params}")
        kind, lo, hi = ("log", 0.0, 0.0) if spec == "log" else spec
        out[params.index(name)] = (kind, float(lo), float(hi))
    return out


def _budget(budget_ms, max_iterations, max_nfev):
    if budget_ms is None and max_iterations is None and max_nfev is None:
        raise ValueError("budget_ms=None requires max_iterations, max_nfev or max_steps")
    if any(v is not None and (not isinstance(v, int) or v < 0) for v in (max_iterations, max_nfev)):
        raise ValueError("max_iterations and max_nfev must be non-negative ints or None")
    return (None if budget_ms is None else float(budget_ms), max_iterations, max_nfev)


def _result(raw) -> FitResult:
    # Fill __dict__ directly: the frozen __init__'s per-field object.__setattr__ cost ~0.5 µs
    # per fit, a visible share of small fits (FitResult has no __post_init__ to skip).
    names, params, loss, status, message, reason, (nfev, ms, steps, nonfinite, extra) = raw
    result = object.__new__(FitResult)
    result.__dict__.update(
        names=tuple(names),
        params=np.asarray(params),
        loss=loss,
        status=status,
        message=message,
        nfev=nfev,
        time_ms=ms,
        steps=steps,
        n_nonfinite=nonfinite,
        _extra=extra,
        reason=reason,
    )
    return result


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

    # fmt: off
    def fit(  # noqa: PLR0913
        self, x, y, *, p0=None, weights=None, budget_ms: float | None = 5.0,
        max_iterations: int | None = None, max_nfev: int | None = None, bounds=None,
        transforms=None, ftol=None, xtol=None, gtol=None, step_limit=None,
        trace: bool = False, max_steps: int | None = None
    ) -> FitResult:
        """Minimise Σ (w (f(x; θ) − y))² from `p0` (default: all ones) within `budget_ms`, or with
        no deadline when `budget_ms=None` (which then requires `max_iterations`, `max_nfev` or
        `max_steps`). `nfev` counts the initial evaluation and every rejected or non-finite
        trial; `steps` counts only accepted updates (linear route: none). `bounds={name: (lo, hi)}`
        keeps params in their box (None side free, lo==hi fixes). `ftol`/`xtol`/`gtol` override the
        stopping tolerances (finite and non-negative; see `FitResult.reason`).
        `transforms={name: "log"}` optimises z = log θ (so θ > 0) and `("logit", lo, hi)` optimises
        z = logit θ on (lo, hi): starts and results stay in physical units, a start outside the
        domain is a ValueError, bounds are mapped into the optimised space (a log bound at or
        below zero is unreachable, logit bounds are the interval itself), and transforming a
        linear parameter disables variable projection for that fit (full LM instead).
        `step_limit=r` (finite, > 0) caps every LM step at |Δθᵢ| ≤ r(1 + |θᵢ|) — for a
        transformed parameter, at |Δzᵢ| ≤ r(1 + |zᵢ|) in the optimised variable z, not θ —
        with the predicted reduction computed for the clipped step; while set, variable
        projection is off so linear parameters are capped too. Logit coordinates always use
        r ≤ 1 to avoid jumping into the opposite flat tail. With `None` (default), only this
        safeguard applies. Starting-point estimation before LM is uncapped.

        A 2-D `p0` fits each row in turn with an equal share of the budget left; the lowest loss
        wins and `start_losses` / `start_params` report every start. `nfev`, `n_nonfinite` and
        `time_ms` cover all of them, while `steps`, `status`, `message`, `reason`, `history_*` and
        `trace` describe the winning start (see `FitResult`).
        `trace=True` returns that start's initial point and every accepted iterate in
        `FitResult.trace`. `max_steps=k` stops a start after k accepted steps with status
        "max_iterations": the same accepted-step cap as `max_iterations`, applied per start, and
        when both are given `max_steps` is the one that applies."""
        lower, upper = (None, None) if bounds is None else _bounds(self.params, bounds)
        xf = None if transforms is None else _transforms(self.params, transforms)
        data = _args(self.variables, x, y, weights, p0)
        if (budget_ms is not None and max_iterations is None and max_nfev is None
                and step_limit is None and not trace and max_steps is None):
            # the plain call: identical to a fit without trace/max_steps
            return _result(self._core.fit(data, float(budget_ms), False, lower, upper, xf, ftol, xtol, gtol))
        max_iterations = _max_steps(max_steps, max_iterations)
        budget_ms, max_iterations, max_nfev = _budget(budget_ms, max_iterations, max_nfev)
        return _result(self._core.fit(data, budget_ms, False, lower, upper, xf, ftol, xtol, gtol, max_iterations, max_nfev, step_limit, trace))

    def fit_with_history(  # noqa: PLR0913
        self, x, y, *, p0=None, weights=None, budget_ms: float | None = 5.0,
        max_iterations: int | None = None, max_nfev: int | None = None, bounds=None,
        transforms=None, ftol=None, xtol=None, gtol=None, step_limit=None
    ) -> FitResult:
        """Fit, record elapsed times and strictly improving losses, and allow `bounds`/`transforms`,
        work limits, tolerances and `step_limit` as in `fit`."""
        lower, upper = (None, None) if bounds is None else _bounds(self.params, bounds)
        xf = None if transforms is None else _transforms(self.params, transforms)
        data = _args(self.variables, x, y, weights, p0)
        if budget_ms is not None and max_iterations is None and max_nfev is None and step_limit is None:
            return _result(self._core.fit(data, float(budget_ms), True, lower, upper, xf, ftol, xtol, gtol))
        budget_ms, max_iterations, max_nfev = _budget(budget_ms, max_iterations, max_nfev)
        return _result(self._core.fit(data, budget_ms, True, lower, upper, xf, ftol, xtol, gtol, max_iterations, max_nfev, step_limit))
    # fmt: on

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

    def rescore(self, x, y, candidates, *, weights=None) -> list[tuple[float, float]]:
        """(float64, float32) loss per candidate, in candidate order. The expression runs in
        float32; scoring (targets, weights, sum) stays float64, and overflow is non-finite."""
        xs, yb, w, _ = _args(self.variables, x, y, weights, None)
        return self._core.rescore((xs, yb, w, None), [list(map(float, c)) for c in candidates])

    def validate_output_bounds(self, x, params, *, lower=None, upper=None, mode="report"):
        """Check predictions at `params` on `x` against `lower`/`upper`; sampled points only. "reject" raises with report."""
        if mode not in ("report", "reject"):
            raise ValueError(f"mode must be 'report' or 'reject', got {mode!r}")
        cols = _columns(x, self.variables)
        if cols and np.asarray(cols[0]).size == 0:
            raise ValueError("grid x must have at least one point")
        values = self.predict(x, getattr(params, "params", params))
        lo = np.full(values.size, -np.inf) if lower is None else np.asarray(lower, float).ravel()
        hi = np.full(values.size, np.inf) if upper is None else np.asarray(upper, float).ravel()
        if lo.size not in (1, values.size) or hi.size not in (1, values.size):
            raise ValueError(f"lower/upper must have 1 or {values.size} values")
        if np.isnan(lo).any() or np.isnan(hi).any():
            raise ValueError("output bounds are NaN")
        if (lo > hi).any():
            raise ValueError("lower output limit exceeds upper output limit")
        viol = np.where(np.isfinite(values), np.maximum(lo - values, values - hi).clip(0), np.inf)
        i = int(np.argmax(viol))
        worst = float(viol[i])
        worst_value = float(values[i]) if worst else None
        n_nonfinite = int((~np.isfinite(values)).sum())
        report = BoundsReport(worst == 0, i if worst else None, worst_value, worst, n_nonfinite)
        if mode == "reject" and not report.feasible:
            error = ValueError(f"output bounds violated at grid index {report.worst_index}")
            error.report = report  # ty: ignore[missing-attribute]
            raise error
        return report

    # fmt: off
    def diagnose(  # noqa: PLR0913
        self, x, y, result, *, weights=None, bounds=None, cond_warn: float = 1e8,
        corr_warn: float = 0.999,
    ) -> Diagnostics:
        """How well the data determine the parameters of a fit: rank, conditioning,
        non-identifiable combinations, covariance and standard errors (see `Diagnostics`)."""
        return diagnose(self, x, y, result, weights=weights, bounds=bounds,
                        cond_warn=cond_warn, corr_warn=corr_warn)
    # fmt: on

    # fmt: off
    def profile(  # noqa: PLR0913
        self, x, y, fix, *, p0=None, weights=None, bounds=None, budget_ms: float = 5.0,
        threads: int | None = None, step_limit=None
    ) -> ProfileResult:
        """The best fit at every point of a grid of fixed parameters (see `ProfileResult`)."""
        return profile(self, x, y, fix, p0=p0, weights=weights, bounds=bounds,
                       budget_ms=budget_ms, threads=threads, step_limit=step_limit)
    # fmt: on

    def __repr__(self) -> str:
        return f"Model(params={self.params}, variables={self.variables}, linear={self.linear})"


def _deep(expr: str | Model) -> bool:
    """Whether compiling `expr`, which nests at most once per operator, could run out of stack."""
    long = isinstance(expr, str) and len(expr) > 1024
    return long and sum(map(expr.count, "+-*/^(,<>")) > 1024


def compile(  # noqa: A001 (the natural name for the API)
    expr: str, variables: Sequence[str] = ("x",), params: Sequence[str] | None = None
) -> Model:
    """Parse `expr`. Names in `variables` are data; every other name is a parameter, in order
    of first appearance unless `params` gives the order. Supports + - * / ^ (or **), exp, log,
    sqrt, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, atan2(y, x), abs, sign, erf, erfc,
    max, min, pow, mod(x, period), wrap(z), where(c, a, b), clip(x, lo, hi) and pi. `mod(x, period)`
    is the Euclidean remainder in [0, period); the period must be a positive finite constant
    (fitted periods are not supported), and the derivative with respect to x is 1 away from
    multiples of the period and undefined at them. Comparisons `< <= > >=` bind below arithmetic,
    yield 1.0 or 0.0 (NaN if either side is NaN), have zero derivative and cannot be chained.
    `wrap(z)` maps `z` into [-pi, pi); its derivative is 1 even at the jump. `where(c, a, b)`
    selects `a` when `c` is nonzero and `b` when `c` is zero, and is NaN when `c` is NaN. Both
    branches are evaluated, but only the selected value and derivative contribute (a NaN in the
    unselected branch is discarded), so a parameter used only to move the switch has zero
    derivative. `clip(x, lo, hi)` is `min(max(x, lo), hi)`. For example,
    `a*exp(-0.5*(wrap(x-c)/where(wrap(x-c) >= 0, right, left))**2)` is a peak whose width is
    `right` where `wrap(x-c) >= 0`, i.e. within half a turn above `c`, and `left` below it.
    Raises ValueError on a malformed expression."""
    args = expr, list(variables), None if params is None else list(params)
    if not _deep(expr):
        return Model(_core.compile(*args), expr)
    # Each level of nesting is a call, so give it a thread with 4 KiB of stack per character.
    from concurrent.futures import ThreadPoolExecutor

    try:
        with ThreadPoolExecutor(1) as thread:
            with _STACK_SIZE:
                before = threading.stack_size(4096 * len(expr))
                try:
                    core = thread.submit(_core.compile, *args)
                finally:
                    threading.stack_size(before)
            return Model(core.result(), expr)
    except RuntimeError as e:
        raise ValueError(f"the expression is too long: {e}") from e


class Pool:
    """Fits many (expression, data) jobs on `threads` threads (default: all cores)."""

    def __init__(self, threads: int | None = None) -> None:
        self.threads = threads or os.cpu_count() or 1

    def fit_many(  # noqa: PLR0913
        self,
        jobs: Iterable[tuple],
        *,
        variables: Sequence[str] = ("x",),
        budget_ms: float | None = 5.0,
        max_iterations: int | None = None,
        max_nfev: int | None = None,
        progress: bool = True,
        record_history: bool = False,
        bounds=None,
        ftol=None,
        xtol=None,
        gtol=None,
        step_limit=None,
        trace: bool = False,
        max_steps: int | None = None,
    ) -> list[FitResult]:
        """Jobs are (expr_or_model, x, y[, p0[, weights[, bounds]]]). Results come back in
        job order; a job that cannot run gets status "error" instead of stopping the batch.
        Each job's budget starts when a thread picks it up; `budget_ms=None` drops the deadline
        and then requires `max_iterations`, `max_nfev` or `max_steps` (counted as in
        `Model.fit`), per job.
        Repeated expressions are compiled once.

        `bounds={name: (lo, hi)}` applies to every job whose parameters include `name`; a name
        that matches no job raises ValueError. A job's own `bounds` overrides the shared `bounds`
        for each parameter it names; a name its model does not have makes that job an error.
        `ftol`, `xtol` and `gtol` set the stopping tolerances for every job (see `FitResult`);
        an invalid tolerance makes each job "error". `step_limit` applies the relative per-step
        cap of `Model.fit` to every job. A 2-D `p0` fits each row in turn, and `trace` /
        `max_steps` are passed to every job (see `Model.fit`).
        """
        variables = list(variables)
        bounds = dict(bounds or {})
        max_iterations = _max_steps(max_steps, max_iterations)
        seen, raw, errors, params_cache = set(), [], {}, {}
        ready = functools.cache(lambda expr: compile(expr, variables) if _deep(expr) else expr)
        for i, job in enumerate(jobs):
            try:
                expr, x, y, *rest = job
                start = rest[0] if rest else None
                weights = rest[1] if len(rest) > 1 else None
                own = rest[2] if len(rest) > 2 else None
                if len(rest) > 3:
                    raise ValueError(f"job has {len(rest) + 3} fields; expected at most 6")
                expr = ready(expr)
                if isinstance(expr, Model):
                    model, names, params = expr._core, expr.variables, expr.params
                    expr = ""
                else:
                    model, names = None, variables
                    if not bounds and not own:
                        params = []
                    else:
                        key = (expr, tuple(names))
                        if key not in params_cache:
                            params_cache[key] = _core.compile(expr, names, None).params
                        params = params_cache[key]
                job_bounds = None
                if bounds or own:
                    seen.update(params)
                    merged = {k: v for k, v in bounds.items() if k in params}
                    merged.update(own or {})
                    job_bounds = _bounds(params, merged) if merged else None
                raw.append((model, expr, names, _args(names, x, y, weights, start), job_bounds))
            except (ValueError, TypeError) as e:  # e.g. a malformed p0: only this job fails
                errors[i] = str(e)
                raw.append((None, "", [], ([], b"", None, None), None))
        if bounds:
            missing = sorted(set(bounds) - seen)
            if missing:
                raise ValueError(f"no job has parameter {missing[0]!r}")
        bar = None
        if progress:
            from tqdm.auto import tqdm

            bar = tqdm(total=len(raw), unit="fit")
        try:
            budget = _budget(budget_ms, max_iterations, max_nfev)
            options = (*budget, record_history, ftol, xtol, gtol, step_limit, trace)
            out = _core.fit_many(raw, options, self.threads, bar.update if bar else None)
        finally:
            if bar is not None:
                bar.close()
        return [
            _result(ok)
            if ok is not None and i not in errors
            else FitResult((), np.array([]), float("nan"), "error", errors.get(i, err))
            for i, (ok, err) in enumerate(out)
        ]
