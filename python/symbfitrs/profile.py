"""Fixed-parameter grid profiles for a compiled model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProfileResult:
    """`Model.profile` output: the best fit at every grid point of the fixed parameters."""

    fixed: tuple[str, ...]
    grids: tuple[np.ndarray, ...]
    loss: np.ndarray
    params: np.ndarray
    status: np.ndarray
    names: tuple[str, ...]

    def best(self) -> dict[str, float]:
        """The lowest-loss grid point, as {name: value}."""
        if not np.isfinite(self.loss).any():
            raise ValueError("no grid point has a finite loss")
        i = np.unravel_index(np.nanargmin(self.loss), self.loss.shape)
        return dict(zip(self.names, self.params[i].tolist(), strict=True))


# fmt: off
def profile(  # noqa: PLR0913
    model, x, y, fix, *, p0=None, weights=None, bounds=None, budget_ms=5.0, threads=None,
    step_limit=None
) -> ProfileResult:
# fmt: on
    """Fit each `fix` parameter over its grid (outer product, in order) from one `p0` vector;
    `bounds` applies to the free parameters only, and `step_limit` caps their LM steps."""
    from . import Pool, _columns, compile

    p, fixed = model.params, list(fix)
    unknown = [n for n in fixed if n not in p]
    free = [n for n in p if n not in fixed]
    if unknown or not fixed:
        raise ValueError(f"fix must name parameters; unknown: {unknown}")
    if not free:
        raise ValueError("fix names every parameter: no parameter to fit")
    a = None if p0 is None else np.asarray(p0, dtype=np.float64)
    if a is not None and a.ndim != 1:
        raise ValueError("p0 must be a single vector; multi-start is not supported")
    grids = [np.asarray(fix[n], dtype=np.float64).ravel() for n in fixed]
    start = None if a is None else a[[p.index(n) for n in free]]
    shape = tuple(map(len, grids))
    grid = compile(model._expr, [*model.variables, *fixed], free)
    y, cols = np.asarray(y), _columns(x, model.variables)

    def job(ix):
        extra = [np.full(y.size, g[i]) for g, i in zip(grids, ix, strict=True)]
        return grid, cols + extra, y, start, weights

    jobs = [job(ix) for ix in np.ndindex(*shape)]
    free_bounds = None if bounds is None else {k: v for k, v in bounds.items() if k not in fixed}
    # fmt: off
    res = Pool(threads).fit_many(jobs, variables=[*model.variables, *fixed],
                                 budget_ms=budget_ms, progress=False, bounds=free_bounds,
                                 step_limit=step_limit)
    # fmt: on
    loss = np.full(shape, np.nan)
    params = np.full((*shape, len(p)), np.nan)
    status = np.empty(shape, dtype=object)
    for ix, r in zip(np.ndindex(*shape), res, strict=True):
        status[ix] = r.status
        if r.params.size:
            values = [r[n] if n in free else grids[fixed.index(n)][ix[fixed.index(n)]] for n in p]
            loss[ix], params[ix] = r.loss, values
    return ProfileResult(tuple(fixed), tuple(grids), loss, params, status, tuple(p))
