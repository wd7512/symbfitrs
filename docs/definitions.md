# Definitions

What symbfitrs promises when it reports a result, and what the benchmark gate counts as
solved. Code, docs and PRs follow this file; a PR that changes either meaning changes this
file too and needs the owner.

The wording below describes what the code does today. Open questions are listed at the end.
Numbers in brackets point to the [references](#references).

## 1. What a fit result promises

Every fit that runs ends with exactly one `status`:

| `status` | When | The answer you get |
|---|---|---|
| `converged` | A [stopping test](#stopping-tests) was met: the solver saw nothing more to gain from where it was. | The best parameters found. They may be only a local minimum: check `loss`. |
| `stalled` | The solver stopped on its own without meeting a test (no smaller step improved the fit, a step limit made the step tiny, or a later step produced non-finite numbers after the fit had already improved), or a model with a square root has a parameter with no effect on the data (see below). | The best parameters found so far. Nothing is claimed about how good they are. |
| `deadline` | The time budget ran out. | The best parameters found so far. |
| `max_iterations` | The accepted-step limit (`max_iterations` or its alias `max_steps`) ran out. | The best parameters found so far. |
| `max_nfev` | The evaluation limit (`max_nfev`) ran out. | The best parameters found so far. |
| `failure` | The fit could not continue before making any progress, or hit an error: non-finite numbers at the start, a failed factorisation, a non-finite linear solve. | Possibly just the starting values; the loss may be NaN. |

`Pool.fit_many` in Python adds `error`: the job could not run or was not run (for example a
malformed expression or `p0`). It has no parameters, its loss is NaN and `message` says why.
Rust returns `Err` instead.

Derived flags:

- **`converged`** is true only for status `converged`.
- **`success`** (Python) is true when the status is `converged` **and** the loss is finite,
  as in SciPy [5]. It does **not** mean the answer is good: compare `loss` with your own
  tolerance. A `stalled` fit is not a success, but its parameters may still be usable.
- A **finite `loss`** always identifies usable best-so-far parameters, whatever the status.

In a model with a square root, a parameter that leaves the loss unchanged when moved 1% either
way (of its size plus 0.1) turns `converged` into `stalled`: the fit can't tell that it is at a
minimum. This happens **even when the curve fits the data well**, for example `c` in
`a*sqrt(min(x, c)) + b` when `c` is past all the data. Exact answers keep `converged`, and so do
parameters fixed by their bounds. A parameter inside `step`, `sign` or a condition is not asked,
since a right one can move between two data points without changing a prediction.

A parameter that a linear one absorbs, such as `c` in `a*exp(-b*(x-c))`, is normally returned at its
start value, since the data can't determine it.

### Stopping tests

`reason` names the test that a `converged` fit met.

| `reason` | Test (default tolerance) | Same idea elsewhere |
|---|---|---|
| `gtol` | The largest cosine between the residuals and a column of the Jacobian is at most `gtol` (1e-15). Parameters held at a bound are left out. | MINPACK `info = 4` [1]. |
| `ftol` | An accepted step's actual and predicted reductions in the sum of squares are both at most `ftol` (1e-12) of it. | MINPACK `info = 1` [1], which also limits their ratio; we do not. |
| `xtol` | The next step is at most `xtol * (xtol + size of the parameters)` (1e-12), both measured in the solver's scaling. | Eq. 3.15b of [2] and Ceres's `parameter_tolerance` [3], both unscaled. |
| `exact` | The loss is practically zero: at most 1e-32, less for very small `y`. | Our own. |
| `linear` | Solved in one linear step: the model is linear in its parameters, or has them inside `step`, `sign` or `wrap` and nothing better was found. | Linear least squares [4]. |

**`converged` does not mean best.** Only `exact`, and `linear` on a truly linear model,
guarantee it. The other tests look near the current point, so they can be met at a local
minimum [2, §1], or where the fit is stuck because the model is flat. Only models with a square
root are checked for that (above). Try other starts if the loss is worse than you expect.

### Compared with other fitters

| Ours | MINPACK [1] | SciPy `least_squares` [5] | Ceres [3] |
|---|---|---|---|
| `converged` | `info` 1 to 4 | `status` 1 to 4 | `CONVERGENCE` |
| `stalled` | close to `info` 6 to 8 (no further progress possible) | none | `CONVERGENCE`, when the trust region reaches its minimum size [8] |
| `deadline`, `max_iterations` | none | none | `NO_CONVERGENCE` |
| `max_nfev` | `info = 5` | `status = 0` | none |
| `failure` | none | none | `FAILURE` |

The names match only roughly: tolerances, defaults and scaling differ between libraries.
`success` follows SciPy's, true when a convergence test was met [5], except that a square root
fit with a parameter of no effect is `stalled`.

### Multi-start

A 2-D `p0` fits each start in turn, each with an equal share of the budget left when it
begins, and the lowest loss wins (a NaN loss never wins). The single result then means:

- `nfev`, `n_nonfinite` and `time_ms` cover **every** start;
- `steps`, `status`, `message`, `reason`, `history_ms`, `history_loss` and `trace` describe
  **the winning start only** — its history times are local to that start, and its `trace`
  rows are physical parameters, transforms included;
- `start_losses` and `start_params` report each start's final loss and parameters, in the
  order given (one row for a 1-D `p0`);
- the accepted-step limit (`max_iterations`, or its alias `max_steps`) caps each start
  separately, not the batch.

## 2. What the gate counts as solved

A benchmark case counts as solved when all of these hold:

1. The fit **finished on its own**: status `converged` or `stalled`. A fit that hit the
   (stretched) deadline does not count, so a slow build can't score by running longer.
2. Its parameters and loss are finite, and the loss is at or below the case's target.
3. Where the case has known true parameters, they are recovered to its tolerance; for a
   rank-deficient case, the minimum-norm parameters are recovered (`rank_tol` in
   `bench/gate/policy.toml`).

The label matters only through rule 1: a `failure` with a loss under the target is not
solved.

Rule 2 is the fixed-target method of comparing solvers [6]: success is judged by the accuracy
reached, not by the solver's own claim. Rule 1 also asks that the fit stopped by itself. For
NIST problems the target is the loss at the certified coefficients; NIST itself expects a good
solver to match those to at least 4 or 5 digits [7].

## Open questions (owner)

1. **Should the gate judge the label or the answer?** Today rule 1 uses the label. Judging
   the answer instead ("any fit that stopped before the deadline with a loss under target")
   would make label-only changes, such as #214, unable to move the score.

## References

1. MINPACK, `lmder`: [source and `info` codes](https://www.netlib.org/minpack/lmder.f).
2. K. Madsen, H. B. Nielsen, O. Tingleff, [*Methods for Non-Linear Least Squares Problems*](https://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf), 2nd ed., DTU, 2004.
3. Ceres Solver: [`TerminationType`](https://github.com/ceres-solver/ceres-solver/blob/master/include/ceres/types.h) and [tolerances](https://github.com/ceres-solver/ceres-solver/blob/master/include/ceres/solver.h).
4. LAPACK, [`dgelsd`](https://www.netlib.org/lapack/double/dgelsd.f): linear least squares, including rank-deficient problems.
5. SciPy, [`least_squares`](https://github.com/scipy/scipy/blob/main/scipy/optimize/_lsq/least_squares.py): `status` and `success`.
6. V. Beiranvand, W. Hare, Y. Lucet, [*Best practices for comparing optimization algorithms*](https://arxiv.org/abs/1709.08242), 2017.
7. NIST StRD, [nonlinear regression background](https://www.itl.nist.gov/div898/strd/nls/nls_info.shtml).
8. Ceres Solver, [`MinTrustRegionRadiusReached`](https://github.com/ceres-solver/ceres-solver/blob/master/internal/ceres/trust_region_minimizer.cc).
