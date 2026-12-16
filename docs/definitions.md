# Definitions

What symbfitrs promises when it reports a result, and what the benchmark gate counts as
solved. Code, docs and PRs follow this file; a PR that changes either meaning changes this
file too and needs the owner.

**Status: draft.** The wording below describes what 0.3.x does today. The owner has not yet
confirmed it as the intended meaning; the open questions are listed at the end.

## 1. What a fit result promises

Every fit ends with exactly one `status`:

| `status` | When | The answer you get |
|---|---|---|
| `converged` | A stopping tolerance (`ftol`, `xtol` or `gtol`) was met. | The best parameters found; the solver judged them to be at a minimum. |
| `stalled` | The solver stopped on its own without meeting a tolerance: no smaller step improved the fit, or a later step produced non-finite numbers after the fit had already improved. | The best parameters found so far. Nothing is claimed about how good they are. |
| `deadline` | The time budget ran out. | The best parameters found so far. |
| `max_iterations` | The accepted-step limit (`max_iterations`) ran out. | The best parameters found so far. |
| `max_nfev` | The evaluation limit (`max_nfev`) ran out. | The best parameters found so far. |
| `failure` | The fit could not continue before making any progress, or hit an error: non-finite numbers at the start, a failed factorisation, a non-finite linear solve. | Possibly just the starting values; the loss may be NaN. |

Derived flags:

- **`converged`** is true only for status `converged`.
- **`success`** is true when the status is `converged` or `stalled` **and** the loss is
  finite. It means *the fit stopped on its own and handed back a usable answer*. It does
  **not** mean the answer is good: compare `loss` with your own tolerance.
- A **finite `loss`** always identifies usable best-so-far parameters, whatever the status.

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

## Open questions (owner)

1. **Should `success` promise a good answer?** Today it promises a usable one (above). A
   stronger promise would need a quality check on every `stalled` result, and would turn
   some current successes into failures.
2. **Should the gate judge the label or the answer?** Today rule 1 uses the label. Judging
   the answer instead ("any fit that stopped before the deadline with a loss under target")
   would make label-only changes, such as #214, unable to move the score.
