"""Post-process exactly one completed experiment against its pre-fit schedule."""

import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .metrics import reaches
from .reference import LEVELS, Target


def _bottleneck(cost):
    """Minimum worst component error under one bijection of whole terms."""
    values = np.unique(cost)
    lo, hi = 0, len(values) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        forbidden = cost > values[mid]
        if forbidden[linear_sum_assignment(forbidden)].any():
            lo = mid + 1
        else:
            hi = mid
    return values[lo]


def parameter_error(theta, target, atol, rtol):
    """Worst aligned coordinate error in units of the allowed error (pass <= 1)."""
    truth = np.asarray(target.truth)
    x = np.array(theta, float)
    if x.shape != truth.shape or not np.isfinite(x).all():
        return math.inf
    tol = np.maximum(atol, rtol * abs(truth))

    def scaled(diff, limit):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.where(diff == 0, 0.0, abs(diff) / limit)

    symmetry = target.symmetry
    if symmetry in ("exp_mixture", "sin_mixture"):
        k = len(x) // 2
        a, b = x[:k], x[k : 2 * k]
        if symmetry == "sin_mixture":
            a[b < 0] *= -1
            b[:] = abs(b)
        cost = np.maximum(
            scaled(a[:, None] - truth[:k], tol[:k]),
            scaled(b[:, None] - truth[k : 2 * k], tol[k : 2 * k]),
        )
        return max(
            _bottleneck(cost), scaled(x[2 * k :] - truth[2 * k :], tol[2 * k :]).max(initial=0)
        )
    if symmetry == "width":
        x[2] = abs(x[2])
    elif symmetry == "ridge" and x[0] < 0:
        x[:5] *= -1
    elif symmetry == "hill" and x[1] < 0:
        x[3] += x[0]
        x[:2] *= -1
    elif symmetry == "interaction" and x[3] < 0:
        x[2:] *= -1
    elif symmetry == "carrier":
        x[2] = abs(x[2])
        if x[3] < 0:
            x[[0, 3]] *= -1
    elif symmetry == "chirp":
        if x[1] < 0:
            x *= -1
        if x[0] < 0:
            x[0] *= -1
            x[3] += np.pi
        x[3] = truth[3] + math.remainder(x[3] - truth[3], 2 * np.pi)
    return scaled(x - truth, tol).max()


def _attempt(fit, budgets, p):
    status = fit.get("status", "missing")
    times = np.asarray(fit.get("hist_t_ms", []), float)
    losses = np.asarray(fit.get("hist_loss", []), float)
    if times.ndim != 1 or times.shape != losses.shape:
        return "invalid history", [math.inf] * len(budgets)
    valid = (times >= 0) & np.isfinite(times) & np.isfinite(losses) & (losses >= 0)
    best = [losses[valid & (times <= b)].min(initial=np.inf) for b in budgets]
    if status in ("returned", "converged", "stalled"):
        theta = np.asarray(fit.get("best_theta"), float)
        if theta.shape != (p,) or not np.isfinite(theta).all():
            status = "invalid parameters"
        elif not np.isfinite(best[-1]):
            status = "late" if valid.any() else "no finite loss"
        elif fit.get("best_loss", best[-1]) is None or not math.isfinite(
            fit.get("best_loss", best[-1])
        ):
            status = "invalid loss"
        else:
            status = "completed"
    return status, best


def score(meta, fits):
    """One row per scheduled attempt. Only complete rosters define a competitive R."""
    budgets, solvers = (meta["config"][k] for k in ("budgets_ms", "solvers"))
    if (
        not budgets
        or sorted(set(budgets)) != budgets
        or not 0 < budgets[0] <= budgets[-1] < math.inf
    ):
        raise ValueError("invalid grid")
    if len({f"{b:g}" for b in budgets}) != len(budgets):
        raise ValueError("indistinguishable checkpoint labels")
    if (
        not solvers
        or len(set(solvers)) != len(solvers)
        or not meta["run_id"]
        or meta.get("roster", solvers) != solvers
    ):
        raise ValueError("invalid roster")
    records = {}
    for fit in fits:
        key = fit["problem"], fit["solver"], fit["start"]
        if key in records:
            raise ValueError(f"duplicate attempt {key}")
        records[key] = fit
    rows = []
    seen = set()
    for pb in meta["schedule"]:
        pid = pb["problem"]
        if (
            pb["loss_norm"] not in ("mean_square", "variance", "mse", "sum_of_squares")
            or not 0 < pb["denom"] < math.inf
        ):
            raise ValueError("invalid normalisation")
        if pid in seen or not pb["starts"] or len(set(pb["starts"])) != len(pb["starts"]):
            raise ValueError(f"invalid schedule for {pid}")
        seen.add(pid)
        target = Target.model_validate(pb["target"])
        tolerances = target.effective()
        if pb["tolerances"] != tolerances or target.truth and len(target.truth) != pb["p"]:
            raise ValueError(f"inconsistent target for {pid}")
        attempts = []
        for solver in solvers:
            for start in pb["starts"]:
                fit = records.pop((pid, solver, start), {})
                status, best = _attempt(fit, budgets, pb["p"])
                if not fit and pid in meta.get("skips", {}).get(solver, {}):
                    status = "skipped"
                attempts.append((solver, start, fit, status, best))
        ref = target.fixed_loss
        if target.objective == "competitive":
            incomplete = any(a[3] in ("missing", "skipped") for a in attempts)
            ref = (
                None
                if incomplete
                else min((a[4][-1] for a in attempts if a[3] == "completed"), default=None)
            )
        for solver, start, fit, status, best in attempts:
            row = {
                **pb,
                "solver": solver,
                "start": start,
                "objective": target.objective,
                "ref": ref,
                "outcome": status,
                "status": fit.get("status", status),
                "improved": target.objective == "fixed"
                and status == "completed"
                and best[-1] < ref,
            }
            for name in ("nfev", "fev_ms", "elapsed_ms", "n_nonfinite", "error", "job_wall_ms"):
                row[name] = fit.get(name)
            snapshots = fit.get("theta_at") or [None] * len(budgets)
            for i, (b, loss) in enumerate(zip(budgets, best, strict=True)):
                if target.truth and i < len(fit.get("refits", [])):
                    snap = fit["refits"][i]
                    loss = (
                        snap["loss"]
                        if 0 <= snap["time_ms"] <= b
                        and snap["loss"] is not None
                        and snap["status"] in ("converged", "stalled")
                        else math.inf
                    )
                row[f"best_{b:g}ms"] = loss
                for level in LEVELS:
                    tol = tolerances[level]
                    ok = status == "completed" and math.isfinite(loss)
                    if target.truth:
                        error = (
                            parameter_error(snapshots[i], target, **tol)
                            if ok and i < len(snapshots)
                            else math.inf
                        )
                        ok = error <= 1
                    else:
                        ok = (
                            ok
                            and ref is not None
                            and reaches(loss, ref, tol["atol"][0], tol["rtol"])
                        )
                        error = (
                            max(0, loss - ref) / max(abs(ref), 1e-12 * target.scale[0])
                            if ref is not None and status == "completed"
                            else math.inf
                        )
                    row[f"{level}_{b:g}ms"] = bool(ok)
                    if ok:
                        row.setdefault(f"first_{level}", b)
                    if i == len(budgets) - 1:
                        row[f"error_{level}"] = error
                        row.setdefault(f"first_{level}", np.nan)
            rows.append(row)
    if records or not rows:
        raise ValueError("unexpected attempts or empty plan")
    return pd.DataFrame(rows)


def rates(df, by=()):
    """Equal weight per problem within each bin, including absent starts."""
    cols = [c for c in df if c.startswith(("loose_", "strict_"))]
    keys = ["objective", "solver", *by]
    per = df.groupby([*keys, "problem"])[cols].mean()
    return per.groupby(level=keys).mean()


def ranking_scores(df: pd.DataFrame, budgets: list[float]) -> pd.DataFrame | None:
    """Candidate-equation ranking quality per solver, for curves fitted by >= 2 models.

    Candidates ordered by their reference loss. Each solver's ordering uses its best
    loss over starts at the checkpoint. Columns: (metric, budget) with metric in "tau" (mean
    Kendall tau), "top1" (picked the truly best candidate) and "lost" (share of candidates
    with loss > 3 x reference, as in SAGE-Fit).
    """
    from scipy.stats import kendalltau

    n_models = df.groupby(["dataset", "curve"]).model.transform("nunique")
    sub = df[n_models >= 2]
    if sub.empty:
        return None
    sub = sub.copy()
    rows: dict = {}
    for b in budgets:
        sub.loc[sub.outcome != "completed", f"best_{b:g}ms"] = np.inf
        per = sub.groupby(["solver", "dataset", "curve", "model"]).agg(
            L=(f"best_{b:g}ms", "min"), R=("ref", "first")
        )
        for s, g in per.groupby(level="solver"):
            taus, top1 = [], []
            for _, c in g.groupby(level=["dataset", "curve"]):
                L = c.L.replace([np.inf, -np.inf], np.nan).fillna(np.finfo(float).max)
                if c.R.nunique() > 1:
                    tau = kendalltau(c.R, L).statistic
                    taus.append(0.0 if np.isnan(tau) else tau)
                top1.append(np.isfinite(c.L).any() and L.idxmin() == c.R.idxmin())
            row = rows.setdefault(s, {})
            row["tau", b] = np.mean(taus) if taus else np.nan
            row["top1", b] = np.mean(top1)
            row["lost", b] = (g.L > 3 * g.R).mean()
    return pd.DataFrame(rows).T
