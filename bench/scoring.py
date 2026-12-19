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
    elif symmetry == "phase":  # a*sin(b*x + c) + d
        if x[1] < 0:
            x[:3] *= -1
        if x[0] < 0:
            x[0] *= -1
            x[2] += np.pi
        x[2] = truth[2] + math.remainder(x[2] - truth[2], 2 * np.pi)
    elif symmetry == "chirp":
        if x[1] < 0:
            x *= -1
        if x[0] < 0:
            x[0] *= -1
            x[3] += np.pi
        x[3] = truth[3] + math.remainder(x[3] - truth[3], 2 * np.pi)
    return scaled(x - truth, tol).max()


def _outcome(fit, budget, p):
    """One capped call. The incumbent and the call must both be on time."""
    status = fit.get("status", "missing")
    if status in ("skipped", "unsupported") or (
        fit.get("solver") in ("varpropy", "varpro_rs")
        and (fit.get("error") or "").endswith("needs both linear and nonlinear parameters")
    ):
        return "unsupported"
    if status in ("timeout", "deadline"):
        return "deadline"
    if status not in ("returned", "converged", "stalled"):
        return "missing" if status == "missing" else "failure"
    elapsed = fit.get("elapsed_ms")
    if elapsed is None or not 0 <= elapsed <= budget:
        return "late"
    theta = np.asarray(fit.get("best_theta"), float)
    if theta.shape != (p,) or not np.isfinite(theta).all():
        return "invalid parameters"
    loss = fit.get("best_loss")
    if loss is None or not 0 <= loss < math.inf:
        return "invalid loss"
    return "completed"


def _reference(target, attempts, cap):
    if target.objective != "competitive":
        return target.fixed_loss, target.objective
    final = [a for a in attempts if a["budget_ms"] == cap]
    if any(a["outcome"] == "missing" for a in final):
        return None, "incomplete roster"
    losses = [a["best_loss"] for a in final if a["outcome"] == "completed"]
    if not losses:
        return None, "no eligible return"
    return min(losses), "best found"


def score(meta, fits):
    """Long format, one row per scheduled solver, problem, start and cap."""
    budgets, solvers = (meta["config"][k] for k in ("budgets_ms", "solvers"))
    if (
        not budgets
        or sorted(set(budgets)) != budgets
        or not 0 < budgets[0] <= budgets[-1] < math.inf
    ):
        raise ValueError("invalid grid")
    if meta.get("protocol") != "independent-capped-v1":
        raise ValueError("rerun with independent caps before scoring")
    if (
        not solvers
        or len(set(solvers)) != len(solvers)
        or not meta["run_id"]
        or meta.get("roster", solvers) != solvers
    ):
        raise ValueError("invalid roster")
    records = {}
    for fit in fits:
        key = fit["problem"], fit["solver"], fit["start"], fit["budget_ms"]
        if key in records:
            raise ValueError(f"duplicate attempt {key}")
        records[key] = fit
    rows, seen = [], set()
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
            skips = meta.get("skips", {}).get(solver, meta.get("skipped", {}))
            for start in pb["starts"]:
                for budget in budgets:
                    fit = records.pop((pid, solver, start, budget), {})
                    if not fit and pid in skips:
                        fit = {"status": "unsupported", "error": skips[pid]}
                    row = {
                        **pb,
                        "solver": solver,
                        "start": start,
                        "budget_ms": budget,
                        "objective": target.objective,
                        "status": fit.get("status", "missing"),
                        "outcome": _outcome(fit, budget, pb["p"]),
                    }
                    for name in (
                        "nfev",
                        "fev_ms",
                        "elapsed_ms",
                        "n_nonfinite",
                        "error",
                        "job_wall_ms",
                        "best_loss",
                        "best_theta",
                    ):
                        row[name] = fit.get(name)
                    attempts.append(row)
        ref, reference_status = _reference(target, attempts, budgets[-1])
        for row in attempts:
            row["ref"] = ref
            row["reference_status"] = reference_status
            loss = row["best_loss"]
            valid = row["outcome"] == "completed"
            row["improved"] = valid and ref is not None and loss < ref
            row["improvement"] = ref - loss if row["improved"] else 0.0
            for level, tol in tolerances.items():
                ratio = error = math.inf
                if valid and target.truth:
                    ratio = error = parameter_error(row["best_theta"], target, **tol)
                elif valid and ref is not None:
                    gap = max(0.0, loss - ref)
                    error = gap / max(abs(ref), 1e-12 * target.scale[0])
                    limit = max(tol["atol"][0], tol["rtol"] * abs(ref))
                    ratio = gap / limit if limit else (math.inf if gap else 0.0)
                row[f"ratio_{level}"] = ratio
                row[f"error_{level}"] = error
                row[level] = (
                    bool(ratio <= 1)
                    if target.truth
                    else (
                        valid
                        and ref is not None
                        and reaches(loss, ref, tol["atol"][0], tol["rtol"])
                    )
                )
            rows.append(row)
    if records or not rows:
        raise ValueError("unexpected attempts or empty plan")
    return pd.DataFrame(rows)


def rates(df, by=()):
    """Weight each problem equally at each independent time budget."""
    keys = ["objective", "solver", "budget_ms", *by]
    per = df.groupby([*keys, "problem"])[list(LEVELS)].mean()
    return per.groupby(level=keys).mean()


def success_table(df):
    """Exclude only explicit unsupported calls from the conditional rates."""
    supported = df.outcome != "unsupported"
    conditional = rates(df[supported]).add_prefix("supported_")
    counts = (
        df.assign(supported=supported, deadline=df.outcome == "deadline", late=df.outcome == "late")
        .groupby(["objective", "solver", "budget_ms"])
        .agg(
            scheduled=("start", "size"),
            supported=("supported", "sum"),
            deadline=("deadline", "sum"),
            late=("late", "sum"),
        )
    )
    return rates(df).join(conditional).join(counts)


def sensitivity(df):
    """Change both allowances proportionally without refitting or changing references."""
    results = {}
    for factor in (0.1, 1.0, 10.0):
        flags = {level: df[f"ratio_{level}"] <= factor for level in LEVELS}
        results[factor] = rates(df.assign(**flags), ["dataset"])
    return pd.concat(results, names=["tolerance_multiplier"])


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
        current = sub[sub.budget_ms == b].copy()
        current.loc[current.outcome != "completed", "best_loss"] = np.inf
        per = current.groupby(["solver", "dataset", "curve", "model"]).agg(
            L=("best_loss", "min"), R=("ref", "first")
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
