"""Panel smooth-transition regression on the Hansen investment panel.

Observational corporate panel data (not a controlled experiment), labelled
as such per #228; see bench/PSTR.md for provenance and the rights caveat.
Firm effects are profiled out by the within transformation and are never
fitted as parameters. The exact row-wise Helmert-contrast representation
lets both benchmark runners evaluate the identical objective.

Panel construction (deterministic, in ``load_panel``): complete firms over
1973-1987; analysis years 1974-1987 with one-year-lagged financial
covariates; response ``inva``; regressors are 13 year dummies (1975-1987)
plus lagged Tobin's Q, debt and cash flow. The vignette's fourth financial
covariate (``sales``) is absent from the original archive and is omitted;
see bench/PSTR.md.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from ._det import loss as _det_loss
from ._det import ols as _det_ols

PANEL_COLUMNS = ["firm_id", "year", "inva", "vala", "debta", "cfa"]
FINANCIALS = ("vala", "debta", "cfa")  # lagged; vignette order (sales unavailable)


def _check_cols(transition_cols, n_cols):
    cols = list(transition_cols)
    if any(not isinstance(j, (int, np.integer)) or isinstance(j, bool) for j in cols):
        raise ValueError(f"transition columns must be integers, got {cols!r}")
    if len(set(cols)) != len(cols) or any(j < 0 or j >= n_cols for j in cols):
        raise ValueError(
            f"transition columns must be distinct indices in [0, {n_cols}), got {cols!r}"
        )
    return [int(j) for j in cols]


def within(values, groups):
    """Subtract each firm's mean, preserving observation order."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    if v.ndim not in (1, 2):
        raise ValueError(f"within values must be 1-D or 2-D, got ndim={v.ndim}")
    if g.ndim != 1 or len(g) != len(v):
        raise ValueError(
            f"groups must be 1-D with one label per row, got shape {g.shape} for {len(v)} rows"
        )
    if not len(g):
        raise ValueError("within requires at least one row")
    _, ids, counts = np.unique(g, return_inverse=True, return_counts=True)
    a = v.reshape(len(v), -1)
    sums = np.zeros((len(counts), a.shape[1]))
    np.add.at(sums, ids, a)
    return (a - sums[ids] / counts[ids, None]).reshape(v.shape)


def design(x, groups, q, transition_cols, nonlinear):
    """Within-transform the full design AFTER multiplying by the transition.

    With no nonlinear coordinates this is linear fixed effects. Otherwise
    nonlinear = (log gamma, threshold) defines one logistic regime.
    """
    x = np.asarray(x, dtype=float)
    q = np.asarray(q, dtype=float)
    z = np.asarray(nonlinear, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"design x must be 2-D, got ndim={x.ndim}")
    if q.shape != (len(x),):
        raise ValueError(
            f"design q must have one value per row, got shape {q.shape} for {len(x)} rows"
        )
    if z.shape not in ((0,), (2,)):
        raise ValueError(f"nonlinear must be empty or (log gamma, threshold), got shape {z.shape}")
    if not (np.isfinite(x).all() and np.isfinite(q).all() and np.isfinite(z).all()):
        raise ValueError("design inputs must be finite")
    cols = _check_cols(transition_cols, x.shape[1])
    if not z.size:
        return within(x, groups)
    with np.errstate(over="ignore"):
        gamma = np.exp(z[0])
    g = expit(gamma * (q - z[1]))
    return within(np.column_stack((x, x[:, cols] * g[:, None])), groups)


def predict(x, groups, q, transition_cols, nonlinear, linear):
    beta = np.asarray(linear, dtype=float)
    full = design(x, groups, q, transition_cols, nonlinear)
    if beta.shape != (full.shape[1],):
        raise ValueError(
            f"linear coefficients must have length {full.shape[1]}, got shape {beta.shape}"
        )
    return full @ beta


def contrast_model(x, y, groups, q, transition_cols, nonlinear=True):
    """Exact row-wise symbolic representation of the profiled panel objective.

    For each firm, H has orthonormal rows and H.T @ H = I - 11.T/T.
    Scale by sqrt((T-1)/T), so mean squared residual equals the original
    within-transformed MSE, not merely a proportional objective.
    """
    from ..models import SymbolicModel

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)
    groups = np.asarray(groups)
    if x.ndim != 2:
        raise ValueError(f"contrast x must be 2-D, got ndim={x.ndim}")
    if y.shape != (len(x),) or q.shape != y.shape or groups.shape != y.shape:
        raise ValueError("contrast y/q/groups must have one value per row of x")
    if not len(y):
        raise ValueError("contrast model requires at least one row")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(q).all()):
        raise ValueError("contrast inputs must be finite (drop or impute non-finite rows first)")
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    t = int(counts[0])
    if t < 2 or np.any(counts != t):
        raise ValueError("contrast model requires a balanced panel of at least two periods")
    cols = _check_cols(transition_cols, x.shape[1])
    order = np.argsort(ids, kind="stable")
    xx = x[order].reshape(-1, t, x.shape[1])
    yy = y[order].reshape(-1, t)
    qq = q[order].reshape(-1, t)
    h = np.zeros((t - 1, t))
    for j in range(1, t):
        h[j - 1, :j] = 1 / np.sqrt(j * (j + 1))
        h[j - 1, j] = -j / np.sqrt(j * (j + 1))
    h *= np.sqrt((t - 1) / t)
    n = len(counts) * (t - 1)
    # Contrast products summed with math.fsum, not BLAS matmul: exactly-rounded
    # accumulation in a fixed order is bit-identical across CPU kernels, which the
    # pinned workload digest relies on (see _det_ols).
    h_rows = h.tolist()
    data = np.empty((len(counts), t - 1, x.shape[1]))
    for f in range(len(counts)):
        for j in range(t - 1):
            hj = h_rows[j]
            for k in range(x.shape[1]):
                data[f, j, k] = math.fsum(hj[s] * float(xx[f, s, k]) for s in range(t))
    data = data.reshape(n, x.shape[1])
    target = np.empty((len(counts), t - 1))
    for f in range(len(counts)):
        for j in range(t - 1):
            target[f, j] = math.fsum(h_rows[j][s] * float(yy[f, s]) for s in range(t))
    target = target.reshape(n)
    variables = [f"x{j}" for j in range(x.shape[1])]
    params = [f"b{j}" for j in range(x.shape[1])]
    terms = [f"b{j}*x{j}" for j in range(x.shape[1])]
    linear = list(params)
    if nonlinear:
        qcols = np.repeat(qq[:, None, :], t - 1, axis=1).reshape(n, t)
        variables.extend(f"q{i}" for i in range(t))
        parts = [data, qcols]
        for j, col in enumerate(cols):
            c = (xx[:, None, :, col] * h[None, :, :]).reshape(n, t)
            parts.append(c)
            variables.extend(f"z{j}_{i}" for i in range(t))
            gate = " + ".join(f"z{j}_{i}*(1+tanh(exp(s)*(q{i}-c)/2))/2" for i in range(t))
            terms.append(f"d{j}*({gate})")
            linear.append(f"d{j}")
        params = [*linear, "s", "c"]
        data = np.column_stack(parts)
    model = SymbolicModel(
        "pstr" if nonlinear else "fixed_effects",
        " + ".join(terms),
        params,
        variables,
        data,
        linear=linear,
    )
    return model, target


def load_panel(path, sha256=None):
    """Build the analysis panel from a prepared CSV (see bench/fetch_pstr.py).

    Firms without a complete, finite 1973-1987 record are dropped
    individually. Returns ``(y, x, groups, q, transition_cols)`` for
    1974-1987 with lagged financials and 13 year dummies (1975-1987).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PSTR panel not found: {path}. Prepare it with "
            "`uv run python -m bench.fetch_pstr` (see bench/PSTR.md)"
        )
    if sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError("PSTR panel checksum mismatch against the pinned prepared digest")
    data = pd.read_csv(path)
    if list(data.columns) != PANEL_COLUMNS:
        raise ValueError(f"PSTR panel columns must be {PANEL_COLUMNS}, got {list(data.columns)}")
    try:
        numeric = data.apply(pd.to_numeric, errors="raise")
    except ValueError as exc:
        raise ValueError(f"PSTR panel has non-numeric data: {exc}") from exc
    numeric = numeric.sort_values(["firm_id", "year"], kind="stable").reset_index(drop=True)
    years_all = list(range(1973, 1988))
    keep_firms = []
    for firm, grp in numeric.groupby("firm_id", sort=True):
        if list(grp["year"]) == years_all and np.isfinite(grp[["inva", *FINANCIALS]]).all().all():
            keep_firms.append(firm)
    if len(keep_firms) < 2:
        raise ValueError("PSTR panel has fewer than two complete 1973-1987 firms")
    panel = numeric[numeric["firm_id"].isin(keep_firms)]
    firms = {f: i for i, f in enumerate(sorted(keep_firms))}
    y_list, x_list, g_list = [], [], []
    for firm, grp in panel.groupby("firm_id", sort=True):
        grp = grp.sort_values("year", kind="stable")
        inva = grp["inva"].to_numpy(float)
        lagged = {name: grp[name].to_numpy(float)[:-1] for name in FINANCIALS}
        for t in range(1, 15):
            dummies = [1.0 if 1973 + t == yr else 0.0 for yr in range(1975, 1988)]
            x_list.append(dummies + [lagged[name][t - 1] for name in FINANCIALS])
            y_list.append(inva[t])
            g_list.append(firms[firm])
    x = np.array(x_list, dtype=float)
    y = np.array(y_list, dtype=float)
    groups = np.array(g_list, dtype=int)
    cols = [13, 14, 15]
    return y, x, groups, x[:, cols[0]], cols


def _ols_within(y, x, groups, q, cols):
    return _det_ols(design(x, groups, q, cols, []), within(y, groups))


def build(spec, rng: np.random.Generator):
    """Partition firms into deterministic folds; one linear + one smooth
    problem per fold. RNG order: a single ``rng.permutation`` over sorted
    firm IDs, then per fold (linear, smooth) one perturbed-start normal
    draw for the linear model only (smooth far start is quantile-based).
    """
    from ..problem import Problem

    y, x, groups, q, cols = load_panel(spec.path, spec.sha256)
    firms = np.unique(groups)
    permuted = firms[rng.permutation(len(firms))]
    folds = np.array_split(permuted, spec.n_folds)
    out = []
    for j, fold in enumerate(folds):
        if len(fold) < 2:
            continue
        mask = np.isin(groups, fold)
        xf, yf, gf, qf = x[mask], y[mask], groups[mask], q[mask]
        beta = _ols_within(yf, xf, gf, qf, cols)
        iqr = float(np.percentile(qf, 75) - np.percentile(qf, 25)) or 1.0
        s_est = float(np.log(1.0 / iqr))
        c_est = float(np.median(qf))
        s_far = float(np.log(1.0 / (4.0 * iqr)))
        c_far = float(np.percentile(qf, 25))
        lin_model, lin_target = contrast_model(xf, yf, gf, qf, cols, nonlinear=False)
        far_lin = beta + rng.normal(0.0, 0.25 * np.maximum(np.abs(beta), 0.1))
        linear_problem = Problem(
            pid=f"{spec.name}/fixed_effects/fold{j}",
            dataset=spec.name,
            model_name="fixed_effects",
            curve=f"fold{j}",
            model=lin_model,
            y=lin_target,
            starts={"estimate": beta, "perturbed": far_lin},
            # Reference optimisation (#235 category 2): the within-OLS solution
            # is the independently computable exact minimum of this linear
            # problem, so it is the fixed reference -- not a competitive
            # best-found loss. The smooth problems below stay best_found.
            objective="fixed",
            source="Within-firm OLS evaluated on contrast residuals",
            fitted_params=beta,
            loss_norm=spec.loss_norm,
            tags={"fold": j, "firms": int(len(fold)), "model": "linear"},
        )
        linear_problem.ref_loss = _det_loss(linear_problem, beta)
        out.append(linear_problem)
        sm_model, sm_target = contrast_model(xf, yf, gf, qf, cols, nonlinear=True)
        # Conditional OLS at each gate: with regime coefficients at zero the
        # Jacobian columns for (s, c) vanish (rank-deficient start that only
        # VarPro escapes for free), so both starts solve all linear
        # coefficients given their (s, c) -- identical for every solver.
        est_lin = _det_ols(design(xf, gf, qf, cols, [s_est, c_est]), within(yf, gf))
        far_lin = _det_ols(design(xf, gf, qf, cols, [s_far, c_far]), within(yf, gf))
        est = np.concatenate([est_lin, [s_est, c_est]])
        far = np.concatenate([far_lin, [s_far, c_far]])
        out.append(
            Problem(
                pid=f"{spec.name}/pstr/fold{j}",
                dataset=spec.name,
                model_name="pstr",
                curve=f"fold{j}",
                model=sm_model,
                y=sm_target,
                starts={"estimate": est, "perturbed": far},
                objective="competitive",
                loss_norm=spec.loss_norm,
                tags={"fold": j, "firms": int(len(fold)), "model": "pstr"},
            )
        )
    if not out:
        raise ValueError("no PSTR problems could be built (check n_folds against the firm count)")
    return out
