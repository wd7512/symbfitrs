"""Helpers for `stringer_fit_reliability.ipynb`.

The notebook tells the story; this file does the work. Everything here is plain NumPy, pandas,
matplotlib and symbfitrs. Each function says in its docstring what it returns.

Sections:
    1. data            load the Stringer et al. (2019) recording and split each cell's trials in half
    2. equations       the ten candidate tuning-curve equations and a starting guess for each
    3. fitting         run many fits in parallel, with an on-disk cache
    4. scoring         held-out error, split-half consistency, multi-start checks, exponents
    5. early stopping  Adam with validation-based early stopping, as in the original analysis
    6. plots           every figure in the notebook
"""

from __future__ import annotations

import hashlib
import pickle
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import symbfitrs as sf

# ---------------------------------------------------------------------------------------------
# 1. data
# ---------------------------------------------------------------------------------------------

URL = "https://ndownloader.figshare.com/files/15479246"
SHA256 = "dbfbb9cd7764bd15feddf8c0d79a8e17a51d956a978c01f87e54b472b42e1b57"
FILE = "gratings_drifting_GT1_2019_04_12_1.npy"


def repo_root() -> Path:
    """The folder holding pyproject.toml, searched upwards from the working directory."""
    return next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())


@dataclass
class Data:
    theta: np.ndarray  # (n_trials,) grating direction of every trial, radians in [0, 2π)
    Y: np.ndarray  # (n_cells, n_trials) responses, each cell scaled to RMS 1
    cells: np.ndarray  # (n_cells,) the cells' indices in the original recording
    halves: list  # per cell: (trial indices of half A, trial indices of half B)
    n_eligible: int  # cells that passed the selection, before sampling


def load_stringer(data_dir: Path, n_cells: int, seed: int) -> Data:
    """Download (once) and check the recording, select orientation-tuned cells, sample
    `n_cells` of them and split each cell's trials into two random halves.

    Selection, as in the repository's benchmark: active (> 0) on more than 40% of trials, and
    orientation concentration |Σ r e^{2iθ}| / Σ r above 0.55. The file is a pickle, which can run
    code when loaded, so it is only loaded after its SHA-256 matches the published file."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rec = data_dir / FILE

    def verify(path):
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != SHA256:
            raise RuntimeError(f"{path} differs from the published file: not loading it")

    if rec.exists():
        verify(rec)
    else:
        print("downloading", URL, "(860 MB, once)")
        with TemporaryDirectory(dir=data_dir) as tmp:
            download = Path(tmp) / FILE
            urllib.request.urlretrieve(URL, download)
            verify(download)
            download.replace(rec)
    d = np.load(rec, allow_pickle=True).item()
    resp, theta = np.asarray(d["sresp"], float), np.asarray(d["istim"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        conc = np.abs((resp * np.exp(2j * theta)).sum(1) / resp.sum(1))
    eligible = np.flatnonzero(((resp > 0).mean(1) > 0.4) & (conc > 0.55))
    rng = np.random.default_rng(seed)
    cells = np.sort(rng.choice(eligible, n_cells, replace=False))
    Y = resp[cells] / np.sqrt((resp[cells] ** 2).mean(1, keepdims=True))
    halves = [np.array_split(rng.permutation(theta.size), 2) for _ in cells]
    return Data(theta, Y, cells, halves, len(eligible))


# ---------------------------------------------------------------------------------------------
# 2. equations
# ---------------------------------------------------------------------------------------------

# wrap(u) maps an angle into [−π, π] via atan2(sin, cos) (NumPy-compatible); step(u) is 1 for
# u ≥ 0, else 0. Parameters in order.
_P = "pi"
EQUATIONS = {
    "double_gaussian": (["b", "a1", "a2", "m", "s"],
        f"b + a1*exp(-0.5*(wrap(theta-m)/s)^2) + a2*exp(-0.5*(wrap(theta-m-{_P})/s)^2)"),
    "paper": (["b", "a1", "a2", "m", "w1l", "w1r", "w2l", "w2r", "p1", "p2", "dlt"],
        "b + a1*exp(-0.5*(abs(wrap(theta-m))/(w1l + (w1r-w1l)*step(wrap(theta-m))))^p1)"
        f" + a2*exp(-0.5*(abs(wrap(theta-m-{_P}-dlt))/(w2l + (w2r-w2l)*step(wrap(theta-m-{_P}-dlt))))^p2)"),
    "idea_148": (["b", "a1", "a2", "m", "s", "r1", "q1", "kp", "r2", "q2", "ko"],
        "b + a1*exp(-0.5*(wrap(theta-m)/s)^2)*(1 + r1*tanh(wrap(theta-m)/s - q1)*(0.5 + 0.5*kp))"
        f" + a2*exp(-0.5*(wrap(theta-m-{_P})/s)^2)*(1 + r2*tanh(wrap(theta-m-{_P})/s - q2)*(0.5 + 0.5*ko))"),
    "idea_125": (["b", "a1", "a2", "m", "s", "r1", "g1", "r2", "g2"],
        "b + a1*exp(-0.5*(wrap(theta-m)/s)^2)*(1 + r1*sin(wrap(theta-m)/s) + g1*sin(2*wrap(theta-m)/s))"
        f" + a2*exp(-0.5*(wrap(theta-m-{_P})/s)^2)*(1 + r2*sin(wrap(theta-m-{_P})/s) + g2*sin(2*wrap(theta-m-{_P})/s))"),
    "idea_88": (["b", "a1", "a2", "mu1", "mu2", "s", "c", "q", "h", "phi"],
        "b + a1*exp(-0.5*(wrap(theta-mu1)/(s + c*tanh(wrap(theta-mu1)/q)))^2)"
        " + a2*exp(-0.5*(wrap(theta-mu2)/(s + c*tanh(wrap(theta-mu2)/q)))^2) + h*cos(theta-phi)"),
    "idea_35": (["b", "a1", "a2", "m", "k", "r", "s", "h", "phi"],
        "b + a1*exp(k*(cos(wrap(theta-m))-1))*(1 + r*tanh(wrap(theta-m)/s))"
        f" + a2*exp(k*(cos(wrap(theta-m-{_P}))-1))*(1 - r*tanh(wrap(theta-m-{_P})/s)) + h*cos(theta-phi)"),
    "idea_132": (["b", "c", "h", "A1", "A2", "m", "d1", "d2", "w1", "w2"],
        "b + c*cos(2*theta - h) + 4*A1/(exp(wrap(theta-m-d1)/w1) + exp(-wrap(theta-m-d1)/w1))^2"
        f" + 4*A2/(exp(wrap(theta-m-{_P}-d2)/w2) + exp(-wrap(theta-m-{_P}-d2)/w2))^2"),
    "idea_138": (["b", "a1", "a2", "mu1", "mu2", "s", "k", "h", "phi"],
        "b + a1*exp(-0.5*(wrap(theta-mu1)/(s*exp(k*sin(wrap(theta-mu1)))))^2)"
        " + a2*exp(-0.5*(wrap(theta-mu2)/(s*exp(-k*sin(wrap(theta-mu2)))))^2) + h*cos(theta-phi)"),
    "idea_60": (["b", "a1", "a2", "m", "s1", "s2", "ar", "mr", "dr", "sr"],
        f"b + a1*exp(-0.5*(wrap(theta-m)/s1)^2) + a2*exp(-0.5*(wrap(theta-m-{_P})/s2)^2)"
        " + ar*exp(-0.5*((wrap(theta-mr)-dr)/sr)^2)"),
    "idea_37": (["b", "a1", "a2", "m", "s", "p", "r", "w", "h", "phi"],
        "b + a1/(1 + (2*sin(abs(wrap(theta-m))/2)/s)^p)*(1 + r*tanh(sin(wrap(theta-m))/w))"
        f" + a2/(1 + (2*sin(abs(wrap(theta-m-{_P}))/2)/s)^p)*(1 - r*tanh(sin(wrap(theta-m-{_P}))/w))"
        " + h*cos(theta-phi)"),
}  # fmt: skip
MODELS = {
    eq: sf.compile(src, variables=["theta"], params=names) for eq, (names, src) in EQUATIONS.items()
}

# The paper model with widths and exponents on a log scale (w = exp(l), p = exp(lp)): every
# value is positive, and a Gaussian population prior on the log scale makes sense. Used for the
# empirical-Bayes comparison only.
PAPER_LOG = sf.compile(
    "b + a1*exp(-0.5*(abs(wrap(theta-m))/exp(l1l + (l1r-l1l)*step(wrap(theta-m))))^exp(lp1))"
    " + a2*exp(-0.5*(abs(wrap(theta-m-pi-dlt))/exp(l2l + (l2r-l2l)*step(wrap(theta-m-pi-dlt))))^exp(lp2))",
    variables=["theta"],
    params=["b", "a1", "a2", "m", "l1l", "l1r", "l2l", "l2r", "lp1", "lp2", "dlt"],
)

# Bounds on the paper model, as in the original analysis's clips
P_LO, P_HI, W_LO, W_HI = 0.1, 4.0, 0.1, 2 * np.pi
SHAPE_BOUNDS = {"p1": (P_LO, P_HI), "p2": (P_LO, P_HI),
                **{w: (W_LO, W_HI) for w in ["w1l", "w1r", "w2l", "w2r"]}}  # fmt: skip
SIGN_BOUNDS = {**SHAPE_BOUNDS, "b": (0, None), "a1": (0, None), "a2": (0, None)}


def guess(theta, y, bins=16):
    """(baseline, peak-1 height, peak-2 height, preferred angle) from smoothed binned means."""
    idx = np.minimum((np.mod(theta, 2 * np.pi) / (2 * np.pi) * bins).astype(int), bins - 1)
    means = np.array([y[idx == k].mean() if np.any(idx == k) else np.nan for k in range(bins)])
    means = np.where(np.isfinite(means), means, np.nanmean(means))
    sm = (np.roll(means, 1) + 2 * means + np.roll(means, -1)) / 4
    k = int(np.argmax(sm))
    b = max(sm.min(), 0.0)
    a1 = max(sm[k] - b, 1e-3)
    a2 = max(sm[(k + bins // 2) % bins] - b, 0.05 * a1)
    return b, a1, a2, (k + 0.5) * 2 * np.pi / bins


def start(eq, theta, y, p_start=2.0):
    """Starting parameters for equation `eq`: the guess above, with every extra parameter
    neutral (skews 0, widths about 0.5 rad). `p_start` is the paper model's starting exponent."""
    b, a1, a2, m = guess(theta, y)
    s = 0.5
    v = dict(b=b, a1=a1, a2=a2, m=m, s=s, mu1=m, mu2=m + np.pi, r1=0, q1=0, kp=1, r2=0, q2=0, ko=1,
             g1=0, g2=0, w1l=s, w1r=s, w2l=s, w2r=s, p1=p_start, p2=p_start, dlt=0, c=0, q=1,
             h=0.05 * a1, phi=m, k=1 / s**2, r=0, A1=a1, A2=a2, d1=0, d2=0, w1=0.6 * s, w2=0.6 * s,
             s1=s, s2=s, ar=0.1 * a1, mr=m + np.pi / 2, dr=0, sr=s, p=2, w=1)  # fmt: skip
    if eq == "idea_132":
        v.update(c=0.05 * a1, h=2 * m)
    if eq == "idea_138":
        v.update(k=0)
    if eq == "idea_35":
        v.update(s=1)
    return np.array([v[n] for n in EQUATIONS[eq][0]], float)


# ---------------------------------------------------------------------------------------------
# 3. fitting
# ---------------------------------------------------------------------------------------------


@dataclass
class Settings:
    lm_budget_ms: float = 300  # per fit; LM normally converges well inside this
    adam_lr: float = 1e-2  # symbfitrs' default 1e-3 barely moves in a few thousand steps here
    adam_steps: int = 3000
    adam_budget_ms: float = 4000
    threads: int | None = None  # None = every core


def solver_options(method: str, S: Settings) -> dict:
    if method == "lm":
        return dict(budget_ms=S.lm_budget_ms)
    return dict(method="adam", lr=S.adam_lr, max_steps=S.adam_steps, budget_ms=S.adam_budget_ms)


def cached(path: Path, compute):
    """Return the pickled result at `path` if it exists; otherwise compute it, save it, return it.
    Delete the file to recompute."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    t = time.time()
    out = compute()
    print(f"computed {path.name} in {time.time() - t:.0f} s")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        with pending.open("wb") as fh:
            pickle.dump(out, fh)
        pending.replace(path)
    return out


def fit_split_halves(D: Data, S: Settings, method: str, eqs=None, bounds=None, p_start=2.0):
    """Fit every equation in `eqs` to both halves of every cell. Returns {(cell, half, eq): FitResult}."""
    eqs = list(eqs or MODELS)
    jobs, keys = [], []
    for k in range(len(D.cells)):
        for h, idx in enumerate(D.halves[k]):
            for eq in eqs:
                p0 = start(eq, D.theta[idx], D.Y[k, idx], p_start)
                jobs.append((MODELS[eq], D.theta[idx], D.Y[k, idx], p0))
                keys.append((k, h, eq))
    res = sf.Pool(S.threads).fit_many(
        jobs, bounds=bounds, progress=False, **solver_options(method, S)
    )
    return dict(zip(keys, res, strict=True))


def fit_multistart(D: Data, S: Settings, cells, n_starts: int, seed: int, spread=0.3):
    """LM fits of every equation to all trials of each cell in `cells`, from the guess plus
    `n_starts - 1` random perturbations of it (each parameter moved by `spread` × its scale)."""
    rng = np.random.default_rng(seed)
    jobs, keys = [], []
    for k in cells:
        for eq, m in MODELS.items():
            p0 = start(eq, D.theta, D.Y[k])
            scale = np.maximum(np.abs(p0), 0.1)
            P0 = np.vstack(
                [p0]
                + [p0 + spread * scale * rng.standard_normal(p0.size) for _ in range(n_starts - 1)]
            )
            jobs.append((m, D.theta, D.Y[k], P0))
            keys.append((k, eq))
    res = sf.Pool(S.threads).fit_many(jobs, budget_ms=S.lm_budget_ms * n_starts, progress=False)
    return dict(zip(keys, res, strict=True))


def fit_paper_eb(D: Data, S: Settings, p_start=2.0):
    """The paper model with an empirical-Bayes population prior, fitted separately to all
    A halves and all B halves. Each cell is rotated so its guessed preferred angle is 0 (one
    starting point serves every cell). Returns {(cell, half): (params in `paper` order, shift)}."""
    out = {}
    for h in (0, 1):
        curves, shifts = [], []
        for k in range(len(D.cells)):
            idx = D.halves[k][h]
            m0 = guess(D.theta[idx], D.Y[k, idx])[3]
            curves.append((np.mod(D.theta[idx] - m0, 2 * np.pi), D.Y[k, idx]))
            shifts.append(m0)
        g = np.median([guess(x, y)[:3] for x, y in curves], axis=0)
        p0 = [g[0], g[1], g[2], 0.0, *[np.log(0.5)] * 4, np.log(p_start), np.log(p_start), 0.0]
        eb = sf.empirical_bayes(PAPER_LOG, curves, variables=["theta"], p0=p0,
                                budget_ms=S.lm_budget_ms, threads=S.threads)  # fmt: skip
        for k, (P, m0) in enumerate(zip(eb.params, shifts, strict=True)):
            b, a1, a2, m, l1l, l1r, l2l, l2r, lp1, lp2, dlt = P
            out[(k, h)] = np.array(
                [b, a1, a2, m + m0, *np.exp([l1l, l1r, l2l, l2r, lp1, lp2]), dlt]
            )
    return out


# ---------------------------------------------------------------------------------------------
# 4. scoring
# ---------------------------------------------------------------------------------------------

GRID = np.linspace(0, 2 * np.pi, 360, endpoint=False)  # 1° grid for comparing curves


def circ_deg(a, b):
    """Absolute angular difference in degrees, 0 to 180."""
    return np.degrees(np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))))


def histogram_error(D: Data, k: int, train, test, bins=32):
    """MSE on `test` trials of a 32-bin histogram of means built on `train` trials: the
    nonparametric reference every equation is compared with."""

    def j(idx):
        return np.minimum((D.theta[idx] / (2 * np.pi) * bins).astype(int), bins - 1)

    means = np.bincount(j(train), D.Y[k, train], bins) / np.maximum(
        np.bincount(j(train), minlength=bins), 1
    )
    return np.mean((means[j(test)] - D.Y[k, test]) ** 2)


def split_half_scores(D: Data, model, pa, pb, k):
    """Scores for one cell from its half-A parameters `pa` and half-B parameters `pb`:
    held-out error ÷ histogram's, curve disagreement, preferred-direction shift (degrees)."""
    A, B = D.halves[k]
    test = (np.mean((model.predict(D.theta[B], pa) - D.Y[k, B]) ** 2)
            + np.mean((model.predict(D.theta[A], pb) - D.Y[k, A]) ** 2)) / 2  # fmt: skip
    ref = (histogram_error(D, k, A, B) + histogram_error(D, k, B, A)) / 2
    ca, cb = model.predict(GRID, pa), model.predict(GRID, pb)
    if not (np.isfinite(ca).all() and np.isfinite(cb).all()):
        return dict(heldout=test / ref, curve_dis=np.nan, pref_shift=np.nan)
    return dict(heldout=test / ref,
                curve_dis=np.sqrt(np.mean((ca - cb) ** 2)) / np.std((ca + cb) / 2),
                pref_shift=circ_deg(GRID[np.argmax(ca)], GRID[np.argmax(cb)]))  # fmt: skip


def score_split_halves(D: Data, fits: dict, method: str) -> pd.DataFrame:
    """One row per (cell, equation): training error, held-out error ÷ histogram's, curve
    disagreement and preferred-direction shift between halves, and how each fit ended."""
    rows = []
    for (k, h, eq), fa in fits.items():
        if h:
            continue
        fb = fits[(k, 1, eq)]
        rows.append(dict(cell=k, eq=eq, method=method, n_params=len(MODELS[eq].params),
                         train=(fa.loss + fb.loss) / 2, status_a=fa.status, status_b=fb.status,
                         **split_half_scores(D, MODELS[eq], fa.params, fb.params, k)))  # fmt: skip
    df = pd.DataFrame(rows)
    df["vs_best"] = df.heldout / df.groupby("cell").heldout.transform("min")
    return df


def equation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-equation medians across cells, in plain words."""
    best = df.loc[df.groupby("cell").heldout.idxmin()]["eq"].value_counts()
    t = df.groupby("eq").agg(**{
        "parameters": ("n_params", "first"),
        "held-out error ÷ histogram": ("heldout", "median"),
        "curve disagreement": ("curve_dis", "median"),
        "pref. direction moves >10° (% cells)": ("pref_shift", lambda s: 100 * (s > 10).mean()),
    })  # fmt: skip
    t.insert(2, "best on (% cells)", 100 * best.reindex(t.index).fillna(0) / df.cell.nunique())
    return t.sort_values("held-out error ÷ histogram")


def score_multistart(multi: dict, tol=1e-3) -> pd.DataFrame:
    """Per (cell, equation): share of starts reaching the best loss (within `tol`, relative),
    whether the guess start did, and among the starts at the best loss, how far the parameters
    and the curves differ (relative to their scale)."""
    rows = []
    for (k, eq), r in multi.items():
        L, P = r.start_losses, r.start_params
        good = np.isfinite(L) & (np.nanmin(L) * (1 + tol) >= L)
        curves = np.array([MODELS[eq].predict(GRID, p) for p in P[good]])
        several = good.sum() > 1
        rows.append(dict(cell=k, eq=eq, reach_best=good.mean(), guess_ok=bool(good[0]),
                         param_spread=np.max(np.ptp(P[good], 0) / np.maximum(np.abs(P[good]).max(0), 1e-3)) if several else 0.0,
                         curve_spread=np.sqrt(np.mean(np.ptp(curves, 0) ** 2)) / np.std(curves[0]) if several else 0.0))  # fmt: skip
    return pd.DataFrame(rows)


def multistart_table(ms: pd.DataFrame) -> pd.DataFrame:
    return ms.groupby("eq").agg(**{
        "starts reaching best (%)": ("reach_best", lambda s: 100 * s.median()),
        "guess reaches best (% cells)": ("guess_ok", lambda s: 100 * s.mean()),
        "same curve, different params (% cells)": ("param_spread", lambda s: 100 * (s > 0.1).mean()),
        "curve spread at best": ("curve_spread", "median"),
    })  # fmt: skip


PAPER = MODELS["paper"]
_iP = {n: i for i, n in enumerate(PAPER.params)}
MIN_AMP_RATIO, P_REPRO_TOL = 0.1, 0.5


def exponent_scores(pa, pb):
    """Compare the paper model's exponents between halves, as in the original analysis: both
    peaks must be real in both halves (weaker amplitude ≥ 10% of the stronger) and each p must
    agree within 0.5. Peaks are paired by their centres first."""

    def get(P):
        return (
            P[_iP["m"]],
            np.array([P[_iP["a1"]], P[_iP["a2"]]]),
            np.array([P[_iP["p1"]], P[_iP["p2"]]]),
        )

    ma, Aa, pa_ = get(pa)
    mb, Ab, pb_ = get(pb)
    if np.cos(ma - mb) < 0:  # B's peak 1 sits on A's peak 2: swap B's labels
        Ab, pb_ = Ab[::-1], pb_[::-1]

    def dbl(a):
        return np.abs(a).min() / max(np.abs(a).max(), 1e-12) >= MIN_AMP_RATIO

    is_double = dbl(Aa) and dbl(Ab)
    ps = np.r_[pa_, pb_]
    return dict(double=is_double, p_dis=np.abs(pa_ - pb_).max(),
                p_reproducible=is_double and bool((np.abs(pa_ - pb_) <= P_REPRO_TOL).all()),
                min_p=((pa_ + pb_) / 2).min(), p_outside=np.mean((ps < P_LO) | (ps > P_HI)),
                p_on_bound=np.mean(np.isclose(ps, P_LO) | np.isclose(ps, P_HI)),
                neg_amp=bool((Aa < 0).any() or (Ab < 0).any()))  # fmt: skip


def score_paper(D: Data, params: dict, label: str) -> pd.DataFrame:
    """Split-half and exponent scores for paper-model parameters {(cell, half): params}."""
    rows = []
    for k in range(len(D.cells)):
        pa, pb = params[(k, 0)], params[(k, 1)]
        rows.append(
            dict(
                cell=k,
                variant=label,
                **split_half_scores(D, PAPER, pa, pb, k),
                **exponent_scores(pa, pb),
            )
        )
    return pd.DataFrame(rows)


def paper_table(pdf: pd.DataFrame) -> pd.DataFrame:
    return pdf.groupby("variant", sort=False).agg(**{
        "held-out error ÷ histogram": ("heldout", "median"),
        "curve disagreement": ("curve_dis", "median"),
        "pref. moves >10° (% cells)": ("pref_shift", lambda s: 100 * (s > 10).mean()),
        "p outside 0.1–4 (%)": ("p_outside", lambda s: 100 * s.mean()),
        "p on a bound (%)": ("p_on_bound", lambda s: 100 * s.mean()),
        "negative amplitude (% cells)": ("neg_amp", lambda s: 100 * s.mean()),
        "p reproducible (% cells)": ("p_reproducible", lambda s: 100 * s.mean()),
    })  # fmt: skip


# ---------------------------------------------------------------------------------------------
# 5. early stopping
# ---------------------------------------------------------------------------------------------

PATIENCE = np.arange(0, 501, 50)  # extra steps that validation set 2 may add


def _early_stop_one(theta, y, p0, bounds, S: Settings, seed):
    """Adam with validation-based early stopping, following the original analysis:
    hold out 20% of the trials as validation set 1 and 20% as validation set 2, run Adam on the
    other 60% and record every step; pick the step with the lowest validation-1 error, let
    validation 2 add 0-500 extra steps, then refit on all the trials for that many steps."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(theta.size)
    n = theta.size // 5
    v2, v1, tr = idx[:n], idx[n : 2 * n], idx[2 * n :]
    r = PAPER.fit(theta[tr], y[tr], p0=p0, bounds=bounds, trace=True, method="adam", lr=S.adam_lr,
                  max_steps=S.adam_steps, budget_ms=10 * S.adam_budget_ms)  # fmt: skip
    T = r.trace
    l1 = np.array([np.mean((PAPER.predict(theta[v1], p) - y[v1]) ** 2) for p in T])
    best = int(np.argmin(l1))
    cand = np.minimum(best + PATIENCE, len(T) - 1)
    l2 = [np.mean((PAPER.predict(theta[v2], T[c]) - y[v2]) ** 2) for c in cand]
    steps = int(cand[int(np.argmin(l2))])
    if steps == 0:
        return np.asarray(p0, float), 0
    f = PAPER.fit(theta, y, p0=p0, bounds=bounds, method="adam", lr=S.adam_lr, max_steps=steps,
                  budget_ms=10 * S.adam_budget_ms)  # fmt: skip
    return f.params, steps


def fit_paper_early_stopping(D: Data, S: Settings, p_start=2.0, bounds=SHAPE_BOUNDS):
    """Early-stopped Adam fits of the paper model to both halves of every cell, in parallel
    (one process per core). Returns {(cell, half): (params, steps)}."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = {}
    for k in range(len(D.cells)):
        for h, idx in enumerate(D.halves[k]):
            th, y = D.theta[idx], D.Y[k, idx]
            jobs[(k, h)] = (th, y, start("paper", th, y, p_start), bounds, S, 1000 * k + h)
    with ThreadPoolExecutor(S.threads) as ex:  # symbfitrs releases the GIL while fitting
        futs = {key: ex.submit(_early_stop_one, *args) for key, args in jobs.items()}
        return {key: f.result() for key, f in futs.items()}


# ---------------------------------------------------------------------------------------------
# 6. plots
# ---------------------------------------------------------------------------------------------

SOLVER_COLOURS = {"lm": "#1f77b4", "adam": "#ff7f0e"}


def _binned(theta, y, bins=32):
    j = np.minimum((theta / (2 * np.pi) * bins).astype(int), bins - 1)
    return (np.arange(bins) + 0.5) * 360 / bins, np.bincount(j, y, bins) / np.maximum(
        np.bincount(j, minlength=bins), 1
    )


def plot_example_cells(D: Data, ks):
    """Raw single-trial responses (grey) and their 32-bin means (black) for a few cells."""
    fig, axes = plt.subplots(1, len(ks), figsize=(4 * len(ks), 3.2), sharey=True)
    for ax, k in zip(axes, ks, strict=True):
        ax.scatter(np.degrees(D.theta), D.Y[k], s=2, alpha=0.15, color="0.5", rasterized=True)
        ax.plot(*_binned(D.theta, D.Y[k]), "k-", lw=2)
        ax.set_title(f"cell {D.cells[k]}")
        ax.set_xlabel("grating direction (°)")
        ax.set_xticks([0, 90, 180, 270, 360])
    axes[0].set_ylabel("response (scaled)")
    plt.tight_layout()
    plt.show()


def plot_split_half_example(D: Data, fits: dict, k: int, eqs=("double_gaussian", "paper")):
    """One cell: each half's binned data and the curve fitted to it, one panel per equation."""
    fig, axes = plt.subplots(1, len(eqs), figsize=(6 * len(eqs), 3.8), sharey=True)
    for ax, eq in zip(axes, eqs, strict=True):
        for h, (c, name) in enumerate([("tab:purple", "half A"), ("tab:green", "half B")]):
            idx = D.halves[k][h]
            ax.plot(*_binned(D.theta[idx], D.Y[k, idx]), "o", color=c, alpha=0.5, ms=4)
            ax.plot(
                np.degrees(GRID),
                MODELS[eq].predict(GRID, fits[(k, h, eq)].params),
                color=c,
                lw=2.5,
                label=f"fitted to {name}",
            )
        s = split_half_scores(D, MODELS[eq], fits[(k, 0, eq)].params, fits[(k, 1, eq)].params, k)
        ax.set_title(
            f"{eq} ({len(MODELS[eq].params)} parameters)\ncurve disagreement {s['curve_dis']:.2f}, "
            f"preferred direction moves {s['pref_shift']:.0f}°",
            fontsize=10,
        )
        ax.set_xlabel("grating direction (°)")
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.legend(fontsize=8)
    axes[0].set_ylabel("response (dots: 32-bin means)")
    plt.tight_layout()
    plt.show()


def plot_accuracy_vs_consistency(table: pd.DataFrame, highlight=("double_gaussian",)):
    """One point per equation: held-out error (x) against split-half curve disagreement (y)."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x, y = table["held-out error ÷ histogram"], table["curve disagreement"]
    ax.scatter(x, y, s=30 * table["parameters"], color="0.6", alpha=0.7, edgecolor="k")
    for eq in table.index:
        ax.annotate(
            f"{eq} ({table.loc[eq, 'parameters']})",
            (x[eq], y[eq]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold" if eq in highlight else "normal",
        )
    ax.set_xlabel("held-out error ÷ histogram's  (← predicts better)")
    ax.set_ylabel("curve disagreement between halves  (↓ more reproducible)")
    ax.set_title("Accuracy vs reproducibility (median over cells; marker size = parameters)")
    plt.tight_layout()
    plt.show()


def plot_per_cell(df: pd.DataFrame, order):
    """Per-cell spread: held-out error relative to each cell's best equation, and preferred-direction shift."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, col, lab, lim in [
        (axes[0], "vs_best", "held-out error ÷ best equation's for that cell", (0.998, 1.06)),
        (axes[1], "pref_shift", "preferred-direction shift between halves (°)", (0, 40)),
    ]:
        data = [df[df["eq"] == eq][col].dropna() for eq in order]
        ax.boxplot(data, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#cfe2f3"))
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=45, ha="right")
        ax.set_ylim(*lim)
        ax.set_title(lab, fontsize=10)
    axes[1].axhline(10, color="k", ls=":", lw=1)
    plt.tight_layout()
    plt.show()


def plot_multistart(table: pd.DataFrame):
    """Bars: share of starts reaching the best loss, and share of cells where the guess start did."""
    t = table.sort_values("starts reaching best (%)")
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(t))
    ax.barh(
        y - 0.2,
        t["starts reaching best (%)"],
        0.4,
        label="starts reaching the best fit (median %)",
        color="#9ecae1",
    )
    ax.barh(
        y + 0.2,
        t["guess reaches best (% cells)"],
        0.4,
        label="cells where the guess start reaches it (%)",
        color="#3182bd",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.set_xlim(0, 100)
    ax.axvline(50, color="k", ls=":", lw=1)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_solver_gap(df: pd.DataFrame):
    """Histogram of Adam's training error ÷ LM's, from the same start on the same data."""
    piv = df.pivot_table(index=["cell", "eq"], columns="method", values="train")
    r = np.log10(piv.adam / piv.lm)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(np.clip(r, -0.03, 0.03), bins=np.linspace(-0.03, 0.03, 61), color="0.5")
    ax.axvline(0, color="k")
    ax.set_xlabel(
        "log₁₀(Adam's training error ÷ LM's)   ← Adam better | LM better →  (clipped at ±0.03 ≈ ±7%)"
    )
    ax.set_ylabel("cell × equation fits")
    plt.tight_layout()
    plt.show()


def plot_paper_variants(pdf: pd.DataFrame, colours: dict):
    """Exponent agreement between halves, and min(p₁, p₂) of the reproducible cells, per variant."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for v, c in colours.items():
        sub = pdf[pdf.variant == v]
        axes[0].hist(
            np.clip(sub.p_dis, 0, 4),
            bins=np.linspace(0, 4, 21),
            histtype="step",
            lw=2,
            color=c,
            label=v,
        )
        rep = sub[sub.p_reproducible]
        axes[1].hist(
            rep.min_p,
            bins=np.linspace(0, P_HI, 15),
            histtype="step",
            lw=2,
            color=c,
            label=f"{v}: n = {len(rep)}, median {rep.min_p.median():.2f}",
        )
    axes[0].axvline(P_REPRO_TOL, color="k", ls="--", lw=1)
    axes[0].set_xlabel("largest |p(half A) − p(half B)|  (clipped at 4; dashed: 0.5 tolerance)")
    axes[0].set_ylabel("cells")
    axes[1].axvline(2, color="k", ls=":", lw=1)
    axes[1].set_xlabel("min(p₁, p₂), cells with reproducible exponents  (dotted: Gaussian)")
    for ax in axes:
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_start_sensitivity(sens: pd.DataFrame, colours: dict):
    """Median fitted min(p₁, p₂) against the starting exponent, one line per method."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v, c in colours.items():
        s = sens[sens.variant == v].groupby("p_start").min_p.median()
        ax.plot(s.index, s.values, "o-", color=c, lw=2, label=v)
    lim = [1.3, 3.2]
    ax.plot(lim, lim, "k:", lw=1, label="fit = start (data ignored)")
    ax.set_xlabel("starting exponent p₀")
    ax.set_ylabel("median fitted min(p₁, p₂) over cells")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------------------------
# 7. parameter reliability and confidence intervals
# ---------------------------------------------------------------------------------------------


def dg_quantities(P):
    """Double Gaussian parameters as quantities that sign flips and label swaps cannot change."""
    b, a1, a2 = P[0], P[1], P[2]
    strong = np.argmax([a1, a2])
    return {"preferred direction": np.mod(P[3] + np.pi * strong, 2 * np.pi), "width |s|": abs(P[4]),
            "peak ratio (weak ÷ strong)": min(a1, a2) / max(a1, a2, 1e-12), "strong-peak amplitude": max(a1, a2),
            "baseline": b}  # fmt: skip


def paper_quantities(P):
    """Bounded paper-model parameters as label-free quantities: the stronger peak's direction,
    exponent and mean width, the weaker peak's exponent, and the peak ratio."""
    q = dict(zip(PAPER.params, P, strict=True))
    strong = 0 if q["a1"] >= q["a2"] else 1
    p = (q["p1"], q["p2"])
    w = ((abs(q["w1l"]) + abs(q["w1r"])) / 2, (abs(q["w2l"]) + abs(q["w2r"])) / 2)
    return {"preferred direction": np.mod(q["m"] + (np.pi + q["dlt"]) * strong, 2 * np.pi),
            "strong-peak exponent": p[strong], "weak-peak exponent": p[1 - strong],
            "strong-peak width": w[strong], "peak ratio (weak ÷ strong)": min(q["a1"], q["a2"]) / max(q["a1"], q["a2"], 1e-12),
            "baseline": q["b"]}  # fmt: skip


def parameter_reliability(params: dict, quantities, n_cells: int) -> pd.DataFrame:
    """Split-half reliability of each quantity across cells, from {(cell, half): params}:
    Spearman correlation between the half-A and half-B values (1 = cells keep their ranking),
    and the median difference between halves relative to the spread across cells (0 = identical)."""
    A = pd.DataFrame([quantities(params[(k, 0)]) for k in range(n_cells)])
    B = pd.DataFrame([quantities(params[(k, 1)]) for k in range(n_cells)])
    rows = {}
    for col in A:
        if col == "preferred direction":
            d = circ_deg(A[col], B[col])
            rows[col] = {"rank agreement between halves (Spearman)": np.nan,
                         "median half-A vs half-B difference": f"{np.median(d):.1f}°",
                         "cells with difference > 10° / > 25% of the cell-to-cell spread": f"{100 * np.mean(d > 10):.0f}%"}  # fmt: skip
            continue
        spread = np.subtract(*np.percentile(np.r_[A[col], B[col]], [75, 25]))
        rel = np.abs(A[col] - B[col]) / spread
        rows[col] = {"rank agreement between halves (Spearman)": A[col].rank().corr(B[col].rank()),
                     "median half-A vs half-B difference": f"{np.median(rel):.2f} × spread",
                     "cells with difference > 10° / > 25% of the cell-to-cell spread": f"{100 * np.mean(rel > 0.25):.0f}%"}  # fmt: skip
    return pd.DataFrame(rows).T


def bootstrap_paper(D: Data, S: Settings, n_boot: int, seed: int, p_starts=(1.5, 2.0, 3.0)):
    """Refit the bounded paper model to `n_boot` resamples (with replacement) of each cell's
    trials, each from three starting exponents, keeping the best. Returns {cell: (n_boot, 11)}."""
    rng = np.random.default_rng(seed)
    jobs, keys = [], []
    for k in range(len(D.cells)):
        for _ in range(n_boot):
            idx = rng.integers(0, D.theta.size, D.theta.size)
            th, y = D.theta[idx], D.Y[k, idx]
            jobs.append((PAPER, th, y, np.vstack([start("paper", th, y, p) for p in p_starts])))
            keys.append(k)
    res = sf.Pool(S.threads).fit_many(
        jobs, bounds=SHAPE_BOUNDS, budget_ms=3 * S.lm_budget_ms, progress=False
    )
    out = {k: [] for k in range(len(D.cells))}
    for k, r in zip(keys, res, strict=True):
        out[k].append(r.params)
    return {k: np.array(v) for k, v in out.items()}


def paper_eb_all(D: Data, S: Settings):
    """The paper model with a population prior, fitted to all trials of every cell (log widths
    and exponents; cells rotated to their guessed preferred angle). Returns the EmpiricalBayesResult."""
    curves = []
    for k in range(len(D.cells)):
        m0 = guess(D.theta, D.Y[k])[3]
        curves.append((np.mod(D.theta - m0, 2 * np.pi), D.Y[k]))
    g = np.median([guess(x, y)[:3] for x, y in curves], axis=0)
    p0 = [g[0], g[1], g[2], 0.0, *[np.log(0.5)] * 4, np.log(2.0), np.log(2.0), 0.0]
    return sf.empirical_bayes(
        PAPER_LOG, curves, variables=["theta"], p0=p0, budget_ms=S.lm_budget_ms, threads=S.threads
    )


def exponent_intervals(boot: dict, eb) -> pd.DataFrame:
    """Per cell: 95% interval for the stronger peak's exponent from the bootstrap, and from the
    population-prior posterior (lp ± 1.96 sd, exponentiated); whether the peak is clearly double."""
    names = list(PAPER_LOG.params)
    rows = []
    for k, Pb in boot.items():
        q = pd.DataFrame([paper_quantities(P) for P in Pb])
        e = eb.params[k]
        strong = 0 if e[1] >= e[2] else 1
        j = names.index("lp1" if strong == 0 else "lp2")
        sd = np.sqrt(eb.posterior_cov[k][j, j])
        rows.append(dict(cell=k,
                         boot_lo=q["strong-peak exponent"].quantile(0.025), boot_hi=q["strong-peak exponent"].quantile(0.975),
                         boot_on_bound=np.mean(np.isclose(q["strong-peak exponent"], P_LO) | np.isclose(q["strong-peak exponent"], P_HI)),
                         eb_p=np.exp(e[j]), eb_lo=np.exp(e[j] - 1.96 * sd), eb_hi=np.exp(e[j] + 1.96 * sd),
                         double=q["peak ratio (weak ÷ strong)"].median() >= MIN_AMP_RATIO))  # fmt: skip
    return pd.DataFrame(rows)


def interval_table(iv: pd.DataFrame) -> pd.DataFrame:
    """How many cells each method can make a confident claim about."""
    out = {}
    for name, lo, hi in [
        ("bootstrap (LM, 3 starts)", "boot_lo", "boot_hi"),
        ("population prior", "eb_lo", "eb_hi"),
    ]:
        w = iv[hi] - iv[lo]
        out[name] = {"median 95% interval width": np.median(w),
                     "cells with interval narrower than 0.5 (%)": 100 * np.mean(w < 0.5),
                     "p confidently < 2 (%)": 100 * np.mean(iv[hi] < 2),
                     "p confidently > 2 (%)": 100 * np.mean(iv[lo] > 2),
                     "interval includes 2 (%)": 100 * np.mean((iv[lo] <= 2) & (iv[hi] >= 2))}  # fmt: skip
    return pd.DataFrame(out).T


def plot_intervals(iv: pd.DataFrame):
    """Each cell's 95% interval for the stronger peak's exponent, bootstrap (left) and prior (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, (name, mid, lo, hi) in zip(axes, [("bootstrap (LM, 3 starts)", None, "boot_lo", "boot_hi"),
                                              ("population prior", "eb_p", "eb_lo", "eb_hi")], strict=True):  # fmt: skip
        o = iv.sort_values(hi).reset_index(drop=True)
        c = np.where(o[hi] < 2, "tab:blue", np.where(o[lo] > 2, "tab:red", "0.6"))
        ax.vlines(o.index, o[lo], o[hi], colors=c, lw=2)
        if mid:
            ax.scatter(o.index, o[mid], s=8, color="k", zorder=3)
        ax.axhline(2, color="k", ls=":", lw=1)
        ax.set_ylim(0, 4.2)
        ax.set_xlabel("cells, sorted by upper end of interval")
        ax.set_title(f"{name}: blue = confidently < 2, red = > 2, grey = includes 2", fontsize=10)
    axes[0].set_ylabel("stronger peak's exponent p (95% interval)")
    plt.tight_layout()
    plt.show()
