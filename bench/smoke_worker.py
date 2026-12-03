"""Minimal standalone worker for paired smoke evaluation across two symbfitrs installs.

Invoked with any Python environment that has ``symbfitrs`` and ``numpy`` installed (e.g. a
clean wheel venv for ``base`` vs ``HEAD``). Depends only on stdlib, ``numpy``, and
``symbfitrs`` so the repo tree never shadows the installed wheel.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import symbfitrs as sf


def run_fits(problems_path: Path, budgets: list[float], seed: int) -> dict:
    doc = json.loads(problems_path.read_text())
    probs = []
    models = {}
    for pb in doc["problems"]:
        key = (pb["expr"], tuple(pb["variables"]), tuple(pb["params"]))
        if key not in models:
            models[key] = sf.compile(*key)
        x = np.array(pb["x"], dtype=np.float64).reshape(len(pb["variables"]), -1)
        y = np.array(pb["y"], dtype=np.float64)
        w = None if pb["w"] is None else np.array(pb["w"], dtype=np.float64)
        probs.append((pb, models[key], x, y, w))

    jobs = [(i, s) for i, (pb, *_) in enumerate(probs) for s in range(len(pb["starts"]))]
    perm = np.random.default_rng(seed).permutation(len(jobs))
    jobs = [jobs[k] for k in perm]

    pool = sf.Pool(threads=1)
    if probs:
        pb0, m0, x0, y0, w0 = probs[0]
        pool.fit_many([(m0, x0, y0, pb0["starts"][0][1], w0)], budget_ms=5.0, progress=False)

    deadline = max(budgets)
    spec = [
        (probs[i][1], probs[i][2], probs[i][3], probs[i][0]["starts"][s][1], probs[i][4])
        for i, s in jobs
    ]
    t0 = time.perf_counter()
    results = pool.fit_many(spec, budget_ms=deadline, progress=False)
    wall_s = time.perf_counter() - t0

    records = []
    for (i, s), r in zip(jobs, results, strict=True):
        pb, model, x, y, w = probs[i]
        denom = pb["denom"]
        with np.errstate(all="ignore"):
            res0 = model.predict(x, pb["starts"][s][1]) - y
            if w is not None:
                res0 = res0 * w
            loss0 = float(np.mean(res0 * res0) / denom)
        best = float(r.loss / denom) if np.isfinite(r.loss) else sys.float_info.max
        records.append(
            {
                "problem": pb["pid"],
                "start": pb["starts"][s][0],
                "loss0": loss0 if np.isfinite(loss0) else None,
                "status": "failure"
                if r.status in ("failure", "error")
                or not np.isfinite(r.loss)
                or not np.isfinite(r.params).all()
                else r.status,
                "elapsed_ms": float(r.time_ms),
                "best_loss": best,
                "n_nonfinite": int(r.n_nonfinite),
                "hist_t_ms": r.history_ms.tolist(),
                "hist_loss": (r.history_loss / denom).tolist(),
                **pb["record"],
            }
        )
    return {"wall_s": wall_s, "version": sf.__version__, "records": records}


def run_eb_smoke(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    m = sf.compile("a*exp(-k*x) + c")
    mu = np.array([2.0, 0.8, 0.5])
    sd = np.array([0.4, 0.2, 0.15])
    x = np.linspace(0.0, 4.0, 10)
    truth = mu + sd * rng.standard_normal((60, 3))
    curves = [(x, m.predict(x, t) + 0.15 * rng.standard_normal(x.size)) for t in truth]
    t0 = time.perf_counter()
    eb = sf.empirical_bayes(m, curves, p0=[1.0, 1.0, 0.0], budget_ms=20.0, threads=1, max_iter=30)
    wall_s = time.perf_counter() - t0

    eigvals = np.linalg.eigvalsh(eb.cov)
    ok = (
        bool(np.all(np.isfinite(eb.mean)))
        and bool(np.all(np.isfinite(eb.cov)))
        and bool(np.all(eigvals > 0))
        and bool(np.all(np.isfinite(eb.posterior_cov)))
        and bool(np.all(eb.sigma > 0))
        and int(eb.used.sum()) >= 2
    )
    ind = np.array([f.params for f in eb.independent])
    rmse_eb = float(np.sqrt(np.mean((eb.params - truth) ** 2)))
    rmse_ind = float(np.sqrt(np.mean((ind - truth) ** 2)))
    return {
        "ok": ok and rmse_eb < rmse_ind,
        "wall_s": wall_s,
        "rmse_eb": rmse_eb,
        "rmse_ind": rmse_ind,
        "converged": bool(eb.converged),
        "used": int(eb.used.sum()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budgets", default="1,5,10,25")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eb", action="store_true")
    args = ap.parse_args(argv)
    budgets = [float(x) for x in args.budgets.split(",") if x.strip()]
    doc = run_fits(args.problems, budgets, args.seed)
    if args.eb:
        doc["eb"] = run_eb_smoke(args.seed)
    args.out.write_text(json.dumps(doc))


if __name__ == "__main__":
    main()
