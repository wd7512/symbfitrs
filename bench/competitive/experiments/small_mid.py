"""Small models, p 9-32: the three map cells that had too little evidence.

The problem sets:

- dense recovery: the two dense R1 families that taxonomy.toml already places in the small dense
  row (``r1_small`` tanh_sin and rational), at p = 10, 16, 24, 32, seeds 0-4, n = 4p, noise-free.
  R1 found symbfitrs behind L-BFGS-B on both families at large p.
- dense best found: the same 40 problems with Gaussian noise of 0.1 x the signal RMS. Synthetic,
  not measured data.
- structured fixed reference, linear: every fixed relaxation-time impedance model with
  9 <= p <= 32 (7-10 RC terms, two measured spectra), against its weighted least-squares minimum.
- structured fixed reference, nonlinear: the free relaxation-time impedance models with p 10-22
  (4-10 RC terms) on noise-free spectra generated on the same measured frequencies (zero loss).

Dense problems start from R1's start and from a far one (an independent standard normal draw);
impedance problems from the suite's estimated and perturbed starts.

Fits use the sweep's protocol (independent 1 and 10 ms calls, scored at 10 ms). Every competitor
has exact derivatives. ``minpack_rs`` is MINPACK on closed-form residuals and Jacobians
(``small_mid_minpack``, a small Rust crate); ``minpack_rs_tape`` is the sweep's MINPACK on
symbfitrs' derivative tape, kept to show what that costs. Ceres, GSL and varpro run on the tape.
L-BFGS-B is SciPy with a hand-vectorised NumPy gradient, and is credited with the time of its
first iterate that passes the strict target. One core: run under ``taskset -c 0``.

    uv run --no-sync python -m bench.competitive.experiments.small_mid --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from bench import config
from bench.competitive import checkpoints
from bench.competitive.experiments.r1_dense import build_case
from bench.experiment import ImpedanceDataset
from bench.fitter.run import (
    FITTER,
    bench_package,
    bench_varpro_rs,
    ensure_binary,
    local_package,
    merge_records,
)
from bench.manifest import plan
from bench.metrics import reaches
from bench.models import SymbolicModel
from bench.problem import Problem
from bench.reference import Target
from bench.report import build_report
from bench.scoring import parameter_error
from bench.suites import impedance
from bench.suites.synthetic import recovery_margin
from bench.topology import cpu_topology

FAMILIES = ("tanh_sin", "rational")
PARAMS = (10, 16, 24, 32)
SEEDS = range(5)
NOISE = 0.1
RELAXATIONS = [7, 8, 9, 10]
FREE = [4, 5, 6, 7, 8, 9, 10]
BUDGETS_MS = [1.0, 10.0]
TAPE = ["ceres_rs_tight", "gslrs_lm", "varpro_rs", "minpack_rs"]  # bench/native
RENAME = {"minpack_rs": "minpack_rs_tape"}
CRATE = Path(__file__).with_name("small_mid_minpack")
ROOT = Path(__file__).resolve().parents[3]


def dense_problem(family: str, p: int, seed: int, noisy: bool) -> Problem:
    case = build_case(family, p, 4 * p, seed, deriv="numpy")  # numpy: data only, no model
    A = np.column_stack(case["cols"])
    h = p if family == "tanh_sin" else p // 2
    xs = [f"x{i}" for i in range(h)]

    def total(names):
        terms = [f"{x}*{a}" for x, a in zip(xs, names, strict=True)]
        while len(terms) > 1:  # balanced, so expression depth stays logarithmic
            terms = ["(" + "+".join(terms[i : i + 2]) + ")" for i in range(0, len(terms), 2)]
        return terms[0]

    if family == "tanh_sin":
        params = [f"a{i}" for i in range(p)]
        z = total(params)
        expr = f"tanh({z})+0.1*sin({z})"
    else:
        params = [f"u{i}" for i in range(h)] + [f"v{i}" for i in range(h)]
        expr = f"({total(params[:h])})/(1+({total(params[h:])})**2)"
    model = SymbolicModel(family, expr, params, xs, A)
    truth, y = case["truth"], model.predict(case["truth"])
    np.testing.assert_allclose(y, case["y"], rtol=1e-12, atol=1e-12)
    name = f"{family}_p{p}_s{seed}" + ("_noisy" if noisy else "")
    pb = Problem(
        pid=f"r1_small/{name}",
        dataset="r1_small",
        model_name=family,
        curve=name,
        model=model,
        y=y,
        starts={
            case["start"]: case["theta0"],
            "far": np.random.default_rng(
                np.random.SeedSequence([2, seed, p, FAMILIES.index(family)])
            ).standard_normal(p),
        },
    )
    if noisy:
        rng = np.random.default_rng(np.random.SeedSequence([1, seed, p, FAMILIES.index(family)]))
        pb.y = y + NOISE * np.sqrt(np.mean(y * y)) * rng.standard_normal(y.size)
    else:
        scale = np.maximum(np.abs(truth), 1.0)
        if (margin := recovery_margin(model, truth, scale, y)) <= 1:
            raise RuntimeError(f"{name}: parameters not identifiable ({margin:.3g})")
        pb.objective, pb.ref_loss, pb.generating_params = "recovery", 0.0, truth
        pb.param_scale, pb.source = scale, "Seeded synthetic generator"
    return pb


def free_problems(spec) -> list[Problem]:
    """Free relaxation times on the measured frequencies, with noise-free generated spectra."""
    out = []
    for i, name in enumerate(n for n in impedance.BLOBS if n.endswith(".csv")):
        f, z = impedance.read_source(spec.path / name)
        omega = 2 * np.pi * f
        x, measured, weights = impedance.stacked(omega / omega.max(), z)
        span = np.log(omega.max() / omega.min())
        sid = name.removesuffix("_pointwise.csv")
        for k in FREE:
            rng = np.random.default_rng(np.random.SeedSequence([config.SEED, k, i]))
            model = impedance.relaxation_model(x, k)

            def linear_fit(logs, y, w, model=model):  # OLS for the linear part at these times
                return impedance.conditional_start(model, y, w, logs, np.exp(logs))

            grid = (np.arange(k) + 0.5) * span / k
            # Generating values: jittered times, amplitudes fitted to the measured spectrum.
            truth = linear_fit(grid + rng.uniform(-0.3, 0.3, k) * span / k, measured, weights)
            y = model.predict(truth)
            half = len(y) // 2
            w = np.tile(1.0 / np.hypot(y[:half], y[half:]), 2)
            curve = f"{sid}_synthetic"
            out.append(
                Problem(
                    pid=f"{spec.name}/free_rc{k}/{curve}",
                    dataset=spec.name,
                    model_name=f"free_rc{k}",
                    curve=curve,
                    model=model,
                    y=y,
                    weights=w,
                    starts={
                        "estimate": linear_fit(grid, y, w),
                        "perturbed": linear_fit(grid + rng.uniform(-0.5, 0.5, k), y, w),
                    },
                    ref_loss=0.0,
                    objective="fixed",
                    source="Noise-free generated spectrum, zero loss",
                )
            )
    return out


def build_problems() -> list[Problem]:
    dense = [
        dense_problem(f, p, s, noisy)
        for noisy in (False, True)
        for f in FAMILIES
        for p in PARAMS
        for s in SEEDS
    ]
    spec = ImpedanceDataset(
        kind="impedance",
        path=ROOT / "bench" / "fixtures" / "impedance",
        relaxation_counts=RELAXATIONS,
    )
    measured = impedance.build(spec, np.random.default_rng(config.SEED))
    fixed = [pb for pb in measured if pb.model_name.startswith("fixed_")]
    return dense + fixed + free_problems(spec)


def closed_form(pb: Problem) -> tuple[str, np.ndarray]:
    """(kind, data columns) for the competitors that do not use symbfitrs' tape."""
    if pb.model_name in FAMILIES:
        return pb.model_name, pb.model.x
    if pb.model_name.startswith("free_"):
        return "voigt", pb.model.x
    return "linear", pb.model.jacobian(np.zeros(pb.model.p))  # the constant basis


def model_and_jacobian(kind: str, a: np.ndarray, t: np.ndarray):
    """Hand-vectorised NumPy twin of the Rust crate's residual model."""
    if kind == "linear":
        return a @ t, a
    if kind == "tanh_sin":
        z = a @ t
        h = np.tanh(z)
        return h + 0.1 * np.sin(z), (1 - h * h + 0.1 * np.cos(z))[:, None] * a
    if kind == "rational":
        h = len(t) // 2
        z1, z2 = a @ t[:h], a @ t[h:]
        d = 1 + z2 * z2
        return z1 / d, np.hstack([a / d[:, None], (-2 * z1 * z2 / d**2)[:, None] * a])
    x, u, v = a.T
    k = (len(t) - 2) // 2
    q = x[:, None] * np.exp(t[2 + k :])
    d = 1 + q * q
    top = u[:, None] - v[:, None] * q
    basis = top / d
    f = u * t[0] + v * x * t[1] + basis @ t[2 : 2 + k]
    dt = t[2 : 2 + k] * q * (-v[:, None] * d - top * 2 * q) / d**2
    return f, np.column_stack([u, v * x, basis, dt])


def check_closed_forms(problems: list[Problem]) -> None:
    """The hand-written models and Jacobians must be the benchmark's own, at every start."""
    for pb in problems:
        kind, a = closed_form(pb)
        for theta in pb.starts.values():
            f, j = model_and_jacobian(kind, a, theta)
            np.testing.assert_allclose(f, pb.model.predict(theta), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(j, pb.model.jacobian(theta), rtol=1e-7, atol=1e-7)


def jobs_of(problems: list[Problem]) -> list[tuple[Problem, str, float]]:
    jobs = [(pb, s, b) for pb in problems for s in pb.starts for b in BUDGETS_MS]
    order = np.random.default_rng(config.SEED).permutation(len(jobs))
    return [jobs[i] for i in order]


def record(pb, start, budget, solver, theta, elapsed, status, history=None) -> dict:
    finite = bool(np.isfinite(theta).all())
    loss = pb.loss_at(theta) if finite else None
    out = {
        "type": "fit",
        "problem": pb.pid,
        "solver": solver,
        "start": start,
        "budget_ms": budget,
        "status": status,
        "elapsed_ms": elapsed,
        "best_loss": loss if loss is not None and np.isfinite(loss) else None,
        "best_theta": theta.tolist() if finite else None,
    }
    return out if history is None else out | {"history": history}


def run_minpack(problems: list[Problem]) -> list[dict]:
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=CRATE, check=True)
    jobs, payload = jobs_of(problems), []
    for pb, start, budget in jobs:
        kind, a = closed_form(pb)
        w = np.ones(pb.m) if pb.weights is None else pb.weights
        payload.append(
            {
                "kind": kind,
                "columns": a.T.tolist(),
                "y": pb.y.tolist(),
                "w": w.tolist(),
                "start": pb.starts[start].tolist(),
                "budget_ms": budget,
            }
        )
    done = subprocess.run(
        [str(CRATE / "target" / "release" / "small-mid-minpack")],
        input=json.dumps({"jobs": payload}),
        capture_output=True,
        text=True,
        check=True,
        timeout=900,
    )
    return [
        record(pb, s, b, "minpack_rs", np.array(r["theta"], float), r["elapsed_ms"], r["status"])
        for (pb, s, b), r in zip(jobs, json.loads(done.stdout), strict=True)
    ]


class Late(Exception):
    pass


def run_l_bfgs(problems: list[Problem]) -> list[dict]:
    def fit(pb, start, budget):
        kind, a = closed_form(pb)
        w = np.ones(pb.m) if pb.weights is None else pb.weights
        history, t0 = [], time.perf_counter()

        def fg(theta):
            if (time.perf_counter() - t0) * 1e3 >= budget:
                raise Late
            f, j = model_and_jacobian(kind, a, theta)
            r = w * (f - pb.y)
            value = 0.5 * float(r @ r) / pb.m
            history.append(((time.perf_counter() - t0) * 1e3, value, theta.copy()))
            return value, j.T @ (w * r) / pb.m

        status = "converged"
        try:
            with np.errstate(all="ignore"):
                theta = minimize(
                    fg,
                    pb.starts[start],
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 10000, "maxfun": 100000, "ftol": 0.0, "gtol": 1e-15},
                ).x
        except Late:
            status = "deadline"
            theta = min(history, key=lambda h: h[1])[2] if history else pb.starts[start]
        elapsed = (time.perf_counter() - t0) * 1e3
        steps = [(t, th.tolist()) for t, _, th in history]
        return record(pb, start, budget, "scipy_l_bfgs", theta, elapsed, status, steps)

    fit(problems[0], next(iter(problems[0].starts)), 10.0)  # warm-up
    return [fit(*job) for job in jobs_of(problems)]


def first_hits(path: Path, problems: list[Problem]) -> None:
    """Credit L-BFGS-B with its first iterate that passes the strict target, if any is in time."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    schedule = {pb["problem"]: pb for pb in rows[0]["schedule"]}
    by_pid = {pb.pid: pb for pb in problems}
    best: dict[str, float] = {}
    for r in rows:
        if r["type"] == "fit" and r["best_loss"] is not None and r["elapsed_ms"] <= r["budget_ms"]:
            best[r["problem"]] = min(r["best_loss"], best.get(r["problem"], np.inf))
    for r in rows:
        if r["type"] != "fit" or r["solver"] != "scipy_l_bfgs":
            continue
        pb, meta = by_pid[r["problem"]], schedule[r["problem"]]
        target = Target.model_validate(meta["target"])
        tol = meta["tolerances"]["strict"]
        ref = target.fixed_loss if target.objective == "fixed" else best.get(pb.pid)
        for t, theta in r.pop("history"):
            theta = np.array(theta)
            if target.truth:
                theta = nearer_sign(pb, theta)
                passed = parameter_error(theta, target, **tol) <= 1
            else:
                loss = pb.loss_at(theta)
                passed = ref is not None and reaches(loss, ref, tol["atol"][0], tol["rtol"])
            if passed and t <= r["budget_ms"]:
                r.update(
                    elapsed_ms=t,
                    best_theta=theta.tolist(),
                    best_loss=pb.loss_at(theta),
                    status="converged",
                )
                break
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def nearer_sign(pb: Problem, theta: np.ndarray) -> np.ndarray:
    """The rational family is even in v: take the sign nearer the generator."""
    if pb.model_name != "rational" or pb.objective != "recovery":
        return theta
    t, h = pb.generating_params, pb.p // 2
    flipped = np.r_[theta[:h], -theta[h:]]
    return flipped if np.max(np.abs(flipped - t)) < np.max(np.abs(theta - t)) else theta


def same_curve(path: Path, problems: list[Problem]) -> None:
    by_pid = {pb.pid: pb for pb in problems}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        if r["type"] == "fit" and r.get("best_theta"):
            theta = np.array(r["best_theta"], float)
            r["best_theta"] = nearer_sign(by_pid[r["problem"]], theta).tolist()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_records(path: Path, header: dict, solver: str, fits: list[dict]) -> None:
    meta = header | {"type": "meta", "config": header["config"] | {"solvers": [solver]}}
    rows = [meta, *fits, {"type": "end", "completed": len(fits)}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def rename(path: Path, old: str, new: str) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        if r["type"] == "meta":
            r["config"]["solvers"] = [new]
        elif r["type"] == "fit" and r["solver"] == old:
            r["solver"] = new
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    from bench.fitter.export import export_problems

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    problems = build_problems()
    check_closed_forms(problems)
    roster = [FITTER, *(RENAME.get(x, x) for x in TAPE), "minpack_rs", "scipy_l_bfgs"]
    meta = {
        "experiment": "small_mid",
        "config": {"name": "small_mid", "budgets_ms": BUDGETS_MS, "solvers": roster},
    }
    problems_json = out / "problems.json"
    export_problems(problems, meta, problems_json)
    doc = json.loads(problems_json.read_text())
    if doc["meta"]["skipped"]:
        raise RuntimeError(f"not exported: {doc['meta']['skipped']}")
    binary = ensure_binary()
    header = doc["meta"] | {
        "roster": roster,
        "package": local_package()[1],
        "native_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cpu_topology": cpu_topology(),
        "schedule": plan(problems, doc["meta"]["run_id"])["schedule"],
    }
    doc["meta"] = header
    problems_json.write_text(json.dumps(doc))
    records = {s: out / f"records_{s}.jsonl" for s in roster}
    bench_package(problems_json, records[FITTER], BUDGETS_MS, 1, config.SEED)
    for solver in TAPE:
        name = RENAME.get(solver, solver)
        extra = ("--seed", str(config.SEED))
        bench_varpro_rs(problems_json, records[name], BUDGETS_MS, extra, solver=solver)
        if name != solver:
            rename(records[name], solver, name)
    for solver, run in (("minpack_rs", run_minpack), ("scipy_l_bfgs", run_l_bfgs)):
        write_records(records[solver], header, solver, run(problems))
    final = out / "records.jsonl"
    merge_records(header, [(records[s], [s]) for s in roster], final)
    same_curve(final, problems)
    first_hits(final, problems)
    build_report(final, out, plot=False)
    suites = {d: d for d in ("r1_small", "impedance")}
    checkpoints.write(checkpoints.cases(out / "checkpoints.csv", suites), out / "cases.csv.gz")
    (out / "run.json").write_text(
        json.dumps(
            {k: header[k] for k in ("package", "native_sha256", "cpu_topology", "versions")},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
