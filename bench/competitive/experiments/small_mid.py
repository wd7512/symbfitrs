"""Small models, p 9-32: the three map cells that had too little evidence.

The problem sets were fixed before any fit:

- dense recovery: the two dense R1 families that taxonomy.toml already places in the small dense
  row (``r1_small`` tanh_sin and rational), at p = 10, 16, 24, 32, seeds 0-4, n = 4p, R1's starts,
  noise-free. R1 found symbfitrs behind L-BFGS-B on both families at large p.
- dense best found: the same 40 problems with Gaussian noise of 0.1 x the signal RMS. Synthetic,
  not measured data.
- structured fixed reference: every fixed relaxation-time impedance model with 9 <= p <= 32
  (7-10 RC terms, two measured spectra), against its weighted least-squares minimum. These are
  linear least-squares problems.

Fits use the sweep's protocol (independent 1 and 10 ms calls, scored at 10 ms) and only the
native competitors, all with exact derivatives. One core: run under ``taskset -c 0``.

    uv run --no-sync python -m bench.competitive.experiments.small_mid --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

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
from bench.models import SymbolicModel
from bench.problem import Problem
from bench.report import build_report
from bench.suites import impedance
from bench.suites.synthetic import recovery_margin
from bench.topology import cpu_topology

FAMILIES = ("tanh_sin", "rational")
PARAMS = (10, 16, 24, 32)
SEEDS = range(5)
NOISE = 0.1
RELAXATIONS = [7, 8, 9, 10]
BUDGETS_MS = [1.0, 10.0]
NATIVE = ["ceres_rs_tight", "minpack_rs", "gslrs_lm", "varpro_rs"]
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
        starts={case["start"]: case["theta0"]},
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
    return dense + [pb for pb in measured if pb.model_name.startswith("fixed_")]


def same_curve(path: Path, problems: list[Problem]) -> None:
    """The rational family is even in v: report the sign nearer the generator, for every solver."""
    truth = {
        pb.pid: pb.generating_params
        for pb in problems
        if pb.model_name == "rational" and pb.objective == "recovery"
    }
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:
        theta = r.get("best_theta")
        if r["type"] == "fit" and r["problem"] in truth and theta:
            t, theta = truth[r["problem"]], np.array(theta, float)
            h = len(t) // 2
            flipped = np.r_[theta[:h], -theta[h:]]
            if np.max(np.abs(flipped - t)) < np.max(np.abs(theta - t)):
                r["best_theta"] = flipped.tolist()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main(argv: list[str] | None = None) -> None:
    from bench.fitter.export import export_problems

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    problems = build_problems()
    roster = [FITTER, *NATIVE]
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
    for solver in NATIVE:
        bench_varpro_rs(
            problems_json, records[solver], BUDGETS_MS, ("--seed", str(config.SEED)), solver=solver
        )
    final = out / "records.jsonl"
    merge_records(header, [(records[s], [s]) for s in roster], final)
    same_curve(final, problems)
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
