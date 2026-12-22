"""R10: mixture models against specialist variable projection (docs/competitive, #291).

Three noise-free mixtures, each with a known zero loss:

* ``exp_mixture`` (scored on the loss): R1's exact cases at p > 100. Its parameters have no
  numerically unique answer above p = 8.
* ``sin_lines`` and ``lorentz_lines`` (scored on parameter recovery): well separated spectral
  lines, whose conditioning does not grow with p.

symbfitrs fits through its compiled expression. The native rivals (``r10_varpro``, a small
Rust crate built on first use; needs OpenBLAS) evaluate closed-form bases and derivatives.
Each fit runs in a fresh process with one thread and a 60 s cap.

  uv run --no-sync python -m bench.competitive.experiments.r10_mixtures --out DIR \
      [--family F] [--quick]
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from bench.competitive.experiments import EXPERIMENT_COLS, peak_rss_kib  # noqa: E402
from bench.competitive.experiments.r1_dense import balanced, build_case  # noqa: E402
from bench.reference import LEVELS, Policy, Target  # noqa: E402
from bench.scoring import parameter_error  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CRATE = Path(__file__).with_name("r10_varpro")
SUITE = "r10_mixtures"
CAP_S = 60.0
GRACE_S = 30.0  # setup, plus one linear algebra call that cannot be interrupted
LOSS = dict(loose=1e-8, strict=1e-12)  # absolute MSE, as R1
FAMILIES = ["exp_mixture", "sin_lines", "lorentz_lines"]
NATIVE = ["vp_lapack", "varpro_rs", "minpack_rs"]
SOLVERS = ["symbfitrs", *NATIVE]
NATIVE_NAME = dict(exp_mixture="exp", sin_lines="sin", lorentz_lines="lorentz")
# Spectral lines: (terms, seeds) so that every map bin has at least 10 cases (3 above 5,000).
LINES = dict(
    sin_lines=[(8, 5), (16, 5), (32, 5), (50, 5), (100, 10), (200, 10), (400, 10),
               (1000, 10), (2600, 3)],  # p = 2K
    lorentz_lines=[(5, 5), (10, 5), (22, 5), (33, 5), (67, 10), (133, 10), (267, 10),
                   (667, 10), (1734, 3)],  # p = 3K
)  # fmt: skip
COLS = [*EXPERIMENT_COLS[:3], "objective", *EXPERIMENT_COLS[3:], "param_err", "best_mse"]


def cases(family: str, quick: bool) -> list[dict]:
    if family == "exp_mixture":  # R1's p > 100 grid, so these compare directly with R1
        grid = [(p, r * p, s) for p in (250, 500) for r in (4, 16, 64) for s in range(5)]
        grid += [(p, 4 * p, s) for p in (1000, 2000) for s in range(10)]
        grid += [(5200, 4 * 5200, s) for s in range(3)]
        out = [dict(family=family, p=p, n=n, seed=s) for p, n, s in grid]
    else:
        width = 2 if family == "sin_lines" else 3
        out = [
            dict(family=family, p=width * k, n=4 * width * k, seed=s)
            for k, seeds in LINES[family]
            for s in range(seeds)
        ]
    if quick:
        first = min(c["p"] for c in out)
        return [c for c in out if c["p"] == first and c["seed"] == 0]
    return out


def lines(family: str, p: int, n: int, seed: int):
    """(x, truth, start, basis-and-derivative) for a spectral-line mixture."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, p, n, FAMILIES.index(family)]))
    if family == "sin_lines":  # frequencies one apart, on a window that resolves them
        k = p // 2
        x = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        a = rng.choice([-1.0, 1.0], size=k) * rng.uniform(0.5, 1.5, size=k)
        b = np.arange(1, k + 1) + rng.uniform(-0.2, 0.2, size=k)
        truth = np.r_[a, b]
        start = truth + np.r_[0.1 * rng.standard_normal(k), 0.05 * rng.standard_normal(k)]
    else:  # one peak per unit of x, narrower than the spacing
        k = p // 3
        x = np.linspace(0.0, float(k), n)
        a = rng.uniform(0.5, 1.5, size=k)
        c = np.arange(k) + 0.5 + rng.uniform(-0.15, 0.15, size=k)
        w = rng.uniform(0.15, 0.3, size=k)
        truth = np.r_[a, c, w]
        start = np.r_[
            a + 0.1 * rng.standard_normal(k),
            c + 0.05 * rng.standard_normal(k),
            w * np.exp(0.15 * rng.standard_normal(k)),
        ]
    return x, truth, start


def predict(family: str, x, theta):
    if family == "sin_lines":
        a, b = np.split(theta, 2)
        return sum(ak * np.sin(bk * x) for ak, bk in zip(a, b, strict=True))
    a, c, w = np.split(theta, 3)
    return sum(ak / (1 + ((x - ck) / wk) ** 2) for ak, ck, wk in zip(a, c, w, strict=True))


def problem(case: dict):
    """(x, y, truth, start). Exponential mixtures are R1's cases, value for value."""
    if case["family"] == "exp_mixture":
        c = build_case("exp_mixture", case["p"], case["n"], case["seed"], "numpy")
        return c["cols"][0], c["y"], c["truth"], c["theta0"]
    x, truth, start = lines(**case)
    return x, predict(case["family"], x, truth), truth, start


def expression(family: str, p: int):
    """The symbfitrs model, with parameters in the order of ``truth``."""
    if family == "sin_lines":
        k = p // 2
        params = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
        terms = [f"a{i}*sin(b{i}*x)" for i in range(k)]
    elif family == "lorentz_lines":
        k = p // 3
        params = [f"{s}{i}" for s in "acw" for i in range(k)]
        terms = [f"a{i}/(1.0+((x-c{i})/w{i})*((x-c{i})/w{i}))" for i in range(k)]
    else:
        k = p // 2
        params = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
        terms = [f"a{i}*exp(-b{i}*x)" for i in range(k)]
    return balanced(terms), params


def recovery_errors(family: str, p: int, truth, theta) -> dict:
    """Worst parameter error in units of the allowed one, per level (pass <= 1)."""
    if theta is None or not np.all(np.isfinite(theta)):
        return dict.fromkeys(LEVELS, np.inf)
    truth, theta = np.asarray(truth), np.asarray(theta, float)
    policy, out = Policy(), {}
    if family == "lorentz_lines":  # peaks are permutable and only w squared matters
        k = p // 3

        def order(v):
            a, c, w = np.split(v, 3)
            i = np.argsort(c)
            return np.r_[a[i], c[i], np.abs(w[i])]

        truth, theta, symmetry = order(truth), order(theta), "identity"
        scale = np.r_[np.full(k, 1.5), np.full(k, float(k)), np.full(k, 0.3)]
    else:
        symmetry = "sin_mixture"
        scale = np.r_[np.full(p // 2, 1.5), np.full(p // 2, p / 2 + 0.2)]
    target = Target(
        objective="recovery", source=SUITE, truth=tuple(truth), symmetry=symmetry,
        scale=tuple(scale), policy=policy,
    )  # fmt: skip
    for level, absolute, relative in zip(LEVELS, policy.absolute, policy.relative, strict=True):
        out[level] = float(parameter_error(theta, target, scale * absolute, relative))
    return out


def child(spec: dict) -> None:
    """One symbfitrs fit in a fresh process; prints one RESULT_JSON= line."""
    import symbfitrs as sf

    t_setup = time.perf_counter()
    x, y, _, start = problem(spec)
    expr, params = expression(spec["family"], spec["p"])
    model = sf.compile(expr, variables=["x"], params=params)
    setup_ms = (time.perf_counter() - t_setup) * 1000.0
    origin = time.perf_counter()
    res = model.fit_with_history(x, y, p0=start, budget_ms=CAP_S * 1000.0)
    elapsed = (time.perf_counter() - origin) * 1000.0
    # history_ms runs on the solver's clock, so only the time outside it (the Python call) is
    # added. R1 adds everything after the last history entry instead, which charges the trials
    # after convergence to the first hit.
    outside = max(0.0, elapsed - res.time_ms)
    hist = [[float(t + outside), float(v)]
            for t, v in zip(res.history_ms, res.history_loss, strict=True)]  # fmt: skip
    if not hist and np.isfinite(res.loss):
        hist = [[elapsed, float(res.loss)]]
    theta = [float(v) for v in res.params]
    print("RESULT_JSON=" + json.dumps(dict(
        hist=hist, theta=theta, elapsed_ms=elapsed, setup_ms=setup_ms,
        rss_mib=peak_rss_kib() / 1024,
    )))  # fmt: skip


def native_input(case: dict, x, y, start) -> bytes:
    k = case["p"] // (3 if case["family"] == "lorentz_lines" else 2)
    return np.r_[case["n"], k, x, y, start].astype("<f8").tobytes()


def run_process(cmd, data=None) -> tuple[str, str]:
    """(stdout, outcome). A killed or crashed process keeps what it had printed."""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    try:
        done = subprocess.run(cmd, input=data, capture_output=True, env=env,
                              timeout=CAP_S + GRACE_S, check=False)  # fmt: skip
    except subprocess.TimeoutExpired as exc:
        return (exc.stdout or b"").decode(), "timeout"
    if done.returncode:
        print(done.stderr.decode()[-500:], file=sys.stderr)
        return done.stdout.decode(), "error"
    return done.stdout.decode(), "ran"


def parse_native(text: str) -> dict:
    res = dict(hist=[], theta=None, elapsed_ms=None, rss_mib=None)
    for line in text.splitlines():
        tag, *rest = line.split()
        if tag == "h" and len(rest) == 2:
            res["hist"].append([float(rest[0]), float(rest[1])])
        elif tag == "theta":
            res["theta"] = [float(v) for v in rest]
        elif tag == "end":
            res["elapsed_ms"], res["rss_mib"] = float(rest[0]), int(rest[1]) / 1024
    return res


def run_one(case: dict, solver: str, binary: Path) -> dict:
    x, y, truth, start = problem(case)
    t0 = time.perf_counter()
    if solver == "symbfitrs":
        text, outcome = run_process(
            [sys.executable, "-m", __spec__.name, "--child", json.dumps(case)]
        )
        hit = [ln for ln in text.splitlines() if ln.startswith("RESULT_JSON=")]
        res = json.loads(hit[-1].split("=", 1)[1]) if hit else parse_native("")
    else:
        cmd = [str(binary), NATIVE_NAME[case["family"]], solver, str(CAP_S)]
        text, outcome = run_process(cmd, native_input(case, x, y, start))
        res = parse_native(text)
    family, p = case["family"], case["p"]
    recovery = family != "exp_mixture"
    errors = recovery_errors(family, p, truth, res.get("theta")) if recovery else None
    ttt = {}
    for level, target in LOSS.items():
        if recovery:  # as the release sweep: the returned answer, on time, at the call's time
            elapsed = res.get("elapsed_ms")
            ok = errors[level] <= 1 and elapsed is not None and elapsed <= CAP_S * 1000
            ttt[level] = f"{elapsed:.4f}" if ok else ""
        else:  # as R1: the first evaluation at or under the target
            first = next((t for t, v in res["hist"] if v <= target), None)
            ttt[level] = "" if first is None else f"{first:.4f}"
    return dict(
        suite=SUITE, dataset=SUITE, model=family,
        objective="recovery" if recovery else "fixed",
        problem=f"{family}/p{p}/m{case['n']}/s{case['seed']}", start="near", p=p, m=case["n"],
        solver=solver, outcome=outcome, ttt_loose=ttt["loose"], ttt_strict=ttt["strict"],
        rss_mib=f"{res['rss_mib']:.2f}" if res.get("rss_mib") else "",
        setup_ms=f"{res.get('setup_ms', 0):.1f}",
        param_err=f"{errors['strict']:.3g}" if recovery else "",
        best_mse=f"{min(v for _, v in res['hist']):.3g}" if res["hist"] else "",
        wall_s=round(time.perf_counter() - t0, 2),
    )  # fmt: skip


def build_binary() -> Path:
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=CRATE, check=True)
    return CRATE / "target" / "release" / "r10-varpro"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-p", type=int, default=10**9)
    ap.add_argument("--child", metavar="JSON")  # internal: one symbfitrs fit
    a = ap.parse_args(argv)
    if a.child:
        child(json.loads(a.child))
        return 0
    if not a.out:
        ap.error("--out is required")
    binary = build_binary()
    a.out.mkdir(parents=True, exist_ok=True)
    name = a.family or "all"
    with (a.out / f"cases-{name}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for family in [a.family] if a.family else FAMILIES:
            for case in cases(family, a.quick):
                if case["p"] > a.max_p:
                    continue
                for solver in SOLVERS:
                    row = run_one(case, solver, binary)
                    writer.writerow(row)
                    fh.flush()
                    print(row["problem"], solver, row["outcome"], "loose", row["ttt_loose"] or "-",
                          "strict", row["ttt_strict"] or "-", "mse", row["best_mse"] or "-",
                          "err", row["param_err"] or "-", f"{row['wall_s']}s", flush=True)  # fmt: skip
    from importlib.metadata import version

    import symbfitrs

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")  # fmt: skip
    meta = dict(
        experiment_id="R10", family=name, cap_per_fit_s=CAP_S, targets=LOSS, cpu=cpu,
        solvers=SOLVERS, quick=a.quick,
        library_versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                              symbfitrs=version("symbfitrs"), symbfitrs_path=symbfitrs.__file__,
                              varpro="0.14", levenberg_marquardt="0.15", openblas="system"),
    )  # fmt: skip
    (a.out / f"meta-{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
