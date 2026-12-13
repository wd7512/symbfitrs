"""One gate v2 decision: quality, signature, then sequential timing (PLAN_0_3_0.md §6).

Acceptance (DECISIONS_0_3_0.md §3.6-3.7):

* no panel case lost, in any mode, and S may not fall;
* S rises: M must pass non-regression;
* S unchanged: M must pass the mode's test. ``speed``: non-regression on STC (a screen), and
  on LTC a gainer test pooled over several runners (``pool.py``; a speed-up's size depends on
  the runner's CPU). Other modes: non-regression, with ``delta_accuracy`` in accuracy mode;
* ``accuracy`` additionally requires S to rise; ``speed`` requires a changed build;
  ``simplify`` requires production lines to fall;
* a byte-identical build (``runtime_sha256``: the compiled extension and the Python package,
  hashed by the harness, plus the whole installed environment: ``fingerprint.py``)
  has nothing to time: quality is reported, timing is skipped unless ``--perf`` (the PR's
  ``Perf: yes``). The bench hash judges behaviour change only (owner, 2026-12-09: a
  trajectory-preserving speed-up keeps the hash but must still be timed).

Each timing pass starts a fresh pair of workers: a process's code layout (ASLR) shifts its
speed by up to about ±0.8% for its whole life, so reusing one pair would turn that offset into
a bias no number of passes removes (docs/calibration/gate-v2.md).

The quality run, and the case data it fits, use PORTABLE_ENV, so that S and the bench hash
do not depend on which CPU the hosted runner has. Timing stays native, on natively generated
case data: on portable data, identical builds measured 0.4-0.5% apart on hosted runners
(GATE_V2_VALIDATION.md, "Third round").
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import fingerprint, ledger, sprt
from .panel import PANEL_SHA256, stage_cases, stc_ids
from .policy import POLICY
from .quality import DEADLINE_MULT, compare, outcomes, signature
from .timing import ORDERS, one_pass, summarise
from .workers import ask, worker, write_cases

MODES = ("speed", "accuracy", "feature", "simplify")


@dataclass(frozen=True)
class Experiment:
    """Calibration-only measurement variants (workflow_dispatch); a PR always uses the defaults.

    ``same-binary`` times the base build against itself (one venv on both sides);
    ``native`` generates the quality run's case data and runs its fits without PORTABLE_ENV;
    ``portable-timing`` also times on the portable case data (diagnosis only);
    ``order=abba|baab`` fixes every case's order instead of alternating; ``warmup=N`` warms
    each worker N times; ``spawn=cand-first`` starts the candidate worker first;
    ``tunables=...`` sets GLIBC_TUNABLES for the quality run's workers only (never for timing).
    """

    same_binary: bool = False
    native: bool = False
    portable_timing: bool = False
    order: str = "alternate"
    warmup: int = 1
    spawn: str = "base-first"
    tunables: str = ""

    @classmethod
    def parse(cls, text: str | None) -> "Experiment":
        values = {}
        for token in (text or "").split():
            key, _, value = token.partition("=")
            if token == "same-binary":
                values["same_binary"] = True
            elif token == "native":
                values["native"] = True
            elif token == "portable-timing":
                values["portable_timing"] = True
            elif key == "order" and value in ORDERS:
                values["order"] = value
            elif key == "warmup" and value.isdigit() and 1 <= int(value) <= 20:
                values["warmup"] = int(value)
            elif key == "spawn" and value in ("base-first", "cand-first"):
                values["spawn"] = value
            elif key == "tunables" and re.fullmatch(r"[A-Za-z0-9_.=,:+-]+", value):
                values["tunables"] = value
            else:
                raise ValueError(f"unknown experiment option {token!r}")
        return cls(**values)

    def describe(self) -> str:
        default = Experiment()
        return " ".join(f"{k}={v}" for k, v in vars(self).items() if v != getattr(default, k))


# Environment for CPU-independent results (owner, 2026-12-09): glibc's libm without its
# AVX2/FMA/AVX-512 variants, numpy at its x86-64-v2 baseline (numpy 2.5 feature names), and
# OpenBLAS on one fixed kernel set. With all three, every hosted runner type gave one bench
# hash and one S (GATE_V2_VALIDATION.md, "Bench line").
PORTABLE_ENV = {
    "GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX2,-FMA,-AVX512F",
    "NPY_DISABLE_CPU_FEATURES": "X86_V3 X86_V4 AVX512_ICL AVX512_SPR",
    "OPENBLAS_CORETYPE": "Nehalem",
}


def portable_stage_cases(stage: str) -> dict:
    """``stage_cases`` generated in a subprocess under PORTABLE_ENV (the data uses libm/numpy)."""
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        out = Path(tmp) / "cases.json"
        subprocess.run(
            [sys.executable, "-m", "bench.gate.panel", "cases", "--stage", stage, "--out", out],
            check=True,
            env=os.environ | PORTABLE_ENV,
        )
        return json.loads(out.read_text())


def runner_cpu() -> dict:
    """The runner's CPU model and the vector features glibc's libm dispatches on."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return {"model": None, "features": []}
    model = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
    flags = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
    have = set(flags.group(1).split()) if flags else set()
    features = [f for f in ("avx", "avx2", "fma", "avx512f") if f in have]
    return {"model": model.group(1).strip() if model else None, "features": features}


def design(stage: str) -> sprt.Design:
    timing = POLICY["timing"]
    return sprt.Design(
        alpha=timing["alpha"],
        beta=timing["beta"],
        sigma_floor=timing[stage]["sigma_floor"],
        min_passes=timing["min_passes"],
        max_passes=timing[stage]["max_passes"],
    )


def hypotheses(test: str, mode: str = "feature") -> sprt.Hypotheses:
    timing = POLICY["timing"]
    if test == "gainer":
        return sprt.Hypotheses.gainer(timing["gain"])
    delta = timing["delta_accuracy"] if mode == "accuracy" else timing["delta"]
    return sprt.Hypotheses.non_regression(delta)


def pooled(mode: str, stage: str) -> bool:
    """Speed mode's LTC gainer test runs on several runners and is decided by ``pool.py``."""
    return mode == "speed" and stage == "ltc"


def quality_run(base_python, cand_python, cases, frontier, stc_ids, env=None):
    rows = cases + frontier
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        casefile = write_cases(rows, Path(tmp) / "cases.json")
        sides = {}
        for side, python in (("base", base_python), ("cand", cand_python)):
            # Hashed by the harness before the build runs; the worker's own report must agree.
            build = fingerprint.build(python)
            with worker(python, casefile, env) as proc:
                reported = ask(proc, "warm")["runtime_sha256"]
                records = ask(proc, f"fit {DEADLINE_MULT}")["records"]
            if reported != build["runtime"]:
                raise RuntimeError(
                    f"{side} worker reported build {reported[:12]}, "
                    f"but its installed package hashes to {build['runtime'][:12]}"
                )
            signed = [r for r in records if r["id"] in stc_ids]
            sides[side] = {
                "runtime_sha256": build["runtime"],
                "env_sha256": build["env"],
                "bench": signature(signed),
                "solved": outcomes(rows, records),
                "records": records,
            }
    result = compare(
        [c["id"] for c in cases],
        [c["id"] for c in frontier],
        sides["base"]["solved"],
        sides["cand"]["solved"],
    )
    result |= {
        "bench_base": sides["base"]["bench"],
        "bench_cand": sides["cand"]["bench"],
        "runtime_base": sides["base"]["runtime_sha256"],
        "runtime_cand": sides["cand"]["runtime_sha256"],
        "env_base": sides["base"]["env_sha256"],
        "env_cand": sides["cand"]["env_sha256"],
    }
    return result, sides


def timing_run(
    base_python,
    cand_python,
    timed,
    test,
    stage,
    fixed_passes=None,
    log=print,
    exp=Experiment(),
    mode="feature",
):
    """Sequential passes until the SPRT decides, or ``fixed_passes`` without a decision."""
    hyp, plan = hypotheses(test, mode), design(stage)
    first, second = (
        (cand_python, base_python)
        if exp.spawn == "cand-first"
        else (
            base_python,
            cand_python,
        )
    )
    xs, history = [], []
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        casefile = write_cases(timed, Path(tmp) / "timed.json")
        while True:
            start = time.perf_counter()
            with worker(first, casefile) as one, worker(second, casefile) as two:
                base, cand = (two, one) if exp.spawn == "cand-first" else (one, two)
                for _ in range(exp.warmup):
                    ask(one, "warm")
                    ask(two, "warm")
                result = one_pass(base, cand, timed, len(xs), exp.order)
            xs.append(result["log_m"])
            outcome, llr = sprt.state(xs, hyp, plan)
            history.append(
                {
                    "log_m": result["log_m"],
                    "llr": llr,
                    "seconds": time.perf_counter() - start,
                    # Per-case log ratios, to trace a bias to the cases that carry it.
                    "cases": {k: round(v, 6) for k, v in result["cases"].items()},
                }
            )
            log(f"pass {len(xs)}: M {math.exp(result['log_m']):.5f}  LLR {llr:+.3f}  {outcome}")
            if fixed_passes is not None:
                if len(xs) >= fixed_passes:
                    outcome = "fixed"
                    break
            elif outcome != "continue":
                break
    return {
        "test": test,
        "outcome": outcome,
        "llr": llr,
        "bounds": [plan.lower, plan.upper],
        "mu0": hyp.mu0,
        "mu1": hyp.mu1,
        "passes": history,
        "m": summarise(xs),
    }


def quality_failures(mode, q, delta_loc):
    failures = [f"panel case lost: {case}" for case in q["lost"]]
    if q["s_cand"] < q["s_base"]:
        failures.append(f"solved count S fell: {q['s_base']} -> {q['s_cand']}")
    if mode == "accuracy" and q["s_cand"] <= q["s_base"]:
        failures.append(f"accuracy mode needs S to rise ({q['s_base']} -> {q['s_cand']})")
    if mode == "speed" and q["runtime_base"] == q["runtime_cand"]:
        failures.append("speed mode needs a code change; the build is byte-identical")
    if mode == "simplify" and (delta_loc is None or delta_loc >= 0):
        failures.append(f"simplify mode needs production lines to fall (change {delta_loc})")
    return failures


def timing_test(mode, q, stage="ltc"):
    """Which test applies: ``gainer`` (speed mode's pooled LTC) or ``non_regression``."""
    if q["s_cand"] > q["s_base"] or not pooled(mode, stage):
        return "non_regression"
    return "gainer"


def verdict(test, outcome):
    if outcome == "pass":
        return "pass"
    if outcome == "capped" and test == "non_regression":
        return "inconclusive"  # PLAN §9 Q3 (owner to confirm): route to the owner
    return "fail"


def stage_inputs(stage: str, exp: Experiment):
    """Prepare both pinned workloads before starting any quality or timing workers."""
    if exp.native or exp.portable_timing:
        cases = stage_cases(stage) if exp.native else portable_stage_cases(stage)
        return cases, cases["timed"]
    # Portable construction already runs in a separate interpreter. Overlap its
    # startup and case generation with native construction, then join before fitting.
    with ThreadPoolExecutor(max_workers=1) as executor:
        portable = executor.submit(portable_stage_cases, stage)
        timed = stage_cases(stage)["timed"]
        return portable.result(), timed


def decide(args, log=print) -> dict:
    exp = Experiment.parse(getattr(args, "experiment", None))
    cases, timed = stage_inputs(args.stage, exp)
    frontier = cases["frontier"]
    cand_python = args.base_python if exp.same_binary else args.cand_python
    summary = {
        "stage": args.stage,
        "mode": args.mode,
        "perf": args.perf,
        "runner": runner_cpu(),
        "panel": PANEL_SHA256,
    }
    if exp != Experiment():
        summary["experiment"] = exp.describe()
    env = {} if exp.native else dict(PORTABLE_ENV)
    if exp.tunables:
        env["GLIBC_TUNABLES"] = exp.tunables
    start = time.perf_counter()
    q, _ = quality_run(
        args.base_python, cand_python, cases["timed"], frontier, stc_ids(), env or None
    )
    summary["quality_s"] = time.perf_counter() - start
    summary["quality"] = q
    summary["delta_loc"] = getattr(args, "delta_loc", None)
    failures = quality_failures(args.mode, q, summary["delta_loc"])
    if getattr(args, "ledger", None):
        earlier = ledger.failed(
            ledger.read(args.ledger), q["runtime_cand"], args.mode, args.stage, PANEL_SHA256
        )
        if earlier:
            failures.append(
                f"build {q['runtime_cand'][:12]} already failed {args.mode} {args.stage} "
                f"(PR {earlier.get('pr')}, {earlier.get('head_sha')}): a decided test is final"
            )
    summary["failures"] = failures
    # Identical only if the whole installed environment matches too (fingerprint.py);
    # missing env metadata (both sides) never qualifies -- it is timed instead.
    identical = (
        q["runtime_base"] == q["runtime_cand"]
        and q.get("env_base") is not None
        and q["env_base"] == q.get("env_cand")
    )
    if failures:
        summary["result"] = "fail"
        return summary
    if identical and not args.perf and args.passes is None:
        summary["result"] = "pass"
        summary["timing"] = {"skipped": "build byte-identical (runtime_sha256): nothing to time"}
        return summary
    test = timing_test(args.mode, q, args.stage)
    # The pooled gainer test: fixed passes here, the decision over all runners in pool.py.
    share = test == "gainer" and args.passes is None
    passes = POLICY["timing"]["speed"]["passes"] if share else args.passes
    start = time.perf_counter()
    timing = timing_run(
        args.base_python, cand_python, timed, test, args.stage, passes, log, exp, args.mode
    )
    timing["seconds"] = time.perf_counter() - start
    summary["timing"] = timing
    if share:
        summary["result"] = "pooled"
        return summary
    summary["result"] = "fixed" if args.passes else verdict(test, timing["outcome"])
    if summary["result"] == "fail":
        failures.append(f"{test} timing test failed: M {timing['m']['m']:.4f}")
    return summary
