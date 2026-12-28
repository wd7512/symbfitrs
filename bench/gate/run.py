"""One gate v2 decision: quality, signature, then timing (PLAN_0_3_0.md §6).

Acceptance (DECISIONS_0_3_0.md §3.6-3.7, 2026-12-22):

* no panel case lost, in any mode, and S may not fall;
* M must pass the one non-regression line, pooled over several runners (``pool.py``). The
  exception is ``speed`` with S unchanged: non-regression on STC (a screen), and on LTC a
  gain test (a speed-up's size depends on the runner's CPU);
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

from . import allowance, bugs, fingerprint, ledger
from .panel import PANEL_SHA256, stage_cases, stc_ids, timing_cases
from .policy import POLICY
from .quality import DEADLINE_MULT, compare, outcomes, signature, unconverged
from .timing import ORDERS, one_pass, summarise
from .workers import ask, worker, write_cases

MODES = ("speed", "accuracy", "feature", "simplify", allowance.MODE)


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
        "unconverged": unconverged(
            sides["base"]["solved"], sides["base"]["records"], sides["cand"]["records"]
        ),
        "bench_base": sides["base"]["bench"],
        "bench_cand": sides["cand"]["bench"],
        "runtime_base": sides["base"]["runtime_sha256"],
        "runtime_cand": sides["cand"]["runtime_sha256"],
        "env_base": sides["base"]["env_sha256"],
        "env_cand": sides["cand"]["env_sha256"],
    }
    return result, sides


def timing_run(base_python, cand_python, timed, passes, log=print, exp=Experiment()):
    """``passes`` passes, each on a fresh pair of workers."""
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
        for _ in range(passes):
            start = time.perf_counter()
            with worker(first, casefile) as one, worker(second, casefile) as two:
                base, cand = (two, one) if exp.spawn == "cand-first" else (one, two)
                for _ in range(exp.warmup):
                    ask(one, "warm")
                    ask(two, "warm")
                result = one_pass(base, cand, timed, len(xs), exp.order)
            xs.append(result["log_m"])
            history.append(
                {
                    "log_m": result["log_m"],
                    "seconds": time.perf_counter() - start,
                    # Per-case log ratios, to trace a bias to the cases that carry it.
                    "cases": {k: round(v, 6) for k, v in result["cases"].items()},
                }
            )
            log(f"pass {len(xs)}: M {math.exp(result['log_m']):.5f}")
    return {"passes": history, "m": summarise(xs)}


def quality_failures(mode, q, delta_loc):
    failures = [f"panel case lost: {case}" for case in q["lost"]]
    if q["s_cand"] < q["s_base"]:
        failures.append(f"solved count S fell: {q['s_base']} -> {q['s_cand']}")
    # A "stuck" case can be met by the word "stalled" alone, so it is no accuracy gain: only
    # fix mode, which also guards "converged", may count it.
    stuck = {c["id"] for c in bugs.cases() if c.get("stuck")}
    rise = q["s_cand"] - q["s_base"] - len(stuck & set(q.get("gained", ())))
    if mode == "accuracy" and rise <= 0:
        failures.append(f"accuracy mode needs S to rise ({q['s_base']} -> {q['s_cand']})")
    if mode == "speed" and q["runtime_base"] == q["runtime_cand"]:
        failures.append("speed mode needs a code change; the build is byte-identical")
    if mode == "simplify" and (delta_loc is None or delta_loc >= 0):
        failures.append(f"simplify mode needs production lines to fall (change {delta_loc})")
    if mode == allowance.MODE:
        failures += allowance.failures(q)
    return failures


def stage_inputs(stage: str, exp: Experiment):
    """Prepare both pinned workloads before starting any quality or timing workers."""
    if exp.native or exp.portable_timing:
        cases = stage_cases(stage) if exp.native else portable_stage_cases(stage)
        return cases, timing_cases(stage, cases["timed"])
    # Portable construction already runs in a separate interpreter. Overlap its
    # startup and case generation with native construction, then join before fitting.
    with ThreadPoolExecutor(max_workers=1) as executor:
        portable = executor.submit(portable_stage_cases, stage)
        timed = stage_cases(stage)["timed"]
        return portable.result(), timing_cases(stage, timed)


def written_inputs(stage: str, path):
    """``stage_inputs`` as ``python -m bench.gate cases`` wrote them."""
    written = json.loads(path.read_text())
    if written["stage"] != stage:
        raise ValueError(f"{path} holds the {written['stage']} cases, not the {stage} ones")
    return written["quality"], written["timed"]


def decide(args, log=print) -> dict:
    exp = Experiment.parse(getattr(args, "experiment", None))
    written = getattr(args, "cases", None)
    cases, timed = written_inputs(args.stage, written) if written else stage_inputs(args.stage, exp)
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
    part = getattr(args, "part", None)  # None: both halves, on one runner
    summary["delta_loc"] = getattr(args, "delta_loc", None)
    if part == "timing":
        # The quality runner judges the cases; this one only needs to know which builds it has.
        base, cand = fingerprint.build(args.base_python), fingerprint.build(cand_python)
        q = {f"{k}_base": v for k, v in base.items()} | {f"{k}_cand": v for k, v in cand.items()}
        failures = []
    else:
        start = time.perf_counter()
        q, _ = quality_run(
            args.base_python, cand_python, cases["timed"], frontier, stc_ids(), env or None
        )
        summary["quality_s"] = time.perf_counter() - start
        failures = quality_failures(args.mode, q, summary["delta_loc"])
    summary["quality"] = q
    if part:
        summary["part"] = part
    if getattr(args, "ledger", None):
        # The allowance is no second try: a build that failed in any mode cannot claim it.
        entries = ledger.read(args.ledger)
        modes = MODES if args.mode == allowance.MODE else (args.mode,)
        found = (
            ledger.failed(entries, q["runtime_cand"], m, args.stage, PANEL_SHA256) for m in modes
        )
        earlier = next(filter(None, found), None)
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
    if part == "quality":
        summary["result"] = "checked"
        return summary
    if identical and not args.perf and args.passes is None:
        summary["result"] = "pass"
        summary["timing"] = {"skipped": "build byte-identical (runtime_sha256): nothing to time"}
        return summary
    passes = args.passes or POLICY["timing"][args.stage]["passes"]
    start = time.perf_counter()
    timing = timing_run(args.base_python, cand_python, timed, passes, log, exp)
    timing["seconds"] = time.perf_counter() - start
    summary["timing"] = timing
    # One runner decides nothing: pool.py does.
    summary["result"] = "fixed" if args.passes else "timed"
    return summary
