"""One gate v2 decision: quality, signature, then sequential timing (PLAN_0_3_0.md §6).

Acceptance (DECISIONS_0_3_0.md §3.6-3.7):

* no panel case lost, in any mode, and S may not fall;
* S rises: M must pass non-regression;
* S unchanged: M must pass the mode's test (``speed``: gainer; others: non-regression);
* ``accuracy`` additionally requires S to rise; ``speed`` requires a changed bench hash;
  ``simplify`` requires production lines to fall;
* an unchanged bench hash is a non-functional change: quality is reported, timing is skipped
  unless ``--perf`` (the PR's ``Perf: yes``).

Each timing pass starts a fresh pair of workers: a process's code layout (ASLR) shifts its
speed by up to about ±0.8% for its whole life, so reusing one pair would turn that offset into
a bias no number of passes removes (docs/calibration/gate-v2.md).
"""

import math
import tempfile
import time
from pathlib import Path

from . import ledger, sprt
from .panel import stage_cases
from .policy import POLICY
from .quality import DEADLINE_MULT, compare, outcomes, signature
from .timing import one_pass, summarise
from .workers import ask, worker, write_cases

MODES = ("speed", "accuracy", "feature", "simplify")


def design(stage: str) -> sprt.Design:
    timing = POLICY["timing"]
    return sprt.Design(
        alpha=timing["alpha"],
        beta=timing["beta"],
        sigma_floor=timing[stage]["sigma_floor"],
        min_passes=timing["min_passes"],
        max_passes=timing[stage]["max_passes"],
    )


def hypotheses(test: str) -> sprt.Hypotheses:
    timing = POLICY["timing"]
    if test == "gainer":
        return sprt.Hypotheses.gainer(timing["gain"])
    return sprt.Hypotheses.non_regression(timing["delta"])


def quality_run(base_python, cand_python, cases, frontier, stc_ids):
    rows = cases + frontier
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        casefile = write_cases(rows, Path(tmp) / "cases.json")
        sides = {}
        for side, python in (("base", base_python), ("cand", cand_python)):
            with worker(python, casefile) as proc:
                fingerprint = ask(proc, "warm")["runtime_sha256"]
                records = ask(proc, f"fit {DEADLINE_MULT}")["records"]
            signed = [r for r in records if r["id"] in stc_ids]
            sides[side] = {
                "runtime_sha256": fingerprint,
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
    }
    return result, sides


def timing_run(base_python, cand_python, timed, test, stage, fixed_passes=None, log=print):
    """Sequential passes until the SPRT decides, or ``fixed_passes`` without a decision."""
    hyp, plan = hypotheses(test), design(stage)
    xs, history = [], []
    with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
        casefile = write_cases(timed, Path(tmp) / "timed.json")
        while True:
            start = time.perf_counter()
            with worker(base_python, casefile) as base, worker(cand_python, casefile) as cand:
                ask(base, "warm")
                ask(cand, "warm")
                result = one_pass(base, cand, timed, len(xs))
            xs.append(result["log_m"])
            outcome, llr = sprt.state(xs, hyp, plan)
            history.append(
                {"log_m": result["log_m"], "llr": llr, "seconds": time.perf_counter() - start}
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
    if mode == "speed" and q["bench_base"] == q["bench_cand"]:
        failures.append("speed mode needs a functional change; the bench hash is unchanged")
    if mode == "simplify" and (delta_loc is None or delta_loc >= 0):
        failures.append(f"simplify mode needs production lines to fall (change {delta_loc})")
    return failures


def timing_test(mode, q):
    """Which sequential test applies: ``gainer`` or ``non_regression``."""
    if q["s_cand"] > q["s_base"] or mode != "speed":
        return "non_regression"
    return "gainer"


def verdict(test, outcome):
    if outcome == "pass":
        return "pass"
    if outcome == "capped" and test == "non_regression":
        return "inconclusive"  # PLAN §9 Q3 (owner to confirm): route to the owner
    return "fail"


def decide(args, log=print) -> dict:
    cases = stage_cases(args.stage)
    timed, frontier = cases["timed"], cases["frontier"]
    stc = stage_cases("stc") if args.stage == "ltc" else cases
    stc_ids = {c["id"] for c in stc["timed"] + stc["frontier"]}
    summary = {"stage": args.stage, "mode": args.mode, "perf": args.perf}
    start = time.perf_counter()
    q, _ = quality_run(args.base_python, args.cand_python, timed, frontier, stc_ids)
    summary["quality_s"] = time.perf_counter() - start
    summary["quality"] = q
    summary["delta_loc"] = getattr(args, "delta_loc", None)
    failures = quality_failures(args.mode, q, summary["delta_loc"])
    if getattr(args, "ledger", None):
        earlier = ledger.failed(ledger.read(args.ledger), q["bench_cand"], args.mode, args.stage)
        if earlier:
            failures.append(
                f"bench {q['bench_cand'][:12]} already failed {args.mode} {args.stage} "
                f"(PR {earlier.get('pr')}, {earlier.get('head_sha')}): a decided test is final"
            )
    summary["failures"] = failures
    unchanged = q["bench_base"] == q["bench_cand"]
    if failures:
        summary["result"] = "fail"
        return summary
    if unchanged and not args.perf and args.passes is None:
        summary["result"] = "pass"
        summary["timing"] = {"skipped": "bench hash unchanged: non-functional change"}
        return summary
    test = timing_test(args.mode, q)
    start = time.perf_counter()
    timing = timing_run(
        args.base_python, args.cand_python, timed, test, args.stage, args.passes, log
    )
    timing["seconds"] = time.perf_counter() - start
    summary["timing"] = timing
    summary["result"] = "fixed" if args.passes else verdict(test, timing["outcome"])
    if summary["result"] == "fail":
        failures.append(f"{test} timing test failed: M {timing['m']['m']:.4f}")
    return summary
