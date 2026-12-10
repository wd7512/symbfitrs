"""Run the same case list in isolated environments using paired AB/BA blocks."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .cases import build_cases, canonical
from .policy import POLICY
from .report import compare, floor_for, loc_at, write_report

ROUNDS = POLICY["rounds"]
NOISE = POLICY["noise"]
BATCH_REPEATS = POLICY["batch_repeats"]
FIT_REPEATS = POLICY["fit_repeats"]
SPEED = POLICY["speed"]
WORKER = Path(__file__).with_name("worker.py")


@contextmanager
def worker(python, cases):
    env = os.environ | dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"
    )
    with subprocess.Popen(
        [python, "-I", str(WORKER), str(cases)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()


def block(proc, command):
    proc.stdin.write(command + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("benchmark worker exited before completing the block")
    payload = json.loads(line)
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload


def measure(args, cases, directory):
    casefile = directory / "cases.json"
    encoded = json.dumps(cases, allow_nan=False, separators=(",", ":")).encode()
    casefile.write_bytes(encoded)
    with ExitStack() as stack:
        a = stack.enter_context(worker(args.base_python, casefile))
        b = stack.enter_context(worker(args.cand_python, casefile))
        history = " history" if args.tier == "tier3" else ""
        fingerprints = [block(proc, "warm" + history)["runtime_sha256"] for proc in (a, b)]
        if (
            not args.aa
            and args.mode in {"accuracy", "speed"}
            and fingerprints[0] == fingerprints[1]
        ):
            raise ValueError(
                "base and candidate installed package code have identical fingerprints"
            )
        start = time.perf_counter()
        batch_repeats = args.batch_repeats or BATCH_REPEATS[args.tier]
        fit_repeats = args.fit_repeats or FIT_REPEATS[args.tier]
        command = "batch" if args.tier != "tier1" else "single"
        command += f" {fit_repeats if args.tier == 'tier1' else batch_repeats}" + history
        pairs = []
        for r in range(ROUNDS[args.tier]):
            if r % 2 == 0:
                left, right = block(a, command), block(b, command)
            else:
                right, left = block(b, command), block(a, command)
            pairs.append((left, right))
        elapsed = time.perf_counter() - start
    return pairs, elapsed, hashlib.sha256(encoded).hexdigest(), fingerprints


def run(args):
    summary = {
        "tier": args.tier,
        "mode": args.mode,
        "base_sha": args.base_sha,
        "cand_sha": args.cand_sha,
        "calibration": args.aa,
        "aa_gate": args.aa_gate,
        "advisory_speed": args.advisory_speed,
        "rounds": ROUNDS[args.tier],
        "batch_repeats": args.batch_repeats or BATCH_REPEATS[args.tier],
        "fit_repeats": args.fit_repeats or FIT_REPEATS[args.tier],
        "passed": False,
        "base_bytes": args.base_bytes,
        "cand_bytes": args.cand_bytes,
    }
    try:
        summary["base_sha"] = resolve(args.base_sha)
        summary["cand_sha"] = resolve(args.cand_sha)
        if (summary["base_sha"] == summary["cand_sha"]) != args.aa:
            raise ValueError("identical revisions are permitted only in explicit A/A calibration")
        if Path(args.base_python).parent == Path(args.cand_python).parent:
            raise ValueError("use a separate virtual environment for each installation")
        base_loc = loc_at(summary["base_sha"])
        cand_loc = loc_at(summary["cand_sha"])
        summary.update(base_loc=base_loc, cand_loc=cand_loc, delta_loc=cand_loc - base_loc)
        start = time.perf_counter()
        cases = build_cases(args.tier)
        summary["fixture_s"] = time.perf_counter() - start
        summary["case_canonical_sha256"] = canonical(cases)
        summary["expected_cases"] = len(cases)
        with tempfile.TemporaryDirectory(prefix="symbfitrs-gate-") as tmp:
            pairs, elapsed, digest, fingerprints = measure(args, cases, Path(tmp))
            summary.update(measurement_s=elapsed, case_sha256=digest, runtime_sha256=fingerprints)
            start = time.perf_counter()
            compare(summary, cases, pairs, args)
            summary["scoring_s"] = time.perf_counter() - start
            if retry_timing(summary, args):
                repeat, extra_time, repeat_digest, repeat_fingerprints = measure(
                    args, cases, Path(tmp)
                )
                if repeat_digest != digest or repeat_fingerprints != fingerprints:
                    raise ValueError("workload changed between paired measurements")
                summary.update(
                    rounds=len(pairs) + len(repeat),
                    measurement_s=elapsed + extra_time,
                    first_measurement_s=elapsed,
                    retry_measurement_s=extra_time,
                    first_timing=summary["metrics"],
                    failures=[],
                )
                start = time.perf_counter()
                compare(summary, cases, pairs + repeat, args)
                summary["scoring_s"] += time.perf_counter() - start
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        summary.setdefault("failures", []).append(str(exc))
    write_report(summary, args.summary_md, args.summary_json)
    return 0 if summary["passed"] else 1


def retry_timing(summary, args):
    if getattr(args, "force_retry", False) and args.aa_gate:
        return True
    failures = summary.get("failures", [])
    if (args.aa and not getattr(args, "aa_gate", False)) or args.tier == "tier3":
        return False
    if not failures or failures != summary.get("speed_failures"):
        return False
    if args.tier == "tier1" and args.mode != "speed":
        return all(timing["ucb95"] >= 1.0 - args.noise for timing in summary["metrics"].values())
    for name, timing in summary["metrics"].items():
        if args.mode == "speed" and name == args.metric:
            if (
                timing["lcb95"] < SPEED["min_lcb"] - args.noise
                or timing["median"] < SPEED["min_median"] - args.noise
            ):
                return False
        elif timing["lcb95"] < 1.0 - 2 * (1.0 - floor_for(args, name)):
            return False
    return True


def resolve(revision):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        text=True,
    ).strip()


def main():
    parser = argparse.ArgumentParser(prog="python -m bench.tiers")
    run_parser = parser.add_subparsers(dest="action", required=True).add_parser("run")
    run_parser.add_argument("--tier", required=True, choices=ROUNDS)
    run_parser.add_argument("--base-python", required=True)
    run_parser.add_argument("--cand-python", required=True)
    run_parser.add_argument("--base-sha", required=True)
    run_parser.add_argument("--cand-sha", required=True)
    run_parser.add_argument(
        "--mode", required=True, choices=("speed", "accuracy", "feature", "simplify")
    )
    run_parser.add_argument(
        "--metric", default="wall_ms", choices=("wall_ms", "rust_ms", "batch_ms")
    )
    run_parser.add_argument("--reproducer", action="append", default=[])
    run_parser.add_argument("--batch-repeats", type=int)
    run_parser.add_argument("--fit-repeats", type=int)
    run_parser.add_argument("--noise", type=float)
    run_parser.add_argument("--base-bytes", type=int)
    run_parser.add_argument("--cand-bytes", type=int)
    run_parser.add_argument("--aa", action="store_true")
    run_parser.add_argument("--aa-gate", action="store_true")
    run_parser.add_argument("--force-retry", action="store_true")
    run_parser.add_argument("--advisory-speed", action="store_true")
    run_parser.add_argument("--summary-md", type=Path, required=True)
    run_parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()
    if args.noise is None:
        args.noise = NOISE[args.tier]
    if not 0 <= args.noise < 1:
        parser.error("--noise must be in [0, 1)")
    if args.batch_repeats is not None and args.batch_repeats < 1:
        parser.error("--batch-repeats must be at least 1")
    if args.fit_repeats is not None and args.fit_repeats < 1:
        parser.error("--fit-repeats must be at least 1")
    if args.aa_gate and not args.aa:
        parser.error("--aa-gate requires --aa")
    if args.force_retry and not args.aa_gate:
        parser.error("--force-retry requires --aa-gate")
    if args.tier == "tier3" and (args.aa or args.advisory_speed):
        parser.error("Tier 3 requires a strict comparison of two different builds")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
