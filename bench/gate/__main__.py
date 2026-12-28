"""``python -m bench.gate run``: one gate v2 decision between two installed builds."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from .memory import table as memory_table
from .policy import POLICY
from .run import MODES, Experiment, decide, stage_inputs
from .workers import write_cases

EXIT = {"pass": 0, "fail": 1, "fixed": 0, "timed": 0, "checked": 0}


def _loc_change(base_sha, cand_sha):
    from .loc import loc_at

    if not (base_sha and cand_sha):
        return None
    resolve = lambda sha: subprocess.check_output(  # noqa: E731
        ["git", "rev-parse", "--verify", "--end-of-options", sha + "^{commit}"], text=True
    ).strip()
    return loc_at(resolve(cand_sha)) - loc_at(resolve(base_sha))


def _ratio(value):
    return "–" if value is None else f"{value:.4f}"


def markdown(summary: dict) -> str:
    q = summary.get("quality", {})
    lines = [
        f"# Gate v2 {summary['stage'].upper()} · {summary['result'].upper()}",
        "",
        f"Mode **{summary['mode']}**. Base `{summary.get('base_sha')}` · "
        f"candidate `{summary.get('cand_sha')}`.",
        "",
        f"Build {q.get('runtime_base', '')[:12]} → {q.get('runtime_cand', '')[:12]}.",
    ]
    if "s_base" in q:
        lines += [
            "",
            f"Bench hash {q['bench_base'][:12]} → {q['bench_cand'][:12]}. "
            f"S {q['s_base']} → {q['s_cand']} (panel {q.get('panel_size')}, frontier "
            f"{q.get('frontier_size')}). Lost: {len(q['lost'])}. Gained: {len(q['gained'])}.",
        ]
    cpu = summary.get("runner") or {}
    lines += ["", f"Runner CPU: {cpu.get('model')} ({' '.join(cpu.get('features', []))})."]
    if summary.get("experiment"):
        lines += ["", f"Calibration experiment: `{summary['experiment']}`."]
    timing = summary.get("timing")
    if timing and "skipped" in timing:
        lines += ["", f"Timing skipped: {timing['skipped']}."]
    elif timing:
        m = timing["m"]
        lines += [
            "",
            f"Timing: M {m['m']:.4f} [{_ratio(m.get('low'))}, {_ratio(m.get('high'))}] over "
            f"{m['passes']} passes on this runner.",
            "",
            "| Pass | M | Seconds |",
            "| ---: | ---: | ---: |",
            *(
                f"| {i} | {math.exp(p['log_m']):.5f} | {p['seconds']:.1f} |"
                for i, p in enumerate(timing["passes"], 1)
            ),
        ]
    if summary.get("memory"):
        lines += memory_table(summary["memory"])
    if summary["result"] == "timed":
        lines += ["", "This runner's passes go to the pooled decision."]
    if summary.get("failures"):
        lines += ["", "## Findings", "", *(f"- {f}" for f in summary["failures"])]
    for key in ("lost", "lost_frontier", "gained"):
        if q.get(key):
            lines += ["", f"<details><summary>{key} ({len(q[key])})</summary>", ""]
            lines += [f"- `{case}`" for case in q[key]] + ["", "</details>"]
    return "\n".join(lines) + "\n"


def _write(args, summary, text):
    for path in (args.summary_json, args.summary_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=1, allow_nan=False))
    args.summary_md.write_text(text)


def _prerelease(args):
    from .prerelease import evidence
    from .prerelease import markdown as prerelease_markdown

    summary = evidence(args, log=lambda line: print(line, file=sys.stderr, flush=True))
    _write(args, summary, prerelease_markdown(summary))
    print(f"gate v2 pre-release {'PASS' if summary['passed'] else 'FAIL'}")
    return 0 if summary["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m bench.gate")
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
    run.add_argument("--stage", choices=("stc", "ltc"), required=True)
    run.add_argument("--mode", choices=MODES, default="feature")
    run.add_argument("--base-python", required=True)
    run.add_argument("--cand-python", required=True)
    run.add_argument("--base-sha")
    run.add_argument("--cand-sha")
    run.add_argument("--perf", action="store_true", help="time an identical build (Perf: yes)")
    run.add_argument("--passes", type=int, help="calibration: this many passes, no decision")
    run.add_argument("--ledger", type=Path, help="ledger.jsonl: reject builds that already failed")
    run.add_argument("--part", choices=("quality", "timing"), help="one half, for pool.py")
    run.add_argument("--experiment", help="calibration-only measurement variants (run.Experiment)")
    run.add_argument("--cases", type=Path, help="the cases `cases` wrote, instead of making them")
    run.add_argument("--summary-json", type=Path, required=True)
    run.add_argument("--summary-md", type=Path, required=True)
    cases = actions.add_parser("cases", help="write a stage's cases, once for all runners")
    cases.add_argument("--stage", choices=("stc", "ltc"), required=True)
    cases.add_argument("--experiment")
    cases.add_argument("--out", type=Path, required=True)
    pre = actions.add_parser("prerelease")
    pre.add_argument("--base-python", required=True, help="the last release's PyPI wheel")
    pre.add_argument("--cand-python", required=True)
    pre.add_argument("--base-sha", required=True)
    pre.add_argument("--cand-sha", required=True)
    pre.add_argument("--summary-json", type=Path, required=True)
    pre.add_argument("--summary-md", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prerelease":
        return _prerelease(args)
    if args.action == "cases":
        quality, timed = stage_inputs(args.stage, Experiment.parse(args.experiment))
        write_cases({"stage": args.stage, "quality": quality, "timed": timed}, args.out)
        return 0
    if args.passes is None and not POLICY["timing"]["calibrated"]:
        parser.error("timing thresholds are not calibrated yet: use --passes")
    if args.experiment and args.ledger:
        parser.error("--experiment is for calibration runs, not ledger decisions")
    if args.passes is not None and args.passes < 2:
        parser.error("--passes must be at least 2")
    args.delta_loc = _loc_change(args.base_sha, args.cand_sha) if args.mode == "simplify" else None
    summary = decide(args, log=lambda line: print(line, file=sys.stderr, flush=True))
    summary |= {"base_sha": args.base_sha, "cand_sha": args.cand_sha}
    _write(args, summary, markdown(summary))
    print(f"gate v2 {args.stage} {summary['result'].upper()}")
    return EXIT[summary["result"]]


if __name__ == "__main__":
    raise SystemExit(main())
