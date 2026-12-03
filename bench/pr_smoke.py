"""Layer 2 PR paired smoke & speed check across two isolated Python environments.

Runs alternating paired rounds on data-free suites (``quick`` synthetic + ``mgh`` +
``empirical_bayes`` synthetic check) in the same runner process/VM so CPU scheduling noise
cancels out, with SPRT early stopping on quality regression or clear slowdown.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from .config import CONFIG_DIR, SINGLE_THREAD_ENV
from .experiment import load_config
from .fitter.run import export_config
from .scoring import score
from .sprt import DualGateConfig, combine_dual_gate, indexed_cases, paired_keys, score_quality_pair

WORKER = Path(__file__).resolve().with_name("smoke_worker.py")
SMOKE_SUITES = ("quick", "mgh")
BUDGETS = [1.0, 5.0, 10.0, 25.0]


def build_smoke_fixture(out: Path) -> Path:
    """Export self-contained suites (quick synthetic + MGH) into one paired fixture JSON."""
    problems: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name in SMOKE_SUITES:
            cfg = load_config(CONFIG_DIR / f"{name}.toml")
            part = tmp_dir / f"{name}.json"
            export_config(cfg, part)
            doc = json.loads(part.read_text())
            mode = cfg.success
            target = cfg.targets[0]
            floor = getattr(cfg, "relative_floor", 1e-20)
            for pb in doc["problems"]:
                rec = pb["record"]
                rec.update(
                    suite=name,
                    gate_mode=mode,
                    gate_target=target,
                    gate_floor=floor,
                )
                problems.append(pb)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {"experiment": "pr_smoke"}, "problems": problems}))
    return out


def _score_pair_records(
    base_records: list[dict], cand_records: list[dict], budgets: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score paired records together so best_found / given_or_best references match."""
    b_raw = pd.DataFrame(base_records).assign(_role="base")
    c_raw = pd.DataFrame(cand_records).assign(_role="cand")
    df = pd.concat([b_raw, c_raw], ignore_index=True)
    parts = []
    for (mode, target, floor), g in df.groupby(["gate_mode", "gate_target", "gate_floor"]):
        scored = score(g, budgets, [float(target)], str(mode), float(floor))
        scored["ok_main"] = scored[f"ok_{float(target):.0e}_{5.0:g}ms"]
        scored["ok_end"] = scored[f"ok_{float(target):.0e}_{max(budgets):g}ms"]
        parts.append(scored)
    both = pd.concat(parts)
    b_df = both[both["_role"] == "base"].sort_values(["problem", "start"]).reset_index(drop=True)
    c_df = both[both["_role"] == "cand"].sort_values(["problem", "start"]).reset_index(drop=True)
    return b_df, c_df


def _run_worker(
    python_exe: str,
    problems_path: Path,
    out_path: Path,
    seed: int,
    with_eb: bool,
    cwd: Path,
) -> dict:
    import os

    env = {**os.environ, **SINGLE_THREAD_ENV}
    cmd = [
        python_exe,
        str(WORKER),
        "--problems",
        str(problems_path),
        "--out",
        str(out_path),
        "--budgets",
        ",".join(f"{b:g}" for b in BUDGETS),
        "--seed",
        str(seed),
    ]
    if with_eb:
        cmd.append("--eb")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)
    return json.loads(out_path.read_text())


def run_pr_smoke(
    base_python: str,
    cand_python: str,
    rounds: int = 5,
    min_rounds: int = 2,
    min_speedup: float = 1.0,
    require_speedup: bool = False,
    discard_first: bool = True,
    strict: bool = False,
    summary_out: Path | None = None,
    json_out: Path | None = None,
) -> int:
    if not math.isfinite(min_speedup) or min_speedup <= 0:
        raise ValueError("min_speedup must be finite and positive")
    if min_rounds < 1 or rounds - int(discard_first and rounds > 1) < min_rounds:
        raise ValueError("rounds must cover the minimum measured rounds after warmup")
    cfg = DualGateConfig(
        target_speedup=min_speedup,
        require_speedup=require_speedup,
        speed_min_samples=min_rounds,
        speed_max_looks=rounds - int(discard_first and rounds > 1) - min_rounds + 1,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fixture = build_smoke_fixture(tmp_dir / "smoke_problems.json")
        votes: dict[tuple, list[int]] = {}
        log_speedups: list[float] = []
        hard_failures: list[str] = []
        eb_notes: list[str] = []
        res = None

        for rnd in range(rounds):
            order = [("base", base_python), ("cand", cand_python)]
            if rnd % 2 == 1:
                order.reverse()
            out_docs = {}
            for role, py in order:
                out_docs[role] = _run_worker(
                    py,
                    fixture,
                    tmp_dir / f"r{rnd}_{role}.json",
                    seed=42 + rnd,
                    with_eb=(rnd == 0),
                    cwd=tmp_dir,
                )

            b_doc, c_doc = out_docs["base"], out_docs["cand"]
            if rnd == 0 and "eb" in b_doc and "eb" in c_doc:
                b_eb, c_eb = b_doc["eb"], c_doc["eb"]
                if not c_eb["ok"]:
                    hard_failures.append(
                        f"empirical_bayes invariant failed (rmse_eb={c_eb['rmse_eb']:.3g} "
                        f"vs ind={c_eb['rmse_ind']:.3g}, used={c_eb['used']})"
                    )
                eb_ratio = b_eb["wall_s"] / c_eb["wall_s"] if c_eb["wall_s"] > 0 else float("nan")
                eb_notes.append(
                    f"EB check: ok={c_eb['ok']}, rmse {c_eb['rmse_eb']:.3g} "
                    f"(base {b_eb['rmse_eb']:.3g}), speedup {eb_ratio:.2f}x"
                )

            b_df, c_df = _score_pair_records(b_doc["records"], c_doc["records"], BUDGETS)
            key = lambda r: (r["problem"], r["start"])  # noqa: E731
            expected = indexed_cases(
                (
                    {"problem": pb["pid"], "start": start}
                    for pb in json.loads(fixture.read_text())["problems"]
                    for start, _ in pb["starts"]
                ),
                key,
                "smoke fixture",
            )
            b_cases = indexed_cases(b_df.to_dict("records"), key, "baseline smoke")
            c_cases = indexed_cases(c_df.to_dict("records"), key, "candidate smoke")
            paired_keys(expected, b_cases, "smoke fixture vs baseline")
            keys = paired_keys(expected, c_cases, "smoke fixture vs candidate")
            warmup = discard_first and rnd == 0 and rounds > 1
            if warmup:
                print("[warmup] round 0 completed (discarded for cold start)", flush=True)
            for k in keys:
                br, cr = b_cases[k], c_cases[k]
                settled = "deadline" not in (br["status"], cr["status"])
                # Deadline-dependent progress is assessed at the checkpoints.
                q, fail = score_quality_pair(
                    float(br["best_loss"]),
                    float(cr["best_loss"]),
                    base_nonfinite=int(br["n_nonfinite"]),
                    cand_nonfinite=int(cr["n_nonfinite"]),
                    base_status=str(br["status"]),
                    cand_status=str(cr["status"]),
                    rtol=cfg.loss_rtol,
                    atol=cfg.loss_atol,
                    label=f"r{rnd}/{k}",
                )
                if fail:
                    hard_failures.append(fail)
                elif settled and q < 0:
                    hard_failures.append(f"{k}: settled final loss regressed")
                elif not settled:
                    deadline_q, deadline_fail = score_quality_pair(
                        float(br["best_loss"]),
                        float(cr["best_loss"]),
                        rtol=cfg.deadline_loss_rtol,
                        atol=cfg.loss_atol,
                        label=f"r{rnd}/{k} deadline",
                    )
                    if deadline_fail:
                        hard_failures.append(deadline_fail)
                    elif deadline_q < 0:
                        hard_failures.append(f"{k}: deadline final loss regressed")
                if not warmup:
                    for checkpoint in ("ok_main", "ok_end"):
                        b_hit, c_hit = bool(br[checkpoint]), bool(cr[checkpoint])
                        votes.setdefault((*k, checkpoint), []).append(int(c_hit) - int(b_hit))

            if warmup and not hard_failures:
                continue
            q_scores = [
                -1 if outcomes.count(-1) > len(outcomes) / 2 else max(0, max(outcomes))
                for outcomes in votes.values()
            ]
            bw, cw = float(b_doc["wall_s"]), float(c_doc["wall_s"])
            if math.isfinite(bw) and math.isfinite(cw) and bw > 0 and cw > 0:
                log_speedups.append(math.log(bw / cw))

            res = combine_dual_gate(
                q_scores,
                log_speedups,
                cfg,
                hard_failures=hard_failures,
                extra={"eb": eb_notes},
            )
            print(
                f"[round {rnd}] decision={res.decision} WDL={res.wdl[0]}/{res.wdl[1]}/{res.wdl[2]} "
                f"speedup={res.speedup_geo:.3f}x "
                f"speed={res.speed.status}",
                flush=True,
            )
            if res.hard_failures:
                break
            timing_disagreement = any(-1 in outcomes for outcomes in votes.values())
            if (
                len(log_speedups) >= min_rounds
                and not timing_disagreement
                and res.decision == "pass"
            ):
                break

        assert res is not None
        if len(log_speedups) < min_rounds and res.decision != "fail":
            res.decision = "continue"
            res.reason = "insufficient valid paired timing rounds"
        if res.decision == "pass" and any(
            0 < outcomes.count(-1) * 2 == len(outcomes) for outcomes in votes.values()
        ):
            res.decision = "continue"
            res.reason = "paired checkpoint repeats split evenly"
        # Apply the configured timing floor to the measured ratio.
        if (
            res.decision != "fail"
            and math.isfinite(res.speedup_geo)
            and res.speedup_geo < min_speedup
        ):
            res.decision = "fail"
            res.reason = f"paired speedup {res.speedup_geo:.3f}x < floor {min_speedup:.3f}x"

        missed = [k for k, outcomes in votes.items() if outcomes.count(-1) > len(outcomes) / 2]
        if missed:
            eb_notes.extend(f"Repeated target miss: {case}" for case in missed[:10])
        md = res.to_markdown("Layer 2 PR Paired Smoke & Speed Check")
        if eb_notes:
            md += "\n- " + "\n- ".join(eb_notes)
        md += "\n"
        print("\n" + md)
        if summary_out is not None:
            summary_out.parent.mkdir(parents=True, exist_ok=True)
            summary_out.write_text(md)
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(res.to_dict(), indent=2) + "\n")

        if strict and res.decision != "pass":
            return 1
        return 0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m bench.pr_smoke", description=__doc__)
    ap.add_argument("--base-python", default=sys.executable)
    ap.add_argument("--cand-python", default=sys.executable)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--min-rounds", type=int, default=2)
    ap.add_argument("--min-speedup", type=float, default=0.95)
    ap.add_argument("--require-speedup", action="store_true")
    ap.add_argument("--no-discard-first", dest="discard_first", action="store_false")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    code = run_pr_smoke(
        args.base_python,
        args.cand_python,
        rounds=args.rounds,
        min_rounds=args.min_rounds,
        min_speedup=args.min_speedup,
        require_speedup=args.require_speedup,
        discard_first=args.discard_first,
        strict=args.strict,
        summary_out=args.summary_out,
        json_out=args.json_out,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
