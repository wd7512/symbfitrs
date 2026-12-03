"""Gate for fitter changes: fixed case sets across all benchmark suites.

``build`` freezes each suite's exported problems (``results/<suite>_rust/problems.json``)
with a fixed reference loss (the suite's certified value, or the best any solver found in its
full merged run) and the suite's own success rule. Cases are split into dev and test by group
(suite/model: a whole NIST problem, MGH function, synthetic family or tuning equation is on
one side), so a rule picked on dev is judged on families it never saw.

Tiers (``data/gate/<tier>.json``, problems.json format):
  quick  16 dev cases each from NIST, MGH and synthetic (48), seconds; for iterating
  dev    up to 150 dev cases per suite; for choosing rules
  test   up to 150 test cases per suite; for accepting a change
  rank   every candidate equation on the SAGE-Fit curves and 100 Stringer cells, 10 and 100 ms

``run`` runs the fitter (the local ``symbfitrs`` package, one thread) on a tier: success per
suite at each budget (main checkpoint 5 ms), or, on ``rank``, ranking quality. ``--baseline`` compares with the records of an earlier run.

Acceptance, fixed before any experiment (test tier, ``rank`` tier, 3 repeats for timing):
  gain     mean-over-suites success at 5 ms up >= 1.0 pp, or median fit time down >= 10%
           with success at 5 ms within 0.5 pp
  and      no budget down > 0.5 pp, no suite down > 2 pp at 5 ms, and Kendall tau at 10 and
           100 ms down by no more than 0.02
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG_DIR

SUITES = [
    "nist_strd",
    "mgh",
    "fitbenchmarking",
    "sagefit_spb",
    "synthetic_scale",
    "stringer2019_gratings",
]
GATE_DIR = Path("data/gate")
BUDGETS = [1.0, 5.0, 10.0, 25.0]
RANK_BUDGETS = [10.0, 100.0]
MAIN_MS = 5.0
TEST_SHARE = 0.4
# tier -> (side of the split, suites, cases per suite)
TIERS = {
    "quick": ("dev", ["nist_strd", "mgh", "synthetic_scale"], 16),
    "dev": ("dev", SUITES, 150),
    "test": ("test", SUITES, 150),
}
RANK_CURVES = {"sagefit_spb": None, "stringer2019_gratings": 100}  # None = all curves
FITTER = "symbfitrs"  # the fitter's label in records
BASELINE = "baseline"


def _side(group: str) -> str:
    h = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < TEST_SHARE else "dev"


def _refs(records: Path) -> pd.Series:
    """Fixed per-problem reference from a suite's full merged run."""
    from .report import load_records
    from .scoring import fill_reference

    _, fits, _ = load_records(records)
    return fill_reference(fits).groupby("problem").ref.first()


def _sample(cases: list[tuple[int, int]], groups: list[str], n: int, rng) -> list:
    """Up to n cases, spread over groups (one per group per round, random order)."""
    order = rng.permutation(len(cases))
    seen: dict[str, int] = {}
    ranked = []
    for i in order:
        g = groups[i]
        ranked.append((seen.get(g, 0), len(ranked), cases[i]))
        seen[g] = seen.get(g, 0) + 1
    return [c for *_, c in sorted(ranked)[:n]]


def build(
    results: Path = Path("results"),
    out: Path = GATE_DIR,
    seed: int = 0,
    allow_live_ref: bool = False,
    all_starts: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    tiers: dict[str, list] = {t: [] for t in [*TIERS, "rank"]}
    for suite in SUITES:
        d = results / f"{suite}_rust"
        if not (d / "problems.json").exists():  # export only; no fitting needed for this
            from .experiment import load_config
            from .fitter.run import export_config

            d.mkdir(parents=True, exist_ok=True)
            export_config(load_config(CONFIG_DIR / f"{suite}.toml"),
                          d / "problems.json")  # fmt: skip
        doc = json.loads((d / "problems.json").read_text())
        cfg = doc["meta"]["config"]
        merged = d / "records.jsonl"
        refs = _refs(merged) if merged.exists() else pd.Series(dtype=float)
        side_cases: dict[str, tuple[list, list]] = {"dev": ([], []), "test": ([], [])}
        probs = doc["problems"]
        for i, pb in enumerate(probs):
            rec = pb["record"]
            ref_mode = "given"
            if rec["ref_mode"] in ("best_found", "given_or_best"):
                if pb["pid"] in refs.index:
                    ref = float(refs[pb["pid"]])
                elif allow_live_ref:
                    ref = (
                        float(rec["ref_loss"]) if rec.get("ref_loss") is not None else float("nan")
                    )
                    ref_mode = rec["ref_mode"]
                else:
                    raise SystemExit(f"{suite}: no merged run with {pb['pid']}; run it first")
            else:
                ref = 0.0 if rec["ref_mode"] == "none" else float(rec["ref_loss"])
            group = f"{suite}/{rec['model']}"
            rec.update(
                suite=suite,
                ref_loss=None if np.isnan(ref) else ref,
                ref_mode=ref_mode,
                gate_group=group,
                gate_mode=cfg.get("success", "absolute"),
                gate_target=cfg["targets"][0],
                gate_floor=cfg.get("relative_floor", 1e-20),
            )
            cases, groups = side_cases[_side(group)]
            for s in range(len(pb["starts"])):
                cases.append((i, s))
                groups.append(group)
        for tier, (side, suites, n) in TIERS.items():
            if suite not in suites:
                continue
            cases, groups = side_cases[side]
            if all_starts and tier == "test":
                cases = side_cases["dev"][0] + side_cases["test"][0]
            selected = cases if all_starts and tier == "test" else _sample(cases, groups, n, rng)
            picked: dict[int, list[int]] = {}
            for i, s in selected:
                picked.setdefault(i, []).append(s)
            for i, ss in picked.items():
                pb = dict(probs[i])
                pb["starts"] = [pb["starts"][s] for s in sorted(ss)]
                tiers[tier].append(pb)
        if suite in RANK_CURVES:  # ranking needs every candidate and start of a curve
            curves = sorted({pb["record"]["curve"] for pb in probs})
            if not all_starts and (k := RANK_CURVES[suite]) is not None and k < len(curves):
                curves = list(rng.choice(curves, k, replace=False))
            keep = set(curves)
            tiers["rank"] += [dict(pb) for pb in probs if pb["record"]["curve"] in keep]
    out.mkdir(parents=True, exist_ok=True)
    for tier, probs in tiers.items():
        meta = {"experiment": f"gate_{tier}", "config": {"name": f"gate_{tier}"}}
        doc = {"meta": meta, "problems": probs}
        (out / f"{tier}.json").write_text(json.dumps(doc, allow_nan=False))
        n_cases = sum(len(pb["starts"]) for pb in probs)
        n_models = len({(pb["expr"], *pb["variables"]) for pb in probs})
        print(f"{tier:5s}: {n_cases} cases, {len(probs)} problems, {n_models} models")


RULE_COLS = ["ref_loss", "ref_mode", "gate_mode", "gate_target", "gate_floor"]


def score_gate(
    records: Path, budgets: list[float] = BUDGETS, rules: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Per-fit success and time-to-target under the case's own suite rule.

    ``rules`` (RULE_COLS indexed by problem) replaces the reference and rule stored in the
    records, so an earlier run is judged by the same targets as the current one.
    """
    from .report import load_records
    from .scoring import score

    _, fits, _ = load_records(records)
    if rules is not None:
        fits = fits.drop(columns=RULE_COLS, errors="ignore").join(rules, on="problem")
    parts = []
    for (mode, target, floor), g in fits.groupby(["gate_mode", "gate_target", "gate_floor"]):
        scored = score(g, budgets, [target], mode, floor)
        for b in budgets:
            scored[f"ok_{b:g}"] = scored[f"ok_{target:.0e}_{b:g}ms"]
        scored["ttt"] = scored[f"ttt_{target:.0e}"]
        parts.append(scored)
    return pd.concat(parts)


def table(df: pd.DataFrame, baseline: str) -> str:
    main = f"ok_{MAIN_MS:g}"
    per_suite = df.pivot_table(index="solver", columns="suite", values=main, aggfunc="mean")
    per_suite = per_suite[[s for s in SUITES if s in per_suite.columns]]
    # overall = mean over suites, so a large suite does not dominate
    overall = {f"{b:g} ms": df.groupby(["solver", "suite"])[f"ok_{b:g}"].mean()
               .groupby("solver").mean() for b in BUDGETS}  # fmt: skip
    t = pd.concat([pd.DataFrame(overall), per_suite.add_prefix(f"{MAIN_MS:g} ms ")], axis=1)
    lines = ["success (mean over suites; per-suite columns at the main checkpoint)", ""]
    lines.append(t.map(lambda v: f"{v:.1%}").to_markdown())
    if baseline in t.index:
        delta = (t - t.loc[baseline]) * 100
        lines += ["", f"change vs {baseline} (percentage points)", ""]
        lines.append(delta.drop(index=baseline).map(lambda v: f"{v:+.1f}").to_markdown())
    g = df.groupby("solver")
    speed = pd.DataFrame(
        {
            "median fit ms": g.elapsed_ms.median().map("{:.3f}".format),
            "median ms to target": g.ttt.median().map("{:.3f}".format),
            "failures": g.status.apply(lambda s: s.str.startswith("fail").sum()),
            "overruns (>10%)": g.elapsed_ms.apply(lambda s: (s > 1.1 * max(BUDGETS)).sum()),
            "fits": g.size(),
        }
    )
    lines += ["", "speed and failures", "", speed.to_markdown()]
    return "\n".join(lines)


def rank_table(df: pd.DataFrame) -> str:
    """Ranking quality per suite; never averaged with fitting success."""
    from .scoring import ranking_scores

    lines = []
    for suite, g in df.groupby("suite"):
        t = ranking_scores(g, RANK_BUDGETS)
        t.columns = [f"{kind} @ {b:g} ms" for kind, b in t.columns]
        lines += [f"{suite}: {g.curve.nunique()} curves", "", t.to_markdown(floatfmt=".3f"), ""]
    return "\n".join(lines)


def merge_gate_shards(parts: list[Path], out: Path) -> Path:
    """Merge complete shards with disjoint fit keys and matching run metadata."""
    if not parts:
        raise ValueError("no shards supplied")
    metas, fits, indices, keys = [], [], set(), set()
    signature = None
    for path in parts:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not records or records[0].get("type") != "meta" or records[-1].get("type") != "end":
            raise ValueError(f"{path}: missing shard metadata or completion marker")
        meta, rows, end = records[0], records[1:-1], records[-1]
        if (
            any(row.get("type") != "fit" for row in rows)
            or meta.get("n_jobs") != len(rows)
            or end.get("completed") != len(rows)
            or meta.get("skipped")
        ):
            raise ValueError(f"{path}: incomplete shard")
        coord = meta.get("shard")
        if not isinstance(coord, list) or len(coord) != 2:
            raise ValueError(f"{path}: missing shard coordinates")
        idx, total = coord
        if not all(type(v) is int for v in coord) or not 0 <= idx < total or idx in indices:
            raise ValueError(f"{path}: invalid or duplicate shard coordinates {coord}")
        fields = ("experiment", "config", "package", "threads", "deadline_ms", "fixture_sha256")
        current = (total, *(meta.get(f) for f in fields))
        if signature is not None and current != signature:
            raise ValueError(f"{path}: incompatible shard metadata")
        signature = current
        indices.add(idx)
        for row in rows:
            key = (row["solver"], row["problem"], row["start"])
            if key in keys:
                raise ValueError(f"{path}: duplicate fit {key}")
            keys.add(key)
        metas.append(meta)
        fits.extend(rows)
    if len(indices) != signature[0]:
        raise ValueError(f"expected {signature[0]} shards, received {sorted(indices)}")
    if not fits:
        raise ValueError("shards contain no fits")

    out.parent.mkdir(parents=True, exist_ok=True)
    merged = {k: v for k, v in metas[0].items() if k != "shard"}
    merged.update(n_jobs=len(fits), merged_shards=len(parts))
    records = [merged, *fits, {"type": "end", "completed": len(fits)}]
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    return out


def _rank_regressions(
    base_df: pd.DataFrame, cand_df: pd.DataFrame, max_tau_drop: float
) -> list[str]:
    from .scoring import ranking_scores

    failures: list[str] = []
    for suite in sorted(set(cand_df["suite"])):
        b_sub = base_df[base_df["suite"] == suite]
        c_sub = cand_df[cand_df["suite"] == suite]
        if b_sub.empty or c_sub.empty:
            continue
        b_rank = ranking_scores(b_sub, RANK_BUDGETS)
        c_rank = ranking_scores(c_sub, RANK_BUDGETS)
        if (
            b_rank is None
            or c_rank is None
            or BASELINE not in b_rank.index
            or FITTER not in c_rank.index
        ):
            continue
        for b in RANK_BUDGETS:
            bt = float(b_rank.loc[BASELINE, ("tau", b)])
            ct = float(c_rank.loc[FITTER, ("tau", b)])
            if np.isfinite(bt) and (not np.isfinite(ct) or ct < bt - max_tau_drop):
                failures.append(f"{suite} tau@{b:g}ms regressed {bt:.3f} -> {ct:.3f}")
    return failures


def compare_records(
    baseline: Path,
    candidate: Path,
    tier: str = "test",
    min_speedup: float = 1.05,
    require_speedup: bool = True,
    strict: bool = False,
    summary_out: Path | None = None,
):
    """Compare paired baseline and candidate gate records with the dual SPRT gate."""
    from .report import load_records
    from .scoring import fill_reference
    from .sprt import DualGateConfig, evaluate_paired_frames

    budgets = RANK_BUDGETS if tier == "rank" else BUDGETS
    _, b_raw, _ = load_records(baseline)
    _, c_raw, _ = load_records(candidate)
    b_raw = b_raw.query("solver == @FITTER")
    c_raw = c_raw.query("solver == @FITTER")
    if b_raw.empty:
        raise SystemExit(f"{baseline} has no {FITTER} fits")
    if c_raw.empty:
        raise SystemExit(f"{candidate} has no {FITTER} fits")
    shared = fill_reference(pd.concat([b_raw, c_raw], ignore_index=True))
    rules = shared.groupby("problem")[RULE_COLS].first()
    rules["ref_loss"] = shared.groupby("problem")["ref"].first()
    rules["ref_mode"] = "given"
    base_df = score_gate(baseline, budgets, rules).query("solver == @FITTER")
    cand_df = score_gate(candidate, budgets, rules).query("solver == @FITTER")
    if set(zip(base_df.problem, base_df.start, strict=True)) != set(
        zip(cand_df.problem, cand_df.start, strict=True)
    ):
        raise SystemExit(
            f"{baseline} and {candidate} were not run on the same (problem, start) cases"
        )

    both = pd.concat([base_df.assign(solver=BASELINE), cand_df])
    text = rank_table(both) if tier == "rank" else table(both, BASELINE)

    cfg = DualGateConfig(
        target_speedup=min_speedup,
        require_speedup=require_speedup,
        quality_min_samples=min(20, len(cand_df)),
        speed_min_samples=min(3, max(1, len(cand_df) // 20)),
    )
    res = evaluate_paired_frames(base_df, cand_df, budgets, cfg=cfg)
    if tier == "rank":
        rank_fails = _rank_regressions(base_df.assign(solver=BASELINE), cand_df, cfg.max_tau_drop)
        if rank_fails:
            res.hard_failures.extend(rank_fails)
            res.decision = "fail"
            res.reason = rank_fails[0]

    report = text + "\n\n" + res.to_markdown(f"Gate {tier} paired dual-gate") + "\n"
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(report)
    print(report)
    if strict and res.decision != "pass":
        raise SystemExit(1)
    return res


def run(
    tier: str,
    baseline: Path | None = None,
    out: Path | None = None,
    shard: tuple[int, int] | None = None,
    sprt: bool = False,
    min_speedup: float = 1.05,
    require_speedup: bool = True,
    strict: bool = False,
    summary_out: Path | None = None,
) -> None:
    from .fitter.run import bench_package

    problems = GATE_DIR / f"{tier}.json"
    if not problems.exists():
        raise SystemExit(f"{problems} missing: run `python -m bench gate build` first")
    out = out or Path("results") / "gate" / f"{tier}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    budgets = RANK_BUDGETS if tier == "rank" else BUDGETS
    bench_package(problems, out, budgets, shard=shard)
    if baseline is not None and (sprt or strict):
        compare_records(
            baseline,
            out,
            tier=tier,
            min_speedup=min_speedup,
            require_speedup=require_speedup if sprt else False,
            strict=strict,
            summary_out=summary_out or out.with_suffix(".md"),
        )
        return
    df = score_gate(out, budgets)
    if baseline is not None:
        rules = df.groupby("problem")[RULE_COLS].first()
        old = score_gate(baseline, budgets, rules).query("solver == @FITTER")
        if old.empty:
            raise SystemExit(f"{baseline} has no {FITTER} fits on {problems}")
        if set(zip(old.problem, old.start, strict=True)) != set(
            zip(df.problem, df.start, strict=True)
        ):
            raise SystemExit(f"{baseline} was not run on the same cases as {problems}")
        df = pd.concat([old.assign(solver=BASELINE), df])
    text = rank_table(df) if tier == "rank" else table(df, BASELINE)
    (summary_out or out.with_suffix(".md")).write_text(text + "\n")
    print(text)
