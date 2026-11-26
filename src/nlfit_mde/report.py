"""Summaries, decision rule and outputs (markdown, CSV, plots)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .scoring import ok_col, score

SOLVER_ORDER = list(config.SOLVER_NAMES)


def load_records(path: Path) -> tuple[dict, pd.DataFrame, dict]:
    meta, fits, tail = {}, [], {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # half-written final line after a kill
                continue
            kind = rec.get("type")
            if kind == "meta":
                meta = rec
            elif kind == "fit":
                fits.append(rec)
            else:
                tail[kind] = rec
    return meta, pd.DataFrame(fits), tail


def _pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def _md(df: pd.DataFrame, **kw) -> str:
    return df.to_markdown(**kw)


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    return df.reindex([s for s in SOLVER_ORDER if s in df.index])


def success_table(df: pd.DataFrame, by: str | None, target: float) -> pd.DataFrame:
    cols = {f"{b} ms": ok_col(target, b) for b in config.BUDGETS_MS}
    if by is None:
        t = df.groupby("solver")[list(cols.values())].mean()
        t.columns = list(cols)
    else:
        t = df.groupby(["solver", by])[list(cols.values())].mean().unstack(by)
        label = {v: k for k, v in cols.items()}
        t.columns = [f"{grp} @ {label[v]}" for v, grp in t.columns]
    return _ordered(t)


def pooled_success(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for tg in config.TARGETS:
        t = success_table(df, None, tg)
        t.columns = [f"≤{tg:.0e} @ {c}" for c in t.columns]
        parts.append(t)
    return pd.concat(parts, axis=1)


def multistart_success(df: pd.DataFrame) -> pd.DataFrame:
    """Best of the near+far start, run sequentially: per-start budget B => total 2B."""
    out = {}
    for tg in config.TARGETS:
        for b in config.BUDGETS_MS:
            per_pair = df.groupby(["solver", "problem"])[ok_col(tg, b)].any()
            out[f"≤{tg:.0e} @ {2 * b} ms total"] = per_pair.groupby("solver").mean()
    return _ordered(pd.DataFrame(out))


def outcome_table(df: pd.DataFrame) -> pd.DataFrame:
    status = df.status.str.split(":").str[0]
    t = pd.crosstab(df.solver, status)
    t["runs w/ non-finite trials"] = df.groupby("solver").had_nonfinite.sum()
    t["final best loss non-finite"] = df.groupby("solver").best_loss.apply(
        lambda s: (~np.isfinite(s)).sum()
    )
    return _ordered(t)


def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for s, g in df.groupby("solver"):
        iters = (
            np.concatenate([np.asarray(x, float) for x in g.iter_ms]) if len(g) else np.array([])
        )
        ok = g[ok_col(config.TARGETS[0], max(config.BUDGETS_MS))]
        rows[s] = {
            "success ≤1e-6 @25ms": _pct(ok.mean()),
            "median time-to-1e-6 (ms, successes)": g["ttt_1e-06"].median(),
            "median time-to-1e-10 (ms, successes)": g["ttt_1e-10"].median(),
            "median iter (ms)": np.median(iters) if iters.size else np.nan,
            "p90 iter (ms)": np.percentile(iters, 90) if iters.size else np.nan,
            "median #iter": g.n_iter.median(),
            "median nfev": g.nfev.median(),
            "median njev": g.njev.median(),
            "fev time total (ms)": g.fev_ms.sum(),
            "jev time total (ms)": g.jev_ms.sum(),
            "µs / fev": 1e3 * g.fev_ms.sum() / max(g.nfev.sum(), 1),
            "µs / jev": 1e3 * g.jev_ms.sum() / max(g.njev.sum(), 1),
            "max run elapsed (ms)": g.elapsed_ms.max(),
            "fits/s (end-to-end)": len(g) / (g.job_wall_ms.sum() / 1e3),
        }
    return _ordered(pd.DataFrame(rows).T)


def checkpoint_loss_table(df: pd.DataFrame, budget: float) -> pd.DataFrame:
    t = df.pivot_table(
        index=["family", "p", "start"], columns="solver", values=f"best_{budget}ms", aggfunc="min"
    )
    t = t[[s for s in SOLVER_ORDER if s in t.columns]]
    return t.map(lambda v: "inf" if not np.isfinite(v) else f"{v:.1e}")


def decide(df: pd.DataFrame, costs: pd.DataFrame) -> list[str]:
    tg = config.TARGETS[0]
    mid = [b for b in config.BUDGETS_MS if 5 <= b <= 25]
    early = [b for b in config.BUDGETS_MS if b <= 5]
    g = df.groupby("solver")
    score_mid = g[[ok_col(tg, b) for b in mid]].mean().mean(axis=1)
    score_early = g[[ok_col(tg, b) for b in early]].mean().mean(axis=1)
    score_25 = g[ok_col(tg, max(config.BUDGETS_MS))].mean()
    rank = pd.DataFrame(
        {
            "score": score_mid,
            "iter": costs["median iter (ms)"].astype(float),
            "fps": costs["fits/s (end-to-end)"].astype(float),
        }
    ).sort_values(["score", "iter", "fps"], ascending=[False, True, False])
    lines = [
        "Ranking by mean success (≤1e-6) over the 5/10/25 ms checkpoints "
        "(tie-breaks: median iteration time, then throughput):",
        "",
    ]
    for i, (s, r) in enumerate(rank.iterrows(), 1):
        lines.append(
            f"{i}. **{s}** — {_pct(r.score)} (median iter {r.iter:.3f} ms, {r.fps:.0f} fits/s)"
        )
    winner = rank.index[0]
    lines += ["", f"**Preferred method: `{winner}`.**", ""]
    lines.append("Per-family winners (mean success ≤1e-6 over 5–25 ms):")
    for fam, gf in df.groupby("family"):
        sc = (
            gf.groupby("solver")[[ok_col(tg, b) for b in mid]]
            .mean()
            .mean(axis=1)
            .sort_values(ascending=False)
        )
        lines.append(f"- {fam}: " + ", ".join(f"{s} {_pct(v)}" for s, v in sc.items()))
    best_early, best_late = score_early.idxmax(), score_25.idxmax()
    if best_early != best_late and score_25[best_late] > score_25[best_early]:
        lines += [
            "",
            f"Cheap/robust split: `{best_early}` leads at 1–5 ms ({_pct(score_early[best_early])}) "
            f"but `{best_late}` dominates at 25 ms ({_pct(score_25[best_late])}). "
            f"Next experiment: test a `{best_early}` → `{best_late}` fallback.",
        ]
    return lines


def build_report(
    records: Path, out_dir: Path, run_info: dict | None, t_invocation: float, plot: bool = True
) -> None:
    meta, fits, tail = load_records(records)
    if fits.empty:
        print("No completed fit records found.")
        return
    df = score(fits)
    n_expected = meta.get(
        "n_jobs", len(config.FAMILIES) * len(config.PARAM_COUNTS) * 2 * len(config.SOLVER_NAMES)
    )
    complete = len(df) == n_expected
    fallback = sorted(df.loc[df.solver_label.str.contains("fallback"), "family"].unique())

    costs = cost_table(df)
    sections: list[tuple[str, str]] = []

    inv = {
        "completed fits": f"{len(df)} / {n_expected}"
        + ("" if complete else "  **INCOMPLETE COVERAGE**"),
        "worker import (s)": meta.get("import_s"),
        "problem setup (s)": meta.get("problem_setup_s"),
        "solver warm-up (s)": meta.get("warmup_s"),
        "timed solver loop (s)": tail.get("end", {}).get("loop_s"),
        "sum of per-run solver time (s)": df.elapsed_ms.sum() / 1e3,
        "nominal budget (s)": n_expected * config.RUN_DEADLINE_MS / 1e3,
        "overall fits/s (loop)": len(df) / tail["end"]["loop_s"] if "end" in tail else None,
        "worker total (s)": tail.get("end", {}).get("worker_total_s"),
        "BLAS threadpools": ", ".join(
            f"{t['internal_api']}×{t['num_threads']}" for t in meta.get("threadpools", [])
        )
        or "not visible to threadpoolctl (e.g. Accelerate)",
        "thread env": ", ".join(f"{k}={v}" for k, v in meta.get("thread_env", {}).items()),
        "versions": f"python {meta.get('python')}, numpy {meta.get('numpy')}, scipy {meta.get('scipy')} ({meta.get('machine')})",
    }
    if run_info:
        inv["worker wall incl. spawn (s)"] = run_info["worker_wall_s"]
        inv["killed by watchdog"] = run_info["killed_by_watchdog"]
    if "truncated" in tail:
        inv["truncated by global deadline"] = True
    inv_df = pd.DataFrame(
        {"value": {k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in inv.items()}}
    )
    sections.append(("Invocation & coverage", _md(inv_df)))

    pooled = pooled_success(df).map(_pct)
    sections.append(("Success rate (pooled, all 24 runs per solver)", _md(pooled)))
    for by, title in [("family", "family"), ("p", "parameter count"), ("regime", "regime")]:
        for tg in config.TARGETS:
            t = success_table(df, by, tg).map(_pct)
            sections.append((f"Success ≤{tg:.0e} by {title}", _md(t)))
    sections.append(
        ("Multi-start (best of near + far, budgets added)", _md(multistart_success(df).map(_pct)))
    )
    sections.append(("Outcomes (termination status counts)", _md(outcome_table(df))))
    sections.append(
        (
            "Cost: time to target, iterations, evaluations, throughput",
            _md(costs, floatfmt=".3g")
            + "\n\nIteration definitions (solver-specific, not directly comparable): "
            + "; ".join(f"`{s.name}`: {s.iteration_meaning}" for s in _solvers()),
        )
    )
    for b in config.BUDGETS_MS:
        sections.append(
            (f"Best loss at {b} ms (per problem and start)", _md(checkpoint_loss_table(df, b)))
        )
    decision = decide(df, costs)
    sections.append(("Decision", "\n".join(decision)))

    notes = []
    if fallback:
        notes.append(
            f"`varpro_lm` has no conditionally linear parameters on {', '.join(fallback)} and runs as "
            "plain LM there (labelled `varpro_lm (LM fallback)` in records.csv)."
        )
    if not complete:
        notes.append("Coverage is incomplete: missing runs are NOT counted as failures.")
    notes.append(
        "High-order mixtures (p ≥ 32) are deliberately poorly identifiable and are reported as a separate regime."
    )
    notes.append(
        f"Total invocation time (including reporting): {time.perf_counter() - t_invocation:.2f} s."
    )

    md = ["# Nonlinear fitting MDE — results", ""]
    for title, body in sections:
        md += [f"## {title}", "", body, ""]
    md += ["## Notes", ""] + [f"- {n}" for n in notes]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    flat = df.drop(columns=["hist_t_ms", "hist_loss", "iter_ms"])
    flat.to_csv(out_dir / "records.csv", index=False)

    if plot:
        from .plotting import plot_success_vs_time

        plot_success_vs_time(df, out_dir)

    # ---- console ----
    show = {
        "Invocation & coverage",
        "Success rate (pooled, all 24 runs per solver)",
        "Success ≤1e-06 by family",
        "Success ≤1e-06 by regime",
        "Multi-start (best of near + far, budgets added)",
        "Outcomes (termination status counts)",
        "Cost: time to target, iterations, evaluations, throughput",
        "Decision",
    }
    for title, body in sections:
        if title in show:
            print(f"\n## {title}\n\n{body}")
    print("\n" + "\n".join(f"- {n}" for n in notes))
    print(
        f"\nWrote {out_dir / 'summary.md'}, {out_dir / 'records.csv'}, {records}"
        + (f", {out_dir / 'success_vs_time.png'}" if plot else "")
    )


def _solvers():
    from .solvers import SOLVERS

    return [SOLVERS[s] for s in SOLVER_ORDER]
