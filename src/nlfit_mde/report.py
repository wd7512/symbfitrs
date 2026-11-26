"""Summaries, decision rule and outputs (markdown, CSV, plot)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .scoring import ok_col, score

MAX_MD_ROWS = 200  # larger per-run tables go to CSV only


def load_records(path: Path) -> tuple[dict, pd.DataFrame, dict]:
    meta, fits, tail = {}, [], {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():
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


class Report:
    def __init__(
        self, df: pd.DataFrame, budgets: list[float], targets: list[float], solvers: list[str]
    ):
        self.df, self.budgets, self.targets = df, budgets, targets
        self.solvers = [s for s in solvers if s in set(df.solver)]

    def _ordered(self, t: pd.DataFrame) -> pd.DataFrame:
        return t.reindex(self.solvers)

    def success(self, by: str | None, target: float) -> pd.DataFrame:
        cols = {ok_col(target, b): f"{b:g} ms" for b in self.budgets}
        if by is None:
            t = self.df.groupby("solver")[list(cols)].mean().rename(columns=cols)
        else:
            t = self.df.groupby(["solver", by])[list(cols)].mean().unstack(by)
            t.columns = [f"{grp} @ {cols[c]}" for c, grp in t.columns]
        return self._ordered(t)

    def pooled(self) -> pd.DataFrame:
        parts = []
        for tg in self.targets:
            t = self.success(None, tg)
            t.columns = [f"≤{tg:.0e} @ {c}" for c in t.columns]
            parts.append(t)
        return pd.concat(parts, axis=1)

    def multistart(self) -> pd.DataFrame:
        """Best over all starts of a problem, run sequentially: budgets add up."""
        n = self.df.groupby("problem").start.nunique()
        label = f"{n.min()}×" if n.min() == n.max() else f"{n.min()}–{n.max()}×"
        out = {}
        for tg in self.targets:
            for b in self.budgets:
                per = self.df.groupby(["solver", "problem"])[ok_col(tg, b)].any()
                out[f"≤{tg:.0e} @ {label}{b:g} ms"] = per.groupby("solver").mean()
        return self._ordered(pd.DataFrame(out))

    def outcomes(self) -> pd.DataFrame:
        df = self.df
        t = pd.crosstab(df.solver, df.status.str.split(":").str[0])
        t["runs w/ non-finite trials"] = df.groupby("solver").had_nonfinite.sum()
        t["no finite loss"] = df.groupby("solver").best_loss.apply(
            lambda s: (~np.isfinite(s)).sum()
        )
        return self._ordered(t)

    def costs(self) -> pd.DataFrame:
        rows = {}
        last = max(self.budgets)
        for s, g in self.df.groupby("solver"):
            iters = np.concatenate([np.asarray(x, float) for x in g.iter_ms] + [np.array([])])
            row = {
                f"success ≤{tg:.0e} @{last:g}ms": _pct(g[ok_col(tg, last)].mean())
                for tg in self.targets
            }
            row |= {
                f"median time-to-{tg:.0e} (ms, successes)": g[f"ttt_{tg:.0e}"].median()
                for tg in self.targets
            }
            row |= {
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
            rows[s] = row
        return self._ordered(pd.DataFrame(rows).T)

    def checkpoint_losses(self, budget: float) -> pd.DataFrame:
        t = self.df.pivot_table(
            index=["group", "p", "curve", "start"],
            columns="solver",
            values=f"best_{budget:g}ms",
            aggfunc="min",
        )
        t = t[[s for s in self.solvers if s in t.columns]]
        return t.map(lambda v: "inf" if not np.isfinite(v) else f"{v:.2e}")

    def decide(self, costs: pd.DataFrame) -> list[str]:
        tg = self.targets[0]
        last = max(self.budgets)
        mid = [b for b in self.budgets if 5 <= b <= 25] or self.budgets
        early = [b for b in self.budgets if b <= 5] or [min(self.budgets)]
        g = self.df.groupby("solver")
        s_mid = g[[ok_col(tg, b) for b in mid]].mean().mean(axis=1)
        s_early = g[[ok_col(tg, b) for b in early]].mean().mean(axis=1)
        s_last = g[ok_col(tg, last)].mean()
        rank = pd.DataFrame(
            {
                "score": s_mid,
                "iter": costs["median iter (ms)"].astype(float),
                "fps": costs["fits/s (end-to-end)"].astype(float),
            }
        )
        rank = rank.sort_values(["score", "iter", "fps"], ascending=[False, True, False])
        mids = "/".join(f"{b:g}" for b in mid)
        lines = [
            f"Ranking by mean success (≤{tg:.0e}) over the {mids} ms checkpoints "
            "(tie-breaks: median iteration time, then throughput):",
            "",
        ]
        for i, (s, r) in enumerate(rank.iterrows(), 1):
            lines.append(
                f"{i}. **{s}** — {_pct(r.score)} (median iter {r.iter:.3f} ms, {r.fps:.0f} fits/s)"
            )
        lines += [
            "",
            f"**Preferred method: `{rank.index[0]}`.**",
            "",
            f"Per-group (mean success ≤{tg:.0e} over {mids} ms):",
        ]
        for grp, gf in self.df.groupby("group"):
            sc = (
                gf.groupby("solver")[[ok_col(tg, b) for b in mid]]
                .mean()
                .mean(axis=1)
                .sort_values(ascending=False)
            )
            lines.append(f"- {grp}: " + ", ".join(f"{s} {_pct(v)}" for s, v in sc.items()))
        be, bl = s_early.idxmax(), s_last.idxmax()
        if be != bl and s_last[bl] > s_last[be]:
            lines += [
                "",
                f"Cheap/robust split: `{be}` leads early ({_pct(s_early[be])}) but `{bl}` dominates at "
                f"{last:g} ms ({_pct(s_last[bl])}). Next experiment: test a `{be}` → `{bl}` fallback.",
            ]
        return lines


def build_report(
    records: Path, out_dir: Path, run_info: dict | None, t_invocation: float, plot: bool = True
) -> None:
    meta, fits, tail = load_records(records)
    if fits.empty:
        print("No completed fit records found.")
        return
    cfg = meta.get("config", {})
    budgets = cfg.get("budgets_ms", list(config.BUDGETS_MS))
    targets = cfg.get("targets", list(config.TARGETS))
    solvers = cfg.get("solvers", list(config.SOLVER_NAMES))
    df = score(fits, budgets, targets)
    rep = Report(df, budgets, targets, solvers)
    n_expected = meta.get("n_jobs", len(df))
    complete = len(df) == n_expected
    costs = rep.costs()
    sections: list[tuple[str, str]] = []

    inv = {
        "experiment": meta.get("experiment"),
        "problems": meta.get("n_problems"),
        "completed fits": f"{len(df)} / {n_expected}"
        + ("" if complete else "  **INCOMPLETE COVERAGE**"),
        "worker import (s)": meta.get("import_s"),
        "problem setup (s)": meta.get("problem_setup_s"),
        "solver warm-up (s)": meta.get("warmup_s"),
        "timed solver loop (s)": tail.get("end", {}).get("loop_s"),
        "sum of per-run solver time (s)": df.elapsed_ms.sum() / 1e3,
        "nominal budget (s)": n_expected * max(budgets) / 1e3,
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
        inv["truncated by worker deadline"] = True
    inv_df = pd.DataFrame(
        {"value": {k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in inv.items()}}
    )
    sections.append(("Invocation & coverage", inv_df.to_markdown()))

    sections.append(("Success rate (pooled)", rep.pooled().map(_pct).to_markdown()))
    group_bys = [("group", "dataset/model"), ("p", "parameter count")]
    if "tag_regime" in df and df.tag_regime.notna().any():
        group_bys.append(("tag_regime", "regime"))
    for by, title in group_bys:
        if df[by].nunique() < 2 and by != "group":
            continue
        for tg in targets:
            sections.append(
                (f"Success ≤{tg:.0e} by {title}", rep.success(by, tg).map(_pct).to_markdown())
            )
    sections.append(
        ("Multi-start (best over starts, budgets added)", rep.multistart().map(_pct).to_markdown())
    )
    sections.append(("Outcomes (termination status counts)", rep.outcomes().to_markdown()))
    sections.append(
        (
            "Cost: time to target, iterations, evaluations, throughput",
            costs.to_markdown(floatfmt=".3g")
            + "\n\nIteration definitions (solver-specific, not directly "
            "comparable): "
            + "; ".join(f"`{s.name}`: {s.iteration_meaning}" for s in _solvers(rep.solvers)),
        )
    )
    for b in budgets:
        t = rep.checkpoint_losses(b)
        body = (
            t.to_markdown()
            if len(t) <= MAX_MD_ROWS
            else f"{len(t)} rows — see records.csv (`best_{b:g}ms`)."
        )
        sections.append((f"Best loss at {b:g} ms (per problem and start)", body))
    sections.append(("Decision", "\n".join(rep.decide(costs))))

    notes = []
    for label in sorted(df.loc[df.solver_label != df.solver, "solver_label"].unique()):
        grps = sorted(df.loc[df.solver_label == label, "group"].unique())
        notes.append(f"`{label}` on: {', '.join(grps)}.")
    modes = df.groupby("group").ref_mode.first()
    if (modes == "best_found").any():
        notes.append(
            "Reference = best loss found by any solver/start (no known minimum) for: "
            + ", ".join(modes[modes == "best_found"].index)
            + ". Success there means 'matched the best found'."
        )
    if (modes == "none").any():
        notes.append(
            "Raw loss (reference 0) used for: " + ", ".join(modes[modes == "none"].index) + "."
        )
    if not complete:
        notes.append("Coverage is incomplete: missing runs are NOT counted as failures.")
    if "tag_regime" in df:
        notes.append(
            "High-order synthetic mixtures (p ≥ 32) are deliberately poorly identifiable; see the regime tables."
        )
    notes.append(
        f"Total invocation time (including reporting): {time.perf_counter() - t_invocation:.2f} s."
    )

    md = [f"# Nonlinear fitting MDE — {meta.get('experiment', '')}", ""]
    for title, body in sections:
        md += [f"## {title}", "", body, ""]
    md += ["## Notes", ""] + [f"- {n}" for n in notes]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    df.drop(columns=["hist_t_ms", "hist_loss", "iter_ms"]).to_csv(
        out_dir / "records.csv", index=False
    )

    if plot:
        from .plotting import plot_success_vs_time

        plot_success_vs_time(df, out_dir, budgets, targets, rep.solvers)

    show = (
        "Invocation",
        "Success rate (pooled)",
        f"Success ≤{targets[0]:.0e} by",
        "Multi-start",
        "Outcomes",
        "Cost",
        "Decision",
    )
    for title, body in sections:
        if title.startswith(show) and "parameter count" not in title:
            print(f"\n## {title}\n\n{body}")
    print("\n" + "\n".join(f"- {n}" for n in notes))
    print(
        f"\nWrote {out_dir}/summary.md, records.csv, records.jsonl"
        + (", success_vs_time.png" if plot else "")
    )


def _solvers(names):
    from .solvers import SOLVERS

    return [SOLVERS[s] for s in names]
