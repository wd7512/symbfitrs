"""Render one scheduled comparison. No reference or result is read from another run."""

import json

import pandas as pd

from .reference import LEVELS, TITLES
from .scoring import ranking_scores, rates, score


def load_records(path):
    meta, fits, tail = {}, [], {}
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                tail["malformed"] = True
                continue
            kind = rec["type"]
            if kind == "meta":
                if meta:
                    raise ValueError("multiple experiments in one file")
                meta = rec
            elif kind == "fit":
                fits.append(rec)
            else:
                tail[kind] = rec
    return meta, fits, tail


def coverage(group):
    return f"{group.problem.nunique()} problems · {(group.outcome == 'completed').sum()}/{len(group)} fits completed"


def build_report(records, out_dir, run_info=None, t_invocation=None, plot=True):
    meta, fits, tail = load_records(records)
    budgets = meta["config"]["budgets_ms"]
    df = score(meta, fits)
    cap = budgets[-1]
    issues = list(meta.get("issues", []))
    if "end" not in tail or "truncated" in tail or "malformed" in tail:
        issues.append("incomplete records")
    if run_info and (run_info.get("killed_by_watchdog") or run_info.get("returncode")):
        issues.append("worker interrupted")
    if (df.outcome != "completed").any():
        issues.append("failed or missing fits count as zero")
    manifest = dict(
        meta,
        issues=issues,
        run_info=run_info,
        attempts=[
            {**row, "ref": None if pd.isna(row["ref"]) else row["ref"]}
            for row in df[["problem", "solver", "start", "outcome", "ref", "improved"]].to_dict(
                "records"
            )
        ],
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str, allow_nan=False)
    )
    df.to_csv(out_dir / "checkpoints.csv", index=False)
    for key in ("dataset", "p", "model"):
        rates(df, ["dataset", key] if key == "model" else [key]).to_csv(out_dir / f"by_{key}.csv")
    rates(df).to_csv(out_dir / "success.csv")
    columns = [f"{level}_{b:g}ms" for level in LEVELS for b in budgets]
    per = df.groupby(["objective", "solver", "problem"])
    multi = per[columns].any()
    for b in budgets:
        multi[f"total_{b:g}ms"] = per.size() * b
    multi.to_csv(out_dir / "multistart.csv")
    lines = ["# " + meta["config"]["name"], ""]
    if issues:
        lines.extend(["**INCOMPLETE** — " + ", ".join(issues), ""])
    lines.extend(
        [
            "Equal weight per problem after averaging scheduled starts. First hit is the median first passing checkpoint among hits, in ms. Recovery can regress.",
            "Targets use max(atol, rtol × |reference|) per coordinate or loss. See manifest.json for effective tolerances, scales and sources.",
            "",
        ]
    )
    for obj, group in df.groupby("objective", sort=False):
        table = rates(group).droplevel("objective")
        composition = ", ".join(
            f"{k} ({v})" for k, v in group.groupby("dataset").problem.nunique().items()
        )
        lines.extend(
            [
                f"## {TITLES[obj]}",
                "",
                coverage(group) + " · " + composition,
                "Loss units: " + ", ".join(group.loss_norm.unique()),
                "",
            ]
        )
        if obj == "competitive":
            lines.extend(
                [
                    f"Unavailable references: {group.loc[group.ref.isna(), 'problem'].nunique()} problems.",
                    "",
                ]
            )
        for level in LEVELS:
            lines.extend(
                [
                    f"### {level.title()}",
                    "",
                    "| Solver | Completed | "
                    + " | ".join(f"{b:g} ms" for b in budgets)
                    + " | Final passes | First hit (hits) |",
                    "|---|" + "---:|" * (len(budgets) + 3),
                ]
            )
            for solver, g in group.groupby("solver"):
                cells = [f"{table.loc[solver, f'{level}_{b:g}ms']:.1%}" for b in budgets]
                hit = g[f"first_{level}"].dropna()
                median = f"{hit.median():g} ({len(hit)}/{len(g)})" if len(hit) else "— (0)"
                passed = g[f"{level}_{cap:g}ms"].sum()
                lines.append(
                    f"| {solver} | {(g.outcome == 'completed').sum()}/{len(g)} | "
                    + " | ".join(cells)
                    + f" | {passed}/{len(g)} | {median} |"
                )
            lines.append("")
        if obj == "fixed":
            lines.append(f"Improvements over the frozen reference: {group.improved.sum()} fits.\n")
        if plot:
            from .plotting import charts

            charts(group, out_dir, budgets, bool(issues))
    df[["nfev", "fev_ms", "n_nonfinite", "elapsed_ms", "job_wall_ms"]] = df[
        ["nfev", "fev_ms", "n_nonfinite", "elapsed_ms", "job_wall_ms"]
    ].apply(pd.to_numeric)
    diag = df.groupby(["objective", "solver", "outcome", "status"], dropna=False)
    stats = diag.agg(
        fits=("start", "size"),
        nonfinite=("n_nonfinite", "sum"),
        median_nfev=("nfev", "median"),
        max_ms=("elapsed_ms", "max"),
        eval_ms=("fev_ms", "sum"),
        evaluations=("nfev", "sum"),
        wall_ms=("job_wall_ms", "sum"),
    )
    stats.loc[diag.fev_ms.count() == 0, "eval_ms"] = float("nan")
    stats["us_per_eval"] = stats.eval_ms * 1000 / stats.evaluations
    stats["fits_per_serial_second"] = stats.fits * 1000 / stats.wall_ms.where(stats.wall_ms > 0)
    stats.to_csv(out_dir / "diagnostics.csv")
    lines.append(
        "See by_dataset.csv, by_model.csv and by_p.csv for breakdowns, multistart.csv for summed budgets, diagnostics.csv for outcomes and checkpoints.csv for individual results."
    )
    summary = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(summary)
    print(summary)
    return df


def equation_report(records, out):
    meta, fits, _ = load_records(records)
    df = score(meta, fits)
    for obj, g in df.groupby("objective"):
        if obj == "recovery" or g.ref.isna().any():
            continue
        result = ranking_scores(g, meta["config"]["budgets_ms"])
        if result is not None:
            result.to_csv(out / f"equations_{obj}.csv")
