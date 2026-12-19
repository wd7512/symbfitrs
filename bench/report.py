"""Render one scheduled comparison. No reference or result is read from another run."""

import json

import pandas as pd

from .noise_diagnostics import diagnostics as noise_diagnostics
from .noise_diagnostics import summary as noise_summary
from .reference import LEVELS, TITLES
from .scoring import ranking_scores, rates, score, sensitivity, success_table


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
    return f"{group.problem.nunique()} problems · {(group.outcome == 'completed').sum()}/{len(group)} capped fits completed"


def build_report(records, out_dir, run_info=None, plot=True):
    meta, fits, tail = load_records(records)
    budgets = meta["config"]["budgets_ms"]
    df = score(meta, fits)
    cap = budgets[-1]
    issues = list(meta.get("issues", []))
    if "end" not in tail or "truncated" in tail or "malformed" in tail:
        issues.append("incomplete records")
    if run_info and (run_info.get("killed_by_watchdog") or run_info.get("returncode")):
        issues.append("worker interrupted")
    if (df.outcome == "missing").any():
        issues.append("missing attempts, see manifest.json")
    counts = df.outcome.value_counts()
    failures = ", ".join(f"{n} {reason}" for reason, n in counts.items() if reason != "completed")
    manifest = dict(
        meta,
        issues=issues,
        run_info=run_info,
        attempts=[
            {**row, "ref": None if pd.isna(row["ref"]) else row["ref"]}
            for row in df[
                [
                    "problem",
                    "solver",
                    "start",
                    "budget_ms",
                    "outcome",
                    "reference_status",
                    "ref",
                    "improved",
                    "improvement",
                ]
            ].to_dict("records")
        ],
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str, allow_nan=False)
    )
    df.to_csv(out_dir / "checkpoints.csv", index=False)
    for key in ("dataset", "p", "model"):
        rates(df, ["dataset", key] if key == "model" else [key]).to_csv(out_dir / f"by_{key}.csv")
    success = success_table(df)
    success.to_csv(out_dir / "success.csv")
    sensitivity(df).to_csv(out_dir / "sensitivity.csv")
    per = df.groupby(["objective", "solver", "problem", "budget_ms"])
    multi = per[list(LEVELS)].any()
    multi["total_ms"] = per.budget_ms.sum()
    multi.to_csv(out_dir / "multistart.csv")
    lines = ["# " + meta["config"]["name"], ""]
    if issues:
        lines.extend(["**INCOMPLETE** — " + ", ".join(issues), ""])
    if failures:
        lines.extend([f"**Non-passes** — {failures}. All count as zero.", ""])
    lines.extend(
        [
            "Independent capped fits at each budget. Equal weight per problem after averaging scheduled starts. Smallest pass is the median smallest successful cap per start, in ms. It does not measure a first hit within one trajectory.",
            "Each cell shows all scheduled / supported success. Only explicit unsupported calls leave the second denominator. See success.csv for counts at every cap.",
            "Targets use max(atol, rtol × |reference|) per coordinate or loss. See manifest.json for effective tolerances, scales and sources.",
            "",
        ]
    )
    for obj, group in df.groupby("objective", sort=False):
        table = success.loc[obj]
        final = group[group.budget_ms == cap]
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
                    f"Smaller caps beat the final-cap reference on {group.improved.sum()} calls. Largest absolute improvement: {group.improvement.max():.6g}. See checkpoints.csv for individual differences.",
                    f"Unavailable references: {group.loc[group.ref.isna(), 'problem'].nunique()} problems. Reasons by problem: {group.drop_duplicates('problem').reference_status.value_counts().to_dict()}",
                    "",
                ]
            )
        for level in LEVELS:
            lines.extend(
                [
                    f"### {level.title()}",
                    "",
                    "| Solver | Final completed | "
                    + " | ".join(f"{b:g} ms" for b in budgets)
                    + " | Final passes | Smallest pass (starts) |",
                    "|---|" + "---:|" * (len(budgets) + 3),
                ]
            )
            for solver, g in group.groupby("solver"):
                cells = []
                for b in budgets:
                    row = table.loc[solver, b]
                    conditional = f"{row[f'supported_{level}']:.1%}" if row.supported else "—"
                    cells.append(f"{row[level]:.1%} / {conditional}")
                hit = g[g[level]].groupby(["problem", "start"]).budget_ms.min()
                g = g[g.budget_ms == cap]
                median = f"{hit.median():g} ({len(hit)}/{len(g)})" if len(hit) else "— (0)"
                passed = g[level].sum()
                lines.append(
                    f"| {solver} | {(g.outcome == 'completed').sum()}/{len(g)} | "
                    + " | ".join(cells)
                    + f" | {passed}/{len(g)} | {median} |"
                )
            lines.append("")
        if obj == "fixed":
            lines.append(
                f"Improvements over the frozen reference: {final.improved.sum()} final fits.\n"
            )
        if plot:
            from .plotting import charts

            charts(group, out_dir, budgets, bool(issues))
    noise = noise_diagnostics(meta, fits)
    if noise is not None:
        noise.to_csv(out_dir / "noise_diagnostics.csv", index=False)
        lines.extend(noise_summary(noise))
    df[["nfev", "fev_ms", "n_nonfinite", "elapsed_ms", "job_wall_ms"]] = df[
        ["nfev", "fev_ms", "n_nonfinite", "elapsed_ms", "job_wall_ms"]
    ].apply(pd.to_numeric)
    diag = df.groupby(["objective", "solver", "budget_ms", "outcome", "status"], dropna=False)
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
        "See by_dataset.csv, by_model.csv and by_p.csv for breakdowns, multistart.csv for summed budgets, sensitivity.csv for tolerance checks, diagnostics.csv for outcomes and checkpoints.csv for individual results."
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
