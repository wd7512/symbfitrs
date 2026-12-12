"""Run one comparison across suites on their common checkpoint grid."""

import argparse
from pathlib import Path

from .cli import resolve_config
from .experiment import ExperimentConfig, load_config
from .report import build_report

THEMES = {
    "light": dict(series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2",
                          "#8c6d3f", "#5a6b7d"],
                  surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6"),
    "dark": dict(series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef",
                         "#b08d5a", "#8a9bb0"],
                 surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d"),
}  # fmt: skip


THREAD_RAMPS = {  # lightest (most in parallel) first; the darkest k serve k lines
    "light": ["#82b4ee", "#639fe8", "#4586dc", "#2466c4", "#0b3f86"],
    "dark": ["#c9e0fb", "#a0c8f6", "#6aa8f2", "#338ced", "#1d6fd0"],
}


def comparison(configs, name):
    """Predeclare one roster and the intersection of the input grids before fitting."""
    first = configs[0]
    grid = set(first.budgets_ms)
    datasets, seeds, policies = [], {}, {}
    for cfg in configs:
        if cfg.solvers != first.solvers or cfg.full_history != first.full_history:
            raise ValueError("comparison requires identical solver rosters and logging")
        grid.intersection_update(cfg.budgets_ms)
        seeds[len(datasets)] = cfg.seed
        datasets.extend(cfg.datasets)
        if policies.keys() & cfg.policies.keys():
            raise ValueError("duplicate dataset policy")
        policies.update(cfg.policies)
    if not grid:
        raise ValueError("no common checkpoints")
    return ExperimentConfig(
        name=name,
        seed=first.seed,
        datasets=datasets,
        suite_seeds=seeds,
        solvers=first.solvers,
        budgets_ms=sorted(grid),
        policies=policies,
        full_history=first.full_history,
        worker_deadline_s=sum(c.worker_deadline_s for c in configs),
        watchdog_s=sum(c.watchdog_s for c in configs),
    )


def main():
    from .fitter.run import bench_package, export_config, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+")
    parser.add_argument("--threads", nargs="+", type=int)
    parser.add_argument("--out", type=Path, default=Path("results/comparison"))
    args = parser.parse_args()
    out = args.out
    cfg = comparison([load_config(resolve_config(s)) for s in args.suites], out.name)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "comparison.json"
    path.write_text(cfg.model_dump_json(indent=2))
    if args.threads:
        problems = out / "problems.json"
        export_config(cfg, problems)
        runs = {f"symbfitrs_t{n}": n for n in args.threads}
        records = out / "records.jsonl"
        bench_package(problems, records, cfg.budgets_ms, runs, cfg.seed)
        build_report(records, out)
    else:
        run(cfg, out, path, True, None)


if __name__ == "__main__":
    main()
