"""``python -m bench run CONFIG --fitter``: export a config's problems, fit them with the
``symbfitrs`` package and with the native ``varpro`` crate baseline (``varpro_rs``), report.

symbfitrs runs through its public API (``compile`` + ``Pool.fit_many``) from the local build in
``python/`` (``uv run`` rebuilds it when ``src/`` changes), never an installed release.
Problems are built exactly as the Python worker builds them (same config, same seed), so these
records can be scored together after all fresh attempts finish.
"""

from __future__ import annotations

import inspect
import json
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..watchdog import merge_shards, run_worker

ROOT = Path(__file__).resolve().parents[2]
RUST_DIR = ROOT / "bench" / "native"
BINARY = RUST_DIR / "target" / "release" / "symbfitrs-bench"
FITTER = "symbfitrs"
CHUNK = 2000  # fits per fit_many call, so the wall-time cap is checked between chunks


def ensure_binary() -> Path:
    """Build (or confirm up to date) the release binary; a no-op when nothing changed."""
    import os

    if override := os.environ.get("SYMBFITRS_BENCH_BIN"):  # prebuilt variant binary
        return Path(override)
    native = ["ceres"] if ceres_available() else []
    if shutil.which("gsl-config"):
        native.append("gsl")
    features = ["--features", ",".join(native)] if native else []
    subprocess.run(["cargo", "build", "--release", "--quiet", *features], cwd=RUST_DIR, check=True)
    return BINARY


def ceres_available() -> bool:
    """Build the native Ceres baseline: SYMBFITRS_CERES=1/0 forces it on or off; by default it
    is built when the Ceres headers are installed (e.g. apt install libceres-dev)."""
    import os

    flag = os.environ.get("SYMBFITRS_CERES")
    if flag is not None:
        return flag == "1"
    return (
        Path("/usr/include/ceres/ceres.h").is_file()
        or Path("/usr/local/include/ceres/ceres.h").is_file()
    )


def native_solvers(binary: Path) -> list[str]:
    """The native baselines the binary was built with."""
    out = subprocess.run([str(binary), "solvers"], capture_output=True, text=True, check=True)
    return out.stdout.split()


def local_package():
    """The ``symbfitrs`` built from this checkout, with its version and git state; or, with
    ``SYMBFITRS_BENCH_RELEASE=X.Y.Z``, the installed release X.Y.Z (as users get it from PyPI)."""
    import os

    import symbfitrs

    path = Path(symbfitrs.__file__).resolve()
    if release := os.environ.get("SYMBFITRS_BENCH_RELEASE"):
        if symbfitrs.__version__ != release:
            raise SystemExit(f"symbfitrs {symbfitrs.__version__} is installed, not {release}")
        return symbfitrs, {"version": release, "source": f"PyPI symbfitrs=={release}"}
    if not path.is_relative_to(ROOT / "python"):
        raise SystemExit(f"symbfitrs is imported from {path}, not this checkout's python/")

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

    info = {
        "version": symbfitrs.__version__,
        "git_sha": git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(
            git("status", "--porcelain", "--", "src", "Cargo.toml", "python").strip()
        ),
    }
    return symbfitrs, info


def export_config(cfg, path: Path) -> dict:
    from ..suites import build_problems
    from .export import export_problems

    t0 = time.perf_counter()
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    t_build = time.perf_counter() - t0
    meta = {"experiment": cfg.name, "config": cfg.model_dump(mode="json"), "build_s": t_build}
    info = export_problems(problems, meta, path)
    info["build_s"] = t_build
    info["n_problems"] = len(problems)
    return info


def _best_params(result):
    return (
        result.params.tolist()
        if np.isfinite(result.loss) and np.isfinite(result.params).all()
        else None
    )


def _fit_record(pb: dict, model, start: str, loss0: float, r, theta_at, solver: str) -> dict:
    denom = pb["denom"]
    failed = r.status in ("failure", "error")
    finite = np.isfinite(r.loss)
    best = r.loss / denom if finite else sys.float_info.max
    times = getattr(r, "history_ms", None)
    losses = getattr(r, "history_loss", None)
    if times is not None and losses is not None and times.size:
        history_ms = times.tolist()
        history_loss = (losses / denom).tolist()
    else:
        history_ms = [r.time_ms] if finite else []
        history_loss = [best] if finite else []
    return {
        "type": "fit",
        **pb["record"],
        "problem": pb["pid"],
        "p": len(model.params),
        "m": len(pb["y"]),
        "n_linear": len(model.linear),
        "loss0": loss0 if loss0 is not None and np.isfinite(loss0) else None,
        "start": start,
        "solver": solver,
        "solver_label": solver,
        "status": "failure" if failed else r.status,
        "error": r.message if failed else None,
        "elapsed_ms": r.time_ms,
        "job_wall_ms": r.time_ms,
        "best_loss": best,
        "best_theta": _best_params(r),
        "theta_at": theta_at,
        "nfev": r.nfev,
        "fev_ms": None,  # the package does not time evaluations separately
        "n_nonfinite": getattr(r, "n_nonfinite", None),
        "n_trials": None,
        "hist_t_ms": history_ms,
        "hist_loss": history_loss,
    }


def bench_package(
    problems_json: Path,
    records: Path,
    budgets,
    threads: int | dict[str, int] = 1,
    seed: int = 42,
    max_wall_s: float = float("inf"),
    options: dict[str, dict] | None = None,
) -> list[dict]:
    """Fit every (problem, start) with ``symbfitrs.Pool(threads).fit_many``; records follow the
    Python harness schema. ``threads`` is a thread count, or {solver label: thread count} to run
    the same jobs once per entry. Before compiled batch jobs return, use Model.fit on the same jobs. Each fit gets the largest budget; ``theta_at`` (parameters at
    each checkpoint, for parameter recovery problems) comes from refits at the smaller
    ones. ``wall_s`` in the meta record is the time spent in ``fit_many`` per thread count.
    ``options`` gives fit options for labels added to ``threads``."""
    options = options or {}
    runs = {FITTER: threads} if isinstance(threads, int) else threads
    t_start = time.perf_counter()
    sf, pkg = local_package()
    doc = json.loads(problems_json.read_text())
    t_import = time.perf_counter() - t_start

    t0 = time.perf_counter()
    models, skipped, probs = {}, dict(doc["meta"].get("skipped", {})), []
    for pb in doc["problems"]:
        key = (pb["expr"], tuple(pb["variables"]), tuple(pb["params"]))
        if key not in models:
            try:
                models[key] = sf.compile(*key)
            except ValueError as e:
                models[key] = str(e)
        if isinstance(models[key], str):
            skipped[pb["pid"]] = f"compile: {models[key]}"
            continue
        x = np.array(pb["x"], dtype=np.float64).reshape(len(pb["variables"]), -1)
        y = np.array(pb["y"], dtype=np.float64)
        w = None if pb["w"] is None else np.array(pb["w"], dtype=np.float64)
        probs.append((pb, models[key], x, y, w))

    jobs = [(i, s) for i, (pb, *_) in enumerate(probs) for s in range(len(pb["starts"]))]
    jobs = [jobs[k] for k in np.random.default_rng(seed).permutation(len(jobs))]

    def loss0(i, s):
        pb, model, x, y, w = probs[i]
        start, theta = pb["starts"][s]
        if "start_loss" in pb:
            return pb["start_loss"].get(start)
        if not hasattr(model, "predict"):
            return None
        with np.errstate(all="ignore"):
            r = model.predict(x, theta) - y
            if w is not None:
                r = r * w
            return float(np.mean(r * r) / pb["denom"])

    losses0 = [loss0(i, s) for i, s in jobs]
    t_setup = time.perf_counter() - t0
    deadline = max(budgets)
    meta = dict(doc["meta"])
    if "roster" not in meta:
        from uuid import uuid4

        meta["run_id"] = uuid4().hex
    meta["config"] = {**meta.get("config", {}), "solvers": list(runs), "budgets_ms": list(budgets)}
    meta.update(
        type="meta",
        engine="symbfitrs (python package)",
        history="best-so-far when available, final result otherwise",
        package=pkg,
        threads=runs,
        n_jobs=len(jobs) * len(runs),
        n_problems=len(probs),
        skipped=skipped,
        import_s=t_import,
        problem_setup_s=t_setup,
        deadline_ms=deadline,
        theta_at="refit at each smaller budget, parameter recovery problems only",
        threadpools=[],
        thread_env={solver: f"Pool(threads={n})" for solver, n in runs.items()},
        python=platform.python_version(),
        numpy=np.__version__,
        machine=platform.machine(),
        wall_s={},
    )
    out = [meta]
    t_loop = time.perf_counter()
    done = 0
    compiled_batch = hasattr(sf.Model, "predict")
    history = (
        {"record_history": True}
        if "record_history" in inspect.signature(sf.Pool.fit_many).parameters
        else {}
    )
    for solver, n in runs.items():
        pool = sf.Pool(threads=n)

        def fit_jobs(batch, budget, pool=pool, solver=solver):
            spec = [(probs[i][1], *probs[i][2:4], probs[i][0]["starts"][s][1], probs[i][4])
                    for i, s in batch]  # fmt: skip
            kwargs = options.get(solver, {})
            if compiled_batch:
                return pool.fit_many(spec, budget_ms=budget, progress=False, **(history | kwargs))

            def fit_one(job):
                model, x, y, p0, weights = job
                return model.fit(x, y, p0=p0, weights=weights, budget_ms=budget, **kwargs)

            if pool.threads == 1:
                return [fit_one(job) for job in spec]
            with ThreadPoolExecutor(max_workers=pool.threads) as executor:
                return list(executor.map(fit_one, spec))

        if jobs:
            fit_jobs(jobs[:1], 5.0)  # warm caches before measuring
        fit_s = 0.0
        for c in range(0, len(jobs), CHUNK):
            if time.perf_counter() - t_start >= max_wall_s:
                out.append({"type": "truncated", "completed": done, "n_jobs": meta["n_jobs"]})
                break
            batch = jobs[c : c + CHUNK]
            t0 = time.perf_counter()
            results = fit_jobs(batch, deadline)
            fit_s += time.perf_counter() - t0
            # Package history has loss only. Measure separate capped returns for recovery.
            need = [
                k
                for k, (i, _) in enumerate(batch)
                if probs[i][0]["record"]["target"]["objective"] == "recovery"
            ]
            snaps = {k: [] for k in need}
            for b in [b for b in budgets if b < deadline] if need else []:
                for k, r in zip(need, fit_jobs([batch[k] for k in need], b), strict=True):
                    snaps[k].append(
                        {
                            "time_ms": r.time_ms,
                            "status": r.status,
                            "loss": r.loss / probs[batch[k][0]][0]["denom"],
                            "params": _best_params(r),
                        }
                    )
            for k, ((i, s), r) in enumerate(zip(batch, results, strict=True)):
                pb, model = probs[i][:2]
                best = _best_params(r)
                theta_at = None
                if k in snaps:
                    theta_at = [
                        snap["params"]
                        if snap["time_ms"] <= b and snap["status"] in ("converged", "stalled")
                        else None
                        for snap, b in zip(snaps[k], budgets[:-1], strict=True)
                    ]
                    theta_at.append(best if r.time_ms <= deadline else None)
                out.append(_fit_record(pb, model, pb["starts"][s][0], losses0[c + k], r,
                                       theta_at, solver))  # fmt: skip
                if k in snaps:
                    out[-1]["refits"] = snaps[k]
                done += 1
        if solver in options:  # a variant: wall_s stays per thread count for the throughput chart
            meta.setdefault("variant_wall_s", {})[solver] = fit_s
        else:
            meta["wall_s"][n] = fit_s
        if out[-1]["type"] == "truncated":
            break
        print(f"{solver}: {len(jobs)} fits on {n} thread(s), {fit_s:.2f} s in fit_many")
    out.append(
        {
            "type": "end",
            "completed": done,
            "loop_s": time.perf_counter() - t_loop,
            "worker_total_s": time.perf_counter() - t_start,
        }
    )
    records.write_text("".join(json.dumps(r) + "\n" for r in out))
    return out


def bench_varpro_rs(
    problems_json: Path,
    records: Path,
    budgets,
    extra: tuple[str, ...] = (),
    jobs: int = 1,
    timeout: float | None = None,
    solver: str = "varpro_rs",
) -> None:
    """Run ``symbfitrs-bench bench``; with ``jobs`` > 1, one process per share of the problems."""
    binary = str(ensure_binary())

    def cmd(problems: Path, out: Path) -> list[str]:
        return [binary, "bench", "--problems", str(problems), "--out", str(out), "--solver", solver,
                "--budgets", ",".join(f"{b:g}" for b in budgets),
                *extra]  # fmt: skip

    if jobs <= 1:
        subprocess.run(cmd(problems_json, records), check=True, timeout=timeout)
        return
    doc = json.loads(problems_json.read_text())
    parts, outs = [], []
    for i in range(jobs):
        parts.append(records.with_suffix(f".part{i}.json"))
        outs.append(records.with_suffix(f".shard{i}.jsonl"))
        parts[i].write_text(json.dumps({**doc, "problems": doc["problems"][i::jobs]}))
    procs = [subprocess.Popen(cmd(p, o)) for p, o in zip(parts, outs, strict=True)]
    try:
        codes = [p.wait(timeout=timeout) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        for part in parts:
            part.unlink(missing_ok=True)
    if any(codes):
        sys.exit(f"symbfitrs-bench exited with codes {codes}")
    merge_shards(outs, records)


def merge_records(plan, parts, out):
    """Accept only parts scheduled by this invocation. Never infer coverage from fits."""
    from ..report import load_records

    fits, skips, issues = [], {}, []
    for path, solvers in parts:
        meta, rows, tail = load_records(path)
        if not meta:
            issues.append(f"{path.name}: no header")
            continue
        if (
            meta["run_id"] != plan["run_id"]
            or meta["config"]["budgets_ms"] != plan["config"]["budgets_ms"]
            or meta["config"]["solvers"] != solvers
            or meta["schedule_sha256"] != plan["schedule_sha256"]
        ):
            raise ValueError(f"incompatible experiment: {path}")
        if "end" not in tail or "truncated" in tail or "malformed" in tail:
            issues.append(f"{path.name}: incomplete worker")
        for solver in solvers:
            skips[solver] = meta.get("skipped", {})
        if any(r["solver"] not in solvers for r in rows):
            raise ValueError("unexpected solver")
        fits.extend(rows)
    header = dict(plan, type="meta", skips=skips, issues=issues)
    with out.open("w") as fh:
        for r in [header, *fits, {"type": "end", "completed": len(fits)}]:
            fh.write(json.dumps(r) + "\n")


def run(cfg, out_dir: Path, config_path: Path, plot: bool, t_invocation: float, jobs: int = 1):
    import hashlib

    from ..report import build_report

    out_dir.mkdir(parents=True, exist_ok=True)
    problems_json = out_dir / "problems.json"
    export_config(cfg, problems_json)
    binary = ensure_binary()
    native = native_solvers(binary)
    doc = json.loads(problems_json.read_text())
    plan = doc["meta"]
    plan["roster"] = [*cfg.solvers, FITTER, *native]
    plan["config"]["solvers"] = plan["roster"]
    plan["package"] = local_package()[1]
    plan["native_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    plan["jobs"] = jobs
    plan["recovery_checkpoints"] = {
        FITTER: "independent capped returns",
        "others": "best-loss snapshots",
    }
    plan["n_jobs"] = len(plan["roster"]) * sum(len(pb["starts"]) for pb in plan["schedule"])
    problems_json.write_text(json.dumps(doc))
    (out_dir / "manifest.json").write_text(json.dumps(plan, indent=2))
    baseline = out_dir / "records_python.jsonl"
    ours = out_dir / "records_symbfitrs.jsonl"
    parts = [(baseline, cfg.solvers), (ours, [FITTER])]
    run_worker(config_path, baseline, cfg.watchdog_s, jobs, plan["run_id"])
    ours.write_text("")
    try:
        bench_package(problems_json, ours, cfg.budgets_ms, jobs, cfg.seed, cfg.worker_deadline_s)
    except (ValueError, RuntimeError) as exc:
        print(f"{FITTER} worker failed: {exc}", file=sys.stderr)
    extra = ("--seed", str(cfg.seed), "--max-wall-s", str(cfg.worker_deadline_s))
    for solver in native:
        records = out_dir / f"records_{solver}.jsonl"
        parts.append((records, [solver]))
        records.write_text("")
        try:
            bench_varpro_rs(
                problems_json, records, cfg.budgets_ms, extra, jobs, cfg.watchdog_s + 60, solver
            )
        except (subprocess.SubprocessError, SystemExit) as exc:
            print(f"{solver} worker failed: {exc}", file=sys.stderr)
    final = out_dir / "records.jsonl"
    merge_records(plan, parts, final)
    build_report(final, out_dir, run_info=None, t_invocation=t_invocation, plot=plot)
