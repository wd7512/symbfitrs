"""Validate spectral-init / lin-init end-to-end on the REAL synthetic suite.

Built exactly as the suite fitter builds it (`bench/fitter/run.py` +
`bench/fitter/export.py`): problems come from `bench.suites.build_problems`
on a config copy filtered to the synthetic dataset (seed and RNG order are
unchanged: synthetic is the config's first dataset, so filtering it in before
the build consumes the identical RNG stream), each problem's expression is
`symbolic_form(model)` compiled once per distinct expression, and fits run
through the installed `symbfitrs` Python package (`Model.fit_with_history`,
falling back to `Model.fit`), sequentially, one case at a time.

Four configurations per case are compared at the config's largest budget
(25 ms for the compact config), `record_history` on, so solved loose/strict
can also be read at every budget checkpoint in the config:

  default   plain `FitOptions`
  lin       `linear_init=True`
  spectral  `spectral_init=[frequency/rate parameter indices]`
  both      both of the above

Spectral-index heuristic (name-based, from the compiled model's `params`
order, which `compile(..., params=param_names)` preserves): the real suite's
mixture layout (`bench/models/families.py`) is `[a0..aK-1, b0..bK-1, (c)]`,
so the `b_i` (sin frequencies / exp decay rates) sit at indices `K..2K-1`.
They are found by matching names `b<digits>` -- NOT by parity: the odd-index
rule (`a0,b0,a1,b1,...`) is the interleaved layout of the hand-rolled
`fitbench` generators, and applying it here would overwrite amplitudes with
frequencies. `coupled_tanh` has no `b_i` parameters, so the spectral
configurations are not applicable to it (lin covers it).

Scoring replicates `bench/scoring.py` + `bench/problem.py`: the reference is
0 (noise-free synthetic, `ref_mode="zero"`), the normalised loss is
`FitResult.loss / problem.denom` (`loss` is the mean squared weighted
residual; `denom` is `loss_denominator(y_eff, loss_norm)`, i.e.
`max(mean(y^2), 1e-12)` for the default `mean_square` norm), and a case is
solved at a target when `loss - ref <= tol(target, mode)` with the mode and
targets read from the TOML (absolute by default: loose 1e-6, strict 1e-10).

BLOCKED FALLBACK: at the time of writing the Rust features compile
(`maturin develop --release --features "python spectral-init lin-init"`) but
neither `src/python.rs` (`Model.fit` takes only raw/budget/history/bounds)
nor `python/symbfitrs/__init__.py` (`Model.fit`/`fit_with_history` accept no
`linear_init`/`spectral_init` keyword) exposes them to Python, so a Python
call with either keyword raises `TypeError`. The script therefore detects
the exposure from the live signatures (and, when absent, from one probe call
whose `TypeError` is printed as evidence): configurations whose option is
not exposed are reported BLOCKED and never faked -- only the configurations
that actually ran get numbers. When the bindings grow these keywords, the
same script runs all four configurations unchanged.

Usage:
  uv run python bench/trigexplore/validate_suite.py [--config PATH]
      [--reps 3] [--families exp_mixture,sin_mixture] [--param-counts 8,32]
      [--starts near,far] [--max-problems N] [--budget-ms MS]
      [--out-json PATH]
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Single-threaded numpy, as the suite worker does (bench/config.py).
for _k, _v in {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(_k, _v)

import re  # noqa: E402

import numpy as np  # noqa: E402

import symbfitrs  # noqa: E402
from bench.experiment import SyntheticDataset, load_config  # noqa: E402
from bench.fitter.export import symbolic_form  # noqa: E402
from bench.suites import build_problems  # noqa: E402

CONFIGS = ("default", "lin", "spectral", "both")


# --------------------------------------------------------------------------
# Feature exposure detection (Python bindings may not expose the options yet)
# --------------------------------------------------------------------------
def _param_names(fn) -> set[str]:
    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def _core_param_names() -> set[str]:
    sig = getattr(symbfitrs._core.Model.fit, "__text_signature__", "") or ""
    return set(re.findall(r"[A-Za-z_]\w*", sig))


def detect_features() -> dict:
    """Which init options the installed Python package actually accepts."""
    high = _param_names(symbfitrs.Model.fit) | _param_names(symbfitrs.Model.fit_with_history)
    core = _core_param_names()
    lin = "linear_init" in high or "linear_init" in core
    spec = "spectral_init" in high or "spectral_init" in core
    tier = "high" if ("linear_init" in high or "spectral_init" in high) else "core" if (
        lin or spec
    ) else "none"
    return {"linear_init": lin, "spectral_init": spec, "tier": tier,
            "fit_sig": str(inspect.signature(symbfitrs.Model.fit)),
            "core_sig": getattr(symbfitrs._core.Model.fit, "__text_signature__", "")}


def probe_blocker(features: dict) -> str:
    """One live probe call, printed as evidence when an option is unexposed."""
    if features["linear_init"] and features["spectral_init"]:
        return ""
    model = symbfitrs.compile("a*sin(b0*x)+c")
    msgs = []
    for kw in ({"linear_init": True}, {"spectral_init": [1]}):
        if (kw.keys() == {"linear_init"} and features["linear_init"]) or (
            kw.keys() == {"spectral_init"} and features["spectral_init"]
        ):
            continue
        try:
            model.fit([0.0, 0.5, 1.0], [0.0, 0.1, 0.2], **kw)
            msgs.append(f"{list(kw)[0]}: unexpectedly accepted")
        except TypeError as exc:
            msgs.append(f"{list(kw)[0]}: TypeError: {exc}")
    return "; ".join(msgs)


# --------------------------------------------------------------------------
# Spectral index heuristic
# --------------------------------------------------------------------------
def spectral_indices(params, family: str) -> list[int] | None:
    """Indices of the `b_i` frequency/rate parameters in `params` order.

    Suite layout is `[a0..aK-1, b0..bK-1, (c)]`, so these are `K..2K-1`.
    Name-based (not parity-based): an interleaved `[a0,b0,a1,b1,...]` model
    also works, because the names -- not positions -- are matched.
    """
    if family not in ("exp_mixture", "sin_mixture"):
        return None
    idx = [i for i, n in enumerate(params) if re.fullmatch(r"b\d+", str(n))]
    if not idx:
        idx = [i for i, n in enumerate(params) if str(n).startswith("b")]
    return idx or None


# --------------------------------------------------------------------------
# One fit through the package, with whichever options are exposed
# --------------------------------------------------------------------------
def run_fit(model, x, y, p0, budget_ms: float, feature_kwargs: dict, tier: str):
    if tier == "core":
        from symbfitrs import _args, _result

        data = _args(model._variables, x, y, None, p0)
        raw = model._core.fit(data, float(budget_ms), True, None, None, **feature_kwargs)
        return _result(raw)
    method = getattr(model, "fit_with_history", model.fit)
    accepted = _param_names(method)
    kwargs = {k: v for k, v in feature_kwargs.items() if k in accepted}
    return method(x, y, p0=p0, budget_ms=float(budget_ms), **kwargs)


def feature_kwargs_for(config: str, spec_idx, features: dict) -> dict | None:
    """Kwargs for one configuration, or None when it cannot run as labelled."""
    kw: dict = {}
    if config in ("lin", "both"):
        if not features["linear_init"]:
            return None
        kw["linear_init"] = True
    if config in ("spectral", "both"):
        if spec_idx is None or not features["spectral_init"]:
            return None
        kw["spectral_init"] = list(spec_idx)
    return kw


# --------------------------------------------------------------------------
# Scoring (mirrors bench/scoring.py with ref = 0)
# --------------------------------------------------------------------------
def tolerance(target: float, mode: str, cfg, loss0: float) -> float:
    if mode == "absolute":
        return target
    if mode == "relative":
        return target * max(0.0, cfg.relative_floor)
    if mode == "reduction":
        return target * max(loss0, 0.0)
    raise ValueError(f"unknown success mode {mode!r}")


def best_at(times: np.ndarray, losses: np.ndarray, budget_ms: float) -> float:
    if times.size == 0:
        return np.inf
    mask = times <= budget_ms
    return float(losses[mask].min()) if mask.any() else np.inf


def time_to_target(times: np.ndarray, losses: np.ndarray, tol: float) -> float:
    hit = np.flatnonzero((losses <= tol) & np.isfinite(losses))
    return float(times[hit[0]]) if hit.size else np.inf


def median_wall(walls: list[float]) -> float:
    return max(statistics.median(walls), 1e-9)


# --------------------------------------------------------------------------
# Main sweep
# --------------------------------------------------------------------------
def build_synthetic_problems(cfg, families, param_counts, max_problems):
    datasets = [d for d in cfg.datasets if isinstance(d, SyntheticDataset)]
    if not datasets:
        raise SystemExit("config has no synthetic dataset")
    sub = cfg.model_copy(update={"datasets": datasets})
    problems = build_problems(sub, np.random.default_rng(cfg.seed))
    if families:
        problems = [p for p in problems if p.model_name in families]
    if param_counts:
        problems = [p for p in problems if p.p in param_counts]
    return problems[:max_problems] if max_problems else problems


def compile_cache(problems):
    models, cache = {}, {}
    for pb in problems:
        try:
            expr, variables, params, cols = symbolic_form(pb.model)
        except Exception as exc:  # NotExportable etc.
            models[pb.pid] = f"export: {exc}"
            continue
        key = (expr, tuple(variables), tuple(params))
        if key not in cache:
            try:
                cache[key] = symbfitrs.compile(expr, variables, params)
            except ValueError as exc:
                cache[key] = str(exc)
        models[pb.pid] = cache[key]
        models.setdefault(f"{pb.pid}::cols", cols)
    return models


def sweep(problems, models, cfg, features, reps, starts_filter, budget_ms):
    targets = sorted(cfg.targets)
    loose_t, strict_t = targets[-1], targets[0]
    records = []
    compiled = {k: v for k, v in models.items() if not k.endswith("::cols")}
    skipped = [pid for pid, m in compiled.items() if isinstance(m, str)]
    by_pid = {p.pid: p for p in problems}
    # Warm up code paths on a tiny fit before timing anything.
    symbfitrs.compile("a*sin(b0*x)+c").fit([0.0, 0.5, 1.0], [0.0, 0.2, 0.1], budget_ms=5.0)

    for pb in problems:
        model = compiled.get(pb.pid)
        if model is None or isinstance(model, str):
            continue
        cols = models[f"{pb.pid}::cols"]
        x = cols[0]
        family = pb.tags.get("family", pb.model_name)
        spec_idx = spectral_indices(model.params, family)
        for start_name, theta0 in pb.starts.items():
            if starts_filter and start_name not in starts_filter:
                continue
            denom = pb.denom
            with np.errstate(all="ignore"):
                loss0 = pb.loss_at(np.asarray(theta0, float))
            for config in CONFIGS:
                kw = feature_kwargs_for(config, spec_idx, features)
                if kw is None:
                    continue
                walls, reps_out = [], []
                for _ in range(reps):
                    r = run_fit(model, x, pb.y, list(theta0), budget_ms, kw, features["tier"])
                    walls.append(r.time_ms if r.time_ms and np.isfinite(r.time_ms)
                                 else max(median_wall([r.time_ms or 0.0]), 1e-9))
                    reps_out.append(r)
                med = median_wall(walls)
                rep = min(range(len(walls)), key=lambda i: (abs(walls[i] - med), i))
                r = reps_out[rep]
                loss_norm = float(r.loss / denom) if np.isfinite(r.loss) else np.inf
                hist_t = np.asarray(r.history_ms, float) if r.history_ms is not None else np.array([])
                hist_l = (np.asarray(r.history_loss, float) / denom
                          if r.history_loss is not None and len(r.history_loss) else np.array([]))
                if hist_t.size == 0 or hist_l.size == 0:
                    hist_t = np.array([med])
                    hist_l = np.array([loss_norm])
                rec = {
                    "pid": pb.pid, "family": family, "p": pb.p, "m": pb.m,
                    "start": start_name, "config": config,
                    "spec_idx": spec_idx if config in ("spectral", "both") else None,
                    "wall_ms": med, "loss_norm": loss_norm,
                    "status": r.status, "steps": int(r.steps), "nfev": int(r.nfev),
                    "loss0_norm": loss0,
                    "denom": denom,
                }
                for tg, lab in ((loose_t, "loose"), (strict_t, "strict")):
                    tol = tolerance(tg, cfg.success, cfg, loss0)
                    rec[f"solved_{lab}"] = bool(loss_norm <= tol)
                    rec[f"tol_{lab}"] = tol
                    rec[f"ttt_{lab}_ms"] = time_to_target(hist_t, hist_l, tol)
                rec["checkpoint_strict"] = {
                    f"{b:g}": bool(best_at(hist_t, hist_l, b) <= rec["tol_strict"])
                    for b in cfg.budgets_ms
                }
                records.append(rec)
    return records, skipped, by_pid


# --------------------------------------------------------------------------
# Aggregation / reporting
# --------------------------------------------------------------------------
def paired(records):
    """{(pid,start): {config: rec}} for cases run under >1 configuration."""
    out: dict[tuple, dict] = {}
    for r in records:
        out.setdefault((r["pid"], r["start"]), {})[r["config"]] = r
    return out


def ratio_stats(pairs, variant):
    both, ttt_both, rescued, lost = [], [], [], []
    walls_d, walls_v = [], []
    for case, by_cfg in pairs.items():
        d, v = by_cfg.get("default"), by_cfg.get(variant)
        if d is None or v is None:
            continue
        walls_d.append(d["wall_ms"])
        walls_v.append(v["wall_ms"])
        if d["solved_strict"] and v["solved_strict"]:
            both.append(d["wall_ms"] / v["wall_ms"])
            if np.isfinite(d["ttt_strict_ms"]) and np.isfinite(v["ttt_strict_ms"]):
                ttt_both.append(d["ttt_strict_ms"] / max(v["ttt_strict_ms"], 1e-9))
        elif v["solved_strict"] and not d["solved_strict"]:
            rescued.append(case)
        elif d["solved_strict"] and not v["solved_strict"]:
            lost.append(case)
    total_ratio = sum(walls_d) / sum(walls_v) if walls_v and sum(walls_v) > 0 else float("nan")
    return {
        "n_common": len(walls_d),
        "total_ratio": total_ratio,
        "both_strict": len(both),
        "median_speedup_both_strict": statistics.median(both) if both else float("nan"),
        "median_ttt_ratio_both": statistics.median(ttt_both) if ttt_both else float("nan"),
        "rescued": rescued, "lost": lost,
    }


def fmt_ratio(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.2f}x"


def aggregate_table(records, pairs, budgets):
    print("\n== aggregate: config x family (final loss at the largest budget) ==")
    print(f"{'config':<9} {'family':<13} {'n':>4} {'loose':>9} {'strict':>9} "
          f"{'totwall_s':>9} {'medwall_ms':>10} {'med speedup*':>12} {'med ttt*':>9}")
    families = sorted({r["family"] for r in records})
    for config in CONFIGS:
        for family in families:
            sub = [r for r in records if r["config"] == config and r["family"] == family]
            if not sub:
                continue
            fam_pairs = {k: v for k, v in pairs.items()
                         if any(r["family"] == family for r in v.values())}
            st = ratio_stats(fam_pairs, config) if config != "default" else None
            print(f"{config:<9} {family:<13} {len(sub):>4} "
                  f"{sum(r['solved_loose'] for r in sub):>4}/{len(sub):<4} "
                  f"{sum(r['solved_strict'] for r in sub):>4}/{len(sub):<4} "
                  f"{sum(r['wall_ms'] for r in sub) / 1e3:>9.3f} "
                  f"{statistics.median(r['wall_ms'] for r in sub):>10.3f} "
                  f"{(fmt_ratio(st['median_speedup_both_strict']) if st else '-'):>12} "
                  f"{(fmt_ratio(st['median_ttt_ratio_both']) if st else '-'):>9}")
    print("  * paired vs default on cases solved strict under BOTH configurations "
          "(wall ratio / time-to-strict-target ratio from fit history).")
    print("  blocked configurations (no records) are absent by design -- see header.")
    print("\n== strict solved at each budget checkpoint (from fit history) ==")
    print(f"{'config':<9} {'family':<13} " + " ".join(f"{b:>9g}ms" for b in budgets))
    for config in CONFIGS:
        for family in families:
            sub = [r for r in records if r["config"] == config and r["family"] == family]
            if not sub:
                continue
            cells = []
            for b in budgets:
                key = f"{b:g}"
                cells.append(f"{sum(r['checkpoint_strict'].get(key, False) for r in sub):>4}"
                             f"/{len(sub):<4}")
            print(f"{config:<9} {family:<13} " + " ".join(f"{c:>9}" for c in cells))


def per_start_table(records):
    print("\n== breakdown: config x family x start (strict solved / n, total wall s) ==")
    families = sorted({r["family"] for r in records})
    for config in CONFIGS:
        row = []
        for family in families:
            for start in ("near", "far"):
                sub = [r for r in records if r["config"] == config
                       and r["family"] == family and r["start"] == start]
                if sub:
                    row.append(f"{family[:4]} {start}: "
                               f"{sum(r['solved_strict'] for r in sub)}/{len(sub)} "
                               f"({sum(r['wall_ms'] for r in sub) / 1e3:.2f}s)")
        if row:
            print(f"  {config:<9} " + "  ".join(row))


def extremal_cases(pairs, variant, k=5):
    scored = []
    for case, by_cfg in pairs.items():
        d, v = by_cfg.get("default"), by_cfg.get(variant)
        if d is None or v is None or not (d["solved_strict"] and v["solved_strict"]):
            continue
        scored.append((d["wall_ms"] / v["wall_ms"], case, d, v))
    scored.sort(key=lambda t: t[0])
    print(f"\n== paired detail ({variant} vs default, both strict-solved): "
          f"worst {k} and best {k} ==")
    for tag, chunk in (("worst", scored[:k]), ("best", scored[-k:][::-1])):
        for ratio, case, d, v in chunk:
            print(f"  {tag} {case[0]} {case[1]} p={d['p']} speedup={ratio:.2f}x "
                  f"wall {d['wall_ms']:.3f}->{v['wall_ms']:.3f} ms "
                  f"loss {d['loss_norm']:.2e}->{v['loss_norm']:.2e} "
                  f"steps {d['steps']}->{v['steps']}")


def verdict(records, pairs, features):
    print("\n== verdict vs the 2x criterion ==")
    sub_pairs = pairs
    for variant in ("lin", "spectral", "both"):
        st = ratio_stats(sub_pairs, variant)
        if st["n_common"] == 0:
            why = []
            if variant in ("lin", "both") and not features["linear_init"]:
                why.append("linear_init not exposed by the Python bindings")
            if variant in ("spectral", "both") and not features["spectral_init"]:
                why.append("spectral_init not exposed by the Python bindings")
            print(f"  {variant}: BLOCKED ({'; '.join(why) or 'not applicable'}) -- "
                  "no measurement possible through the Python package; ceiling n/a.")
            continue
        print(f"  {variant}: suite total-wall ratio {fmt_ratio(st['total_ratio'])} over "
              f"{st['n_common']} common cases; median speedup (both strict, "
              f"{st['both_strict']} cases) {fmt_ratio(st['median_speedup_both_strict'])}; "
              f"median ttt ratio {fmt_ratio(st['median_ttt_ratio_both'])}; "
              f"rescued {len(st['rescued'])}, lost {len(st['lost'])} strict solves.")
        classes = [
            ("sin far", lambda r: r["family"] == "sin_mixture" and r["start"] == "far"),
            ("exp far", lambda r: r["family"] == "exp_mixture" and r["start"] == "far"),
            ("mixtures near", lambda r: r["family"] != "coupled_tanh" and r["start"] == "near"),
            ("coupled_tanh", lambda r: r["family"] == "coupled_tanh"),
        ]
        for label, pred in classes:
            cp = {k: {c: r for c, r in v.items() if pred(r)}
                  for k, v in pairs.items() if any(pred(r) for r in v.values())}
            cp = {k: v for k, v in cp.items() if "default" in v and variant in v}
            if not cp:
                continue
            cst = ratio_stats(cp, variant)
            print(f"    class {label:<16} total {fmt_ratio(cst['total_ratio'])}  "
                  f"both-strict med {fmt_ratio(cst['median_speedup_both_strict'])} "
                  f"(n={cst['both_strict']})  2x: "
                  f"{'YES' if cst['total_ratio'] >= 2 else 'no'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "bench/configs/compact/synthetic_scale.toml"))
    ap.add_argument("--reps", type=int, default=3, help="timed reps per case (median wall)")
    ap.add_argument("--families", default="", help="comma list, e.g. exp_mixture,sin_mixture")
    ap.add_argument("--param-counts", default="", help="comma list, e.g. 8,32")
    ap.add_argument("--starts", default="near,far")
    ap.add_argument("--max-problems", type=int, default=0)
    ap.add_argument("--budget-ms", type=float, default=None,
                    help="default: the config's largest budget")
    ap.add_argument("--out-json", default="", help="optional path for the full records")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    budget_ms = args.budget_ms or float(max(cfg.budgets_ms))
    families = [s for s in args.families.split(",") if s] or None
    pcounts = [int(s) for s in args.param_counts.split(",") if s] or None
    starts = {s for s in args.starts.split(",") if s}

    features = detect_features()
    print("== environment / feature exposure ==")
    print(f"  config={args.config} seed={cfg.seed} budgets_ms={list(cfg.budgets_ms)} "
          f"fit budget={budget_ms:g} ms targets={list(cfg.targets)} success={cfg.success} "
          f"mode denom=problem.denom (mean_square)")
    print(f"  Model.fit signature: {features['fit_sig']}")
    print(f"  _core.Model.fit text signature: {features['core_sig']}")
    print(f"  linear_init exposed={features['linear_init']}  "
          f"spectral_init exposed={features['spectral_init']}  tier={features['tier']}")
    blocker = probe_blocker(features)
    if blocker:
        print(f"  BLOCKED probe: {blocker}")

    t0 = time.perf_counter()
    problems = build_synthetic_problems(cfg, families, pcounts, args.max_problems or None)
    models = compile_cache(problems)
    print(f"  built {len(problems)} synthetic problems "
          f"(families={families or 'all'} p={pcounts or 'config'} starts={sorted(starts)}) "
          f"in {time.perf_counter() - t0:.1f} s")
    ex = next((p for p in problems if p.model_name in ("exp_mixture", "sin_mixture")), None)
    if ex is not None:
        fam = ex.tags.get("family", ex.model_name)
        k = ex.p // 2
        print(f"  spectral heuristic example: {fam} p={ex.p} params="
              f"{list(ex.model.param_names)[:3]}... b-indices="
              f"{spectral_indices(list(ex.model.param_names), fam)} "
              f"(expected K..2K-1 with K={k}; name-based, not odd-parity)")

    t0 = time.perf_counter()
    records, skipped, _ = sweep(problems, models, cfg, features, args.reps, starts, budget_ms)
    wall = time.perf_counter() - t0
    ran = sorted({r["config"] for r in records})
    print(f"  sweep: {len(records)} case-configs x {args.reps} reps "
          f"({len(records) * args.reps} fits) in {wall:.1f} s wall; configs run={ran}; "
          f"compile/export skipped={len(skipped)}")
    active = [c for c in CONFIGS if c in ran]
    for config in CONFIGS:
        if config not in ran:
            print(f"    config {config}: BLOCKED / not applicable (see header)")

    pairs = paired(records)
    aggregate_table(records, pairs, cfg.budgets_ms)
    per_start_table(records)
    for variant in active:
        if variant != "default":
            extremal_cases(pairs, variant)
    verdict(records, pairs, features)

    if args.out_json:
        payload = {
            "config": str(args.config), "seed": cfg.seed, "budget_ms": budget_ms,
            "targets": list(cfg.targets), "success": cfg.success,
            "features": features, "blocker_probe": blocker,
            "configs_run": ran, "skipped": skipped, "records": records,
        }
        Path(args.out_json).write_text(json.dumps(payload, indent=1, default=float))
        print(f"\n  records written to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
