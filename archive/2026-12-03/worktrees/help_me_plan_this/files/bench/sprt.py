"""Stockfish-inspired paired evaluation and dual-gate SPRT for symbfitrs.

Accepts a candidate change only when paired evaluation against ``main`` (baseline)
establishes **both**:

1. **Quality non-regression**: paired ``(problem, start/seed)`` outcomes stay within
   tolerance on target reach, loss/residual, finite outputs, and (when present) ranking.
2. **Speedup**: paired wall-clock fit time or queue throughput improves by the target
   ratio (using sequential Student t bounds on paired log-speedup ``ln(t_base / t_cand)``).

Clear quality regressions, hard numerical failures, or slowdowns stop early instead of
consuming full benchmark sweeps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .scoring import ok_col


@dataclass(frozen=True)
class SpeedConfig:
    """Error budgets shared across the planned looks at paired log timings."""

    alpha: float = 0.05
    beta: float = 0.05
    min_samples: int = 3
    max_looks: int = 1


@dataclass(frozen=True)
class SpeedState:
    n: int
    mean: float
    status: str
    lower: float
    upper: float


def evaluate_speed(
    samples: Sequence[float], mu0: float, mu1: float, cfg: SpeedConfig
) -> SpeedState:
    """Use Student t bounds and Bonferroni spending across a fixed number of looks.

    Bounds assume independent, approximately normal paired log ratios. Estimating
    the variance uses n-1 degrees of freedom. Each allowed look spends at most
    alpha/max_looks on acceptance and beta/max_looks on rejection.
    """
    if not (0 < cfg.alpha < 1 and 0 < cfg.beta < 1 and cfg.max_looks > 0):
        raise ValueError("speed test requires error budgets in (0, 1) and at least one look")
    if mu0 > mu1:
        raise ValueError("speed target must be at or above the null threshold")

    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    mean = float(arr.mean()) if n else math.nan
    if n < max(2, cfg.min_samples):
        return SpeedState(n, mean, "continue", math.nan, math.nan)

    from scipy.stats import t

    # A floor can only widen the bounds, and avoids treating repeated timer ticks
    # as proof of exactly zero variance.
    se = max(float(arr.std(ddof=1)), 1e-12) / math.sqrt(n)
    lower = mean - float(t.isf(cfg.alpha / cfg.max_looks, n - 1)) * se
    upper = mean + float(t.isf(cfg.beta / cfg.max_looks, n - 1)) * se
    if lower > mu0 and (upper >= mu1 or mean >= (mu0 + mu1) / 2):
        status = "accept"
    elif upper < mu1:
        status = "reject"
    else:
        status = "continue"
    return SpeedState(n, mean, status, lower, upper)


@dataclass(frozen=True)
class DualGateConfig:
    """Configuration for paired quality non-regression + runtime speedup gating."""

    alpha: float = 0.05
    beta: float = 0.05
    quality_min_samples: int = 1
    loss_rtol: float = 1e-6
    loss_atol: float = 1e-12
    # Deadline-limited fits finish a variable number of steps. Keep the strict
    # settled-fit tolerance above, but allow a small band for achieved loss when
    # either side hit its wall-clock budget.
    deadline_loss_rtol: float = 0.05
    # Speedup SPRT over paired log-speedup s_i = ln(t_base / t_cand)
    require_speedup: bool = True
    null_speedup: float | None = None
    target_speedup: float = 1.05
    speed_min_samples: int = 3
    speed_max_looks: int = 1
    # Minimum block duration (ms) when aggregating fit times so sub-us timer noise averages out
    min_timing_block_ms: float = 1.0
    # Ranking non-regression tolerance (Kendall tau drop allowed)
    max_tau_drop: float = 0.02

    def speed_config(self) -> SpeedConfig:
        return SpeedConfig(self.alpha, self.beta, self.speed_min_samples, self.speed_max_looks)


@dataclass(frozen=True)
class QualityState:
    """Coverage and outcome of the fixed paired quality checks."""

    n: int
    mean: float | None
    status: str


@dataclass
class DualGateResult:
    """Combined decision from the quality non-regression gate and the speed gate."""

    decision: str  # "pass" | "fail" | "continue"
    reason: str
    quality: QualityState
    speed: SpeedState
    wdl: tuple[int, int, int]  # (wins, draws, losses) for candidate vs baseline
    hard_failures: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def speedup_geo(self) -> float:
        return math.exp(self.speed.mean) if math.isfinite(self.speed.mean) else float("nan")

    @property
    def speedup_ci(self) -> tuple[float, float]:
        if not (math.isfinite(self.speed.lower) and math.isfinite(self.speed.upper)):
            return (float("nan"), float("nan"))
        return (math.exp(self.speed.lower), math.exp(self.speed.upper))

    def to_dict(self) -> dict[str, Any]:
        lo, hi = self.speedup_ci
        return {
            "decision": self.decision,
            "reason": self.reason,
            "wdl": {"wins": self.wdl[0], "draws": self.wdl[1], "losses": self.wdl[2]},
            "quality": {
                "n": self.quality.n,
                "mean": self.quality.mean,
                "status": self.quality.status,
            },
            "speed": {
                "n": self.speed.n,
                "speedup_geo": self.speedup_geo,
                "decision_bounds": [lo, hi],
                "status": self.speed.status,
            },
            "hard_failures": self.hard_failures,
            "extra": self.extra,
        }

    def to_markdown(self, title: str = "Paired Dual-Gate SPRT") -> str:
        wins, draws, losses = self.wdl
        lo, hi = self.speedup_ci
        lines = [
            f"### {title}: **{self.decision.upper()}**",
            "",
            f"- **Reason**: {self.reason}",
            f"- **Quality gate**: W/D/L = `{wins}/{draws}/{losses}` (n={self.quality.n}, "
            f"status=`{self.quality.status}`)",
            f"- **Speed gate**: geomean speedup = `{self.speedup_geo:.4f}x` "
            f"(decision bounds `[{lo:.4f}x, {hi:.4f}x]`, n={self.speed.n}, "
            f"status=`{self.speed.status}`)",
        ]
        if self.hard_failures:
            lines.append(f"- **Hard failures ({len(self.hard_failures)})**:")
            for msg in self.hard_failures[:10]:
                lines.append(f"  - {msg}")
            if len(self.hard_failures) > 10:
                lines.append(f"  - ... and {len(self.hard_failures) - 10} more")
        return "\n".join(lines)


def combine_dual_gate(
    q_scores: Sequence[int],
    log_speedups: Sequence[float],
    cfg: DualGateConfig,
    hard_failures: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> DualGateResult:
    """Evaluate both gates on aligned paired observations and produce a single decision."""
    failures = list(hard_failures or [])
    q_arr = [int(x) for x in q_scores]
    wins = sum(1 for x in q_arr if x > 0)
    draws = sum(1 for x in q_arr if x == 0)
    losses = sum(1 for x in q_arr if x < 0)

    quality_status = (
        "reject" if losses else "accept" if len(q_arr) >= cfg.quality_min_samples else "continue"
    )
    q_state = QualityState(len(q_arr), sum(q_arr) / len(q_arr) if q_arr else None, quality_status)
    mu1_s = math.log(cfg.target_speedup)
    mu0_s = math.log(cfg.null_speedup) if cfg.null_speedup is not None else mu1_s
    s_state = evaluate_speed(log_speedups, mu0_s, mu1_s, cfg.speed_config())

    if failures:
        decision = "fail"
        reason = f"hard invariant failure ({failures[0]})"
    elif q_state.status == "reject":
        decision = "fail"
        reason = f"quality regression on {losses} paired case(s)"
    elif cfg.require_speedup and s_state.status == "reject":
        decision = "fail"
        reason = "speed gate rejected the target"
    elif q_state.status == "accept" and (not cfg.require_speedup or s_state.status == "accept"):
        decision = "pass"
        reason = (
            "quality and speed gates accepted" if cfg.require_speedup else "quality gate accepted"
        )
    else:
        decision = "continue"
        reason = f"awaiting bounds (quality={q_state.status}, speed={s_state.status})"

    return DualGateResult(
        decision=decision,
        reason=reason,
        quality=q_state,
        speed=s_state,
        wdl=(wins, draws, losses),
        hard_failures=failures,
        extra=dict(extra or {}),
    )


def score_quality_pair(
    base_loss: float,
    cand_loss: float,
    base_ok: Sequence[bool] = (),
    cand_ok: Sequence[bool] = (),
    base_nonfinite: int = 0,
    cand_nonfinite: int = 0,
    base_status: str = "converged",
    cand_status: str = "converged",
    rtol: float = 1e-6,
    atol: float = 1e-12,
    label: str = "",
) -> tuple[int, str | None]:
    """Return ``(trinomial_score in {-1, 0, +1}, hard_failure_or_None)`` for one pair."""
    prefix = f"{label}: " if label else ""
    if cand_status.lower().startswith(("error", "fail")) and not base_status.lower().startswith(
        ("error", "fail")
    ):
        return -1, f"{prefix}status regressed {base_status} -> {cand_status}"
    if not math.isfinite(cand_loss) and math.isfinite(base_loss):
        return -1, f"{prefix}non-finite loss ({cand_loss}) on finite baseline ({base_loss:.3e})"
    if cand_nonfinite > base_nonfinite:
        return -1, f"{prefix}introduced non-finite trials ({base_nonfinite} -> {cand_nonfinite})"

    checkpoints = list(zip(base_ok, cand_ok, strict=True))
    tol = atol + rtol * max(abs(base_loss), abs(cand_loss))
    diff = cand_loss - base_loss
    comparable = math.isfinite(base_loss) and math.isfinite(cand_loss)
    if any(b and not c for b, c in checkpoints) or (comparable and diff > tol):
        return -1, None
    if any(c and not b for b, c in checkpoints) or (comparable and diff < -tol):
        return 1, None
    return 0, None


def _deadline(*statuses: object) -> bool:
    """Whether any fit ended at its wall-clock budget."""
    return any(str(status).lower().startswith("deadline") for status in statuses)


def indexed_cases(records, key, label):
    """Index records while rejecting repeated case identities."""
    indexed = {}
    for record in records:
        ident = key(record)
        if ident in indexed:
            raise ValueError(f"{label}: duplicate case {ident!r}")
        indexed[ident] = record
    return indexed


def paired_keys(base, cand, label):
    missing = set(base) - set(cand)
    extra = set(cand) - set(base)
    if missing or extra:
        raise ValueError(
            f"{label}: missing candidate cases {sorted(missing)[:10]!r}; "
            f"unexpected candidate cases {sorted(extra)[:10]!r}"
        )
    if not base:
        raise ValueError(f"{label}: no cases")
    return sorted(base)


def _block_log_speedups(
    base_ms: Sequence[float],
    cand_ms: Sequence[float],
    min_block_ms: float,
) -> list[float]:
    """Aggregate tiny sub-ms cases into sequential blocks >= min_block_ms before taking log ratio."""
    ratios: list[float] = []
    acc_b = 0.0
    acc_c = 0.0
    for tb, tc in zip(base_ms, cand_ms, strict=True):
        if not (math.isfinite(tb) and math.isfinite(tc) and tb > 0 and tc > 0):
            continue
        acc_b += tb
        acc_c += tc
        if acc_b >= min_block_ms or acc_c >= min_block_ms:
            ratios.append(math.log(acc_b / acc_c))
            acc_b = 0.0
            acc_c = 0.0
    if acc_b > 0 and acc_c > 0:
        ratios.append(math.log(acc_b / acc_c))
    return ratios


def evaluate_paired_frames(
    base_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    budgets: Sequence[float],
    targets: Sequence[float] | None = None,
    cfg: DualGateConfig | None = None,
) -> DualGateResult:
    """Evaluate paired ``score_gate`` / ``scoring.score`` DataFrames on identical ``(problem, start)``."""
    cfg = cfg or DualGateConfig()
    key_cols = ["problem", "start"]
    b = base_df.sort_values(key_cols).reset_index(drop=True)
    c = cand_df.sort_values(key_cols).reset_index(drop=True)
    if b.duplicated(key_cols).any() or c.duplicated(key_cols).any():
        raise ValueError("duplicate (problem, start) pairs")
    if b.empty or len(b) != len(c) or not (b[key_cols].values == c[key_cols].values).all():
        raise ValueError(
            "baseline and candidate DataFrames do not share identical (problem, start) pairs"
        )

    # Determine checkpoint columns present in both frames
    ok_cols: list[str] = []
    if targets:
        for tg in targets:
            for bud in budgets:
                col = ok_col(tg, bud)
                if col in b.columns and col in c.columns:
                    ok_cols.append(col)
    else:
        for bud in budgets:
            col = f"ok_{bud:g}"
            if col in b.columns and col in c.columns:
                ok_cols.append(col)

    q_scores: list[int] = []
    hard_failures: list[str] = []
    for i in range(len(b)):
        brow, crow = b.iloc[i], c.iloc[i]
        b_ok = [bool(brow[col]) for col in ok_cols]
        c_ok = [bool(crow[col]) for col in ok_cols]
        b_status = str(brow.get("status", "converged"))
        c_status = str(crow.get("status", "converged"))
        q, fail = score_quality_pair(
            float(brow["best_loss"]),
            float(crow["best_loss"]),
            base_ok=b_ok,
            cand_ok=c_ok,
            base_nonfinite=int(brow.get("n_nonfinite", 0) or 0),
            cand_nonfinite=int(crow.get("n_nonfinite", 0) or 0),
            base_status=b_status,
            cand_status=c_status,
            rtol=cfg.deadline_loss_rtol if _deadline(b_status, c_status) else cfg.loss_rtol,
            atol=cfg.loss_atol,
            label=f"{brow['problem']}@{brow['start']}",
        )
        q_scores.append(q)
        if fail:
            hard_failures.append(fail)

    log_speedups = _block_log_speedups(
        b["elapsed_ms"].astype(float).tolist(),
        c["elapsed_ms"].astype(float).tolist(),
        cfg.min_timing_block_ms,
    )
    return combine_dual_gate(q_scores, log_speedups, cfg, hard_failures=hard_failures)


def _package_runs(summary: dict, label: str):
    """Recover ordered checkpoints and per-repeat cases from current or saved summaries."""
    runs = summary.get("runs", [summary])
    n_reps = summary.get("reps", len(runs))
    if not runs or len(runs) != n_reps:
        raise ValueError(f"{label}: missing per-repeat records; rerun the job")

    checkpoints = []
    for name in ("budgets", "targets"):
        values = summary.get(name, runs[0].get(name))
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f"{label}: missing ordered {name}; rerun the job")
        if any(run.get(name) != values for run in runs):
            raise ValueError(f"{label}: inconsistent {name} across repetitions")
        checkpoints.append(tuple(values))

    aggregate = indexed_cases(summary.get("cases", []), lambda c: c["key"], label)
    indexed_runs = []
    for i, run in enumerate(runs, start=1):
        run_label = f"{label} repetition {i} (rerun legacy jobs)"
        cases = indexed_cases(run.get("cases", []), lambda c: c["key"], run_label)
        paired_keys(aggregate, cases, run_label)
        indexed_runs.append(cases)
    n_flags = len(checkpoints[0]) * len(checkpoints[1])
    for cases in [aggregate, *indexed_runs]:
        if any(len(case.get("ok", ())) != n_flags for case in cases.values()):
            raise ValueError(f"{label}: checkpoint flags do not match budgets and targets")
    return checkpoints, aggregate, indexed_runs


def evaluate_round_pairs(
    round_pairs: Sequence[tuple[dict, dict]],
    cfg: DualGateConfig | None = None,
    discard_first: bool = True,
) -> DualGateResult:
    """Evaluate alternating ``(base_summary, cand_summary)`` pairs from ``bench.jobqueue``."""
    cfg = cfg or DualGateConfig()
    pairs = list(round_pairs)
    # The cold first round is only unreliable for timing. Quality outcomes from
    # that round are still real fits, so keep them and drop just the timing pair.
    discard_first_round = discard_first and len(pairs) > 1

    log_speedups: list[float] = []
    hard_failures: list[str] = []

    quality_by_key: dict[str, int] = {}
    for r_idx, (base, cand) in enumerate(pairs):
        suite = base.get("suite")
        if suite != cand.get("suite"):
            raise ValueError(f"mismatched suites in round {r_idx}: {suite} vs {cand.get('suite')}")

        if suite == "quick-micro":
            b_cases = indexed_cases(base["cases"], lambda c: c["name"], "baseline micro")
            c_cases = indexed_cases(cand["cases"], lambda c: c["name"], "candidate micro")
            keys = paired_keys(b_cases, c_cases, "quick-micro")
            b_total = 0.0
            c_total = 0.0
            for name in keys:
                bc, cc = b_cases[name], c_cases[name]
                b_total += float(bc["median_ms"])
                c_total += float(cc["median_ms"])
                b_status = str(bc.get("status", "Converged"))
                c_status = str(cc.get("status", "Converged"))
                q, fail = score_quality_pair(
                    float(bc["loss"]),
                    float(cc["loss"]),
                    base_status=b_status,
                    cand_status=c_status,
                    rtol=cfg.deadline_loss_rtol if _deadline(b_status, c_status) else 1e-9,
                    atol=1e-12,
                    label=f"round{r_idx}/{name}",
                )
                quality_by_key[name] = min(q, quality_by_key.get(name, q))
                if fail:
                    hard_failures.append(fail)
            if b_total > 0 and c_total > 0 and not (discard_first_round and r_idx == 0):
                log_speedups.append(math.log(b_total / c_total))
        elif suite == "quick-package":
            b_checkpoints, b_cases, b_runs = _package_runs(base, "baseline package")
            c_checkpoints, c_cases, c_runs = _package_runs(cand, "candidate package")
            if b_checkpoints != c_checkpoints:
                raise ValueError("mismatched quick-package budgets or targets")
            if len(b_runs) != len(c_runs):
                raise ValueError("mismatched quick-package repetition counts")
            keys = paired_keys(b_cases, c_cases, "quick-package")
            for i, (b_run, c_run) in enumerate(zip(b_runs, c_runs, strict=True), start=1):
                for key in keys:
                    br, cr = b_run[key], c_run[key]
                    b_status = str(br["status"])
                    c_status = str(cr["status"])
                    q, fail = score_quality_pair(
                        float(br["best_loss"]),
                        float(cr["best_loss"]),
                        base_ok=br["ok"],
                        cand_ok=cr["ok"],
                        base_nonfinite=int(br["n_nonfinite"]),
                        cand_nonfinite=int(cr["n_nonfinite"]),
                        base_status=b_status,
                        cand_status=c_status,
                        rtol=cfg.deadline_loss_rtol
                        if _deadline(b_status, c_status)
                        else cfg.loss_rtol,
                        atol=cfg.loss_atol,
                        label=f"round{r_idx}/rep{i}/{key}",
                    )
                    quality_by_key[key] = min(q, quality_by_key.get(key, q))
                    if fail:
                        hard_failures.append(fail)
            b_ms, c_ms = [], []
            for key in keys:
                bc, cc = b_cases[key], c_cases[key]
                b_status = str(bc.get("status", "converged"))
                c_status = str(cc.get("status", "converged"))
                q, _ = score_quality_pair(
                    float(bc["best_loss"]),
                    float(cc["best_loss"]),
                    base_ok=bc["ok"],
                    cand_ok=cc["ok"],
                    rtol=cfg.deadline_loss_rtol if _deadline(b_status, c_status) else cfg.loss_rtol,
                    atol=cfg.loss_atol,
                    label=f"round{r_idx}/{key}",
                )
                quality_by_key[key] = min(q, quality_by_key.get(key, q))
                b_ms.append(float(bc["elapsed_ms"]))
                c_ms.append(float(cc["elapsed_ms"]))
            if not (discard_first_round and r_idx == 0):
                log_speedups.append(math.log(sum(b_ms) / sum(c_ms)))
        else:
            raise ValueError(f"unsupported paired suite {suite!r}")

    return combine_dual_gate(list(quality_by_key.values()), log_speedups, cfg, hard_failures)


def eb_quality_loss(record: dict) -> float:
    if record["suite"].startswith("stringer"):
        if "heldout_mse_median" not in record:
            raise ValueError(
                "Stringer records need absolute held-out MSE; rerun with the current harness"
            )
        return float(record["heldout_mse_median"])
    return float(record["func_median"])


def evaluate_eb_pairs(
    base_recs: Sequence[dict],
    cand_recs: Sequence[dict],
    cfg: DualGateConfig | None = None,
    methods: Sequence[str] = ("independent", "pooled", "empirical_bayes", "empirical_bayes_pooled"),
) -> DualGateResult:
    """Evaluate paired ``bench.eb`` records matched by ``(suite, setting, n, seed, method)``."""
    cfg = cfg or DualGateConfig()
    key = lambda r: (r["suite"], r["setting"], r["n"], r["seed"], r["method"])  # noqa: E731
    b_map = indexed_cases((r for r in base_recs if r.get("method") in methods), key, "baseline EB")
    c_map = indexed_cases((r for r in cand_recs if r.get("method") in methods), key, "candidate EB")
    shared = paired_keys(b_map, c_map, "empirical Bayes")

    q_scores: list[int] = []
    log_speedups: list[float] = []
    hard_failures: list[str] = []
    for k in shared:
        br, cr = b_map[k], c_map[k]
        q, fail = score_quality_pair(
            eb_quality_loss(br),
            eb_quality_loss(cr),
            rtol=1e-4,
            atol=1e-9,
            label="/".join(str(x) for x in k),
        )
        q_scores.append(q)
        if fail:
            hard_failures.append(fail)
        bt, ct = float(br.get("time_s", 0.0)), float(cr.get("time_s", 0.0))
        if math.isfinite(bt) and math.isfinite(ct) and bt > 0 and ct > 0:
            log_speedups.append(math.log(bt / ct))
    return combine_dual_gate(q_scores, log_speedups, cfg, hard_failures=hard_failures)
