"""Stockfish-inspired paired evaluation and dual-gate SPRT for symbfitrs.

Accepts a candidate change only when paired evaluation against ``main`` (baseline)
establishes **both**:

1. **Quality non-regression**: paired ``(problem, start/seed)`` outcomes stay within
   tolerance on target reach, loss/residual, finite outputs, and (when present) ranking.
2. **Speedup**: paired wall-clock fit time or queue throughput improves by the target
   ratio (using sequential Wald LLR on paired log-speedup ``ln(t_base / t_cand)``).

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
class WaldConfig:
    """Sequential Wald LLR parameters with Bayesian variance shrinkage for small n."""

    alpha: float = 0.05
    beta: float = 0.05
    min_samples: int = 3
    prior_df: float = 4.0
    prior_sd: float = 0.03

    @property
    def upper(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1.0 - self.alpha))


@dataclass(frozen=True)
class SPRTState:
    """Current sequential test state for one metric stream."""

    n: int
    mean: float
    sd: float
    llr: float
    lower: float
    upper: float
    status: str  # "accept" | "reject" | "continue"
    ci_low: float
    ci_high: float

    @property
    def se(self) -> float:
        return self.sd / math.sqrt(self.n) if self.n > 0 else float("nan")


def wald_llr(
    samples: Sequence[float],
    mu0: float,
    mu1: float,
    cfg: WaldConfig,
) -> SPRTState:
    """One-sided sequential Wald LLR testing H0: mu <= mu0 vs H1: mu >= mu1."""
    arr = np.asarray(list(samples), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    lo, hi = cfg.lower, cfg.upper
    if n == 0:
        return SPRTState(
            0, float("nan"), float("nan"), 0.0, lo, hi, "continue", float("nan"), float("nan")
        )

    mean = float(arr.mean())
    ssq = float(np.sum((arr - mean) ** 2))
    sample_var = ssq / max(n - 1, 1)
    # Bayesian variance shrinkage prevents variance collapse at small n or zero-variance draws.
    shrunk_var = (ssq + cfg.prior_df * (cfg.prior_sd**2)) / max(n - 1 + cfg.prior_df, 1.0)
    shrunk_var = max(shrunk_var, 1e-18)
    sd = math.sqrt(sample_var) if n > 1 else cfg.prior_sd
    se = sd / math.sqrt(n)
    llr = (n * (mu1 - mu0) / shrunk_var) * (mean - 0.5 * (mu0 + mu1))

    if n < cfg.min_samples:
        status = "continue"
    elif llr >= hi:
        status = "accept"
    elif llr <= lo:
        status = "reject"
    else:
        status = "continue"

    return SPRTState(
        n=n,
        mean=mean,
        sd=sd,
        llr=float(llr),
        lower=lo,
        upper=hi,
        status=status,
        ci_low=mean - 1.96 * se,
        ci_high=mean + 1.96 * se,
    )


@dataclass(frozen=True)
class DualGateConfig:
    """Configuration for paired quality non-regression + runtime speedup gating."""

    alpha: float = 0.05
    beta: float = 0.05
    # Quality non-regression SPRT over trinomial pair scores q_i in {-1, 0, +1}
    quality_mu0: float = -0.02  # H0: >= 2 pp net regression
    quality_mu1: float = 0.002  # H1: non-inferiority / slight improvement
    quality_min_samples: int = 10
    quality_prior_df: float = 2.0
    quality_prior_sd: float = 0.15
    loss_rtol: float = 1e-6
    loss_atol: float = 1e-12
    # Speedup SPRT over paired log-speedup s_i = ln(t_base / t_cand)
    require_speedup: bool = True
    null_speedup: float = 1.00
    target_speedup: float = 1.05
    speed_min_samples: int = 3
    speed_prior_df: float = 4.0
    speed_prior_sd: float = 0.03
    # Minimum block duration (ms) when aggregating fit times so sub-us timer noise averages out
    min_timing_block_ms: float = 1.0
    # Ranking non-regression tolerance (Kendall tau drop allowed)
    max_tau_drop: float = 0.02

    def quality_wald(self) -> WaldConfig:
        return WaldConfig(
            alpha=self.alpha,
            beta=self.beta,
            min_samples=self.quality_min_samples,
            prior_df=self.quality_prior_df,
            prior_sd=self.quality_prior_sd,
        )

    def speed_wald(self) -> WaldConfig:
        return WaldConfig(
            alpha=self.alpha,
            beta=self.beta,
            min_samples=self.speed_min_samples,
            prior_df=self.speed_prior_df,
            prior_sd=self.speed_prior_sd,
        )


@dataclass
class DualGateResult:
    """Combined decision from the quality non-regression gate and the speed gate."""

    decision: str  # "pass" | "fail" | "continue"
    reason: str
    quality: SPRTState
    speed: SPRTState
    wdl: tuple[int, int, int]  # (wins, draws, losses) for candidate vs baseline
    hard_failures: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def speedup_geo(self) -> float:
        return math.exp(self.speed.mean) if math.isfinite(self.speed.mean) else float("nan")

    @property
    def speedup_ci(self) -> tuple[float, float]:
        if not (math.isfinite(self.speed.ci_low) and math.isfinite(self.speed.ci_high)):
            return (float("nan"), float("nan"))
        return (math.exp(self.speed.ci_low), math.exp(self.speed.ci_high))

    def to_dict(self) -> dict[str, Any]:
        lo, hi = self.speedup_ci
        return {
            "decision": self.decision,
            "reason": self.reason,
            "wdl": {"wins": self.wdl[0], "draws": self.wdl[1], "losses": self.wdl[2]},
            "quality": {
                "n": self.quality.n,
                "mean": self.quality.mean,
                "llr": self.quality.llr,
                "lower": self.quality.lower,
                "upper": self.quality.upper,
                "status": self.quality.status,
            },
            "speed": {
                "n": self.speed.n,
                "speedup_geo": self.speedup_geo,
                "ci95": [lo, hi],
                "llr": self.speed.llr,
                "lower": self.speed.lower,
                "upper": self.speed.upper,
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
            f"net={self.quality.mean:+.4f}, LLR={self.quality.llr:+.2f} "
            f"[{self.quality.lower:+.2f}, {self.quality.upper:+.2f}], status=`{self.quality.status}`)",
            f"- **Speed gate**: geomean speedup = `{self.speedup_geo:.4f}x` "
            f"(95% CI `[{lo:.4f}x, {hi:.4f}x]`, n={self.speed.n}, LLR={self.speed.llr:+.2f} "
            f"[{self.speed.lower:+.2f}, {self.speed.upper:+.2f}], status=`{self.speed.status}`)",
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

    q_state = wald_llr(q_arr, cfg.quality_mu0, cfg.quality_mu1, cfg.quality_wald())
    mu0_s = math.log(cfg.null_speedup)
    mu1_s = math.log(cfg.target_speedup)
    if math.isclose(mu1_s, mu0_s):
        # Degenerate test when target == null (e.g. pure non-slowdown check at 1.0x):
        # test H0: s <= ln(0.95) vs H1: s >= ln(1.00)
        mu0_s = math.log(0.95 * cfg.null_speedup)
        mu1_s = math.log(cfg.null_speedup)
    s_state = wald_llr(log_speedups, mu0_s, mu1_s, cfg.speed_wald())

    if failures:
        decision = "fail"
        reason = f"hard invariant failure ({failures[0]})"
    elif q_state.status == "reject":
        decision = "fail"
        reason = f"quality regression (LLR={q_state.llr:.2f} <= {q_state.lower:.2f})"
    elif cfg.require_speedup and s_state.status == "reject":
        decision = "fail"
        reason = f"speed gate rejected (LLR={s_state.llr:.2f} <= {s_state.lower:.2f})"
    elif q_state.status == "accept" and (not cfg.require_speedup or s_state.status == "accept"):
        decision = "pass"
        reason = "quality non-regression and speed gate accepted"
    else:
        decision = "continue"
        reason = (
            f"awaiting bounds (quality={q_state.status} LLR={q_state.llr:.2f}, "
            f"speed={s_state.status} LLR={s_state.llr:.2f})"
        )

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
    if cand_status in ("error", "failure") and base_status not in ("error", "failure"):
        return -1, f"{prefix}status regressed {base_status} -> {cand_status}"
    if not math.isfinite(cand_loss) and math.isfinite(base_loss):
        return -1, f"{prefix}non-finite loss ({cand_loss}) on finite baseline ({base_loss:.3e})"
    if cand_nonfinite > max(0, base_nonfinite) and base_nonfinite == 0:
        return -1, f"{prefix}introduced non-finite trials ({base_nonfinite} -> {cand_nonfinite})"

    # 1. Target-reach parity across checkpoints (loose/strict budgets)
    if base_ok or cand_ok:
        b_hits = sum(bool(x) for x in base_ok)
        c_hits = sum(bool(x) for x in cand_ok)
        if c_hits > b_hits and all(c or not b for b, c in zip(base_ok, cand_ok, strict=True)):
            return 1, None
        if c_hits < b_hits and all(b or not c for b, c in zip(base_ok, cand_ok, strict=True)):
            return -1, None
        if tuple(bool(x) for x in base_ok) != tuple(bool(x) for x in cand_ok):
            return (1 if c_hits > b_hits else (-1 if c_hits < b_hits else 0)), None

    # 2. Continuous loss comparison within tolerance
    if math.isfinite(base_loss) and math.isfinite(cand_loss):
        tol = atol + rtol * max(abs(base_loss), abs(cand_loss))
        diff = cand_loss - base_loss
        if diff < -tol:
            return 1, None
        if diff > tol:
            return -1, None
    return 0, None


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
    if len(b) != len(c) or not (b[key_cols].values == c[key_cols].values).all():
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
        q, fail = score_quality_pair(
            float(brow["best_loss"]),
            float(crow["best_loss"]),
            base_ok=b_ok,
            cand_ok=c_ok,
            base_nonfinite=int(brow.get("n_nonfinite", 0) or 0),
            cand_nonfinite=int(crow.get("n_nonfinite", 0) or 0),
            base_status=str(brow.get("status", "converged")),
            cand_status=str(crow.get("status", "converged")),
            rtol=cfg.loss_rtol,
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


def evaluate_round_pairs(
    round_pairs: Sequence[tuple[dict, dict]],
    cfg: DualGateConfig | None = None,
    discard_first: bool = True,
) -> DualGateResult:
    """Evaluate alternating ``(base_summary, cand_summary)`` pairs from ``bench.jobqueue``."""
    cfg = cfg or DualGateConfig()
    pairs = list(round_pairs)
    if discard_first and len(pairs) > 1:
        pairs = pairs[1:]

    q_scores: list[int] = []
    log_speedups: list[float] = []
    hard_failures: list[str] = []

    for r_idx, (base, cand) in enumerate(pairs):
        suite = base.get("suite")
        if suite != cand.get("suite"):
            raise ValueError(f"mismatched suites in round {r_idx}: {suite} vs {cand.get('suite')}")

        if suite == "quick-micro":
            b_cases = {c["name"]: c for c in base["cases"]}
            c_cases = {c["name"]: c for c in cand["cases"]}
            if set(b_cases) != set(c_cases):
                raise ValueError("mismatched quick-micro case sets")
            b_total = 0.0
            c_total = 0.0
            for name in sorted(b_cases):
                bc, cc = b_cases[name], c_cases[name]
                b_total += float(bc["median_ms"])
                c_total += float(cc["median_ms"])
                q, fail = score_quality_pair(
                    float(bc["loss"]),
                    float(cc["loss"]),
                    base_status=str(bc.get("status", "Converged")),
                    cand_status=str(cc.get("status", "Converged")),
                    rtol=1e-9,
                    atol=1e-12,
                    label=f"round{r_idx}/{name}",
                )
                q_scores.append(q)
                if fail:
                    hard_failures.append(fail)
            if b_total > 0 and c_total > 0:
                log_speedups.append(math.log(b_total / c_total))
        else:
            # quick-package: prefer per-case paired records if emitted; fallback to per_budget
            b_cases = {c["key"]: c for c in base.get("cases", [])}
            c_cases = {c["key"]: c for c in cand.get("cases", [])}
            if b_cases and set(b_cases) == set(c_cases):
                b_ms: list[float] = []
                c_ms: list[float] = []
                for key in sorted(b_cases):
                    bc, cc = b_cases[key], c_cases[key]
                    q, fail = score_quality_pair(
                        float(bc["best_loss"]),
                        float(cc["best_loss"]),
                        base_ok=bc.get("ok", ()),
                        cand_ok=cc.get("ok", ()),
                        base_nonfinite=int(bc.get("n_nonfinite", 0)),
                        cand_nonfinite=int(cc.get("n_nonfinite", 0)),
                        base_status=str(bc.get("status", "converged")),
                        cand_status=str(cc.get("status", "converged")),
                        rtol=cfg.loss_rtol,
                        atol=cfg.loss_atol,
                        label=f"round{r_idx}/{key}",
                    )
                    q_scores.append(q)
                    if fail:
                        hard_failures.append(fail)
                    b_ms.append(float(bc["elapsed_ms"]))
                    c_ms.append(float(cc["elapsed_ms"]))
                log_speedups.extend(_block_log_speedups(b_ms, c_ms, cfg.min_timing_block_ms))
            else:
                b_pb = base.get("per_budget", {})
                c_pb = cand.get("per_budget", {})
                for key in sorted(b_pb, key=float):
                    if key not in c_pb:
                        continue
                    bs = b_pb[key].get("success_loose_median", b_pb[key].get("success_1e-06", 0.0))
                    cs = c_pb[key].get("success_loose_median", c_pb[key].get("success_1e-06", 0.0))
                    if cs - bs < -0.005:
                        q_scores.append(-1)
                    elif cs - bs > 0.005:
                        q_scores.append(1)
                    else:
                        q_scores.append(0)
                first_k = sorted(b_pb, key=float)[0]
                bt = b_pb[first_k].get("total_ms_median", b_pb[first_k].get("total_ms"))
                ct = c_pb[first_k].get("total_ms_median", c_pb[first_k].get("total_ms"))
                if bt and ct and bt > 0 and ct > 0:
                    log_speedups.append(math.log(bt / ct))

    return combine_dual_gate(q_scores, log_speedups, cfg, hard_failures=hard_failures)


def evaluate_eb_pairs(
    base_recs: Sequence[dict],
    cand_recs: Sequence[dict],
    cfg: DualGateConfig | None = None,
    methods: Sequence[str] = ("independent", "pooled", "empirical_bayes", "empirical_bayes_pooled"),
) -> DualGateResult:
    """Evaluate paired ``bench.eb`` records matched by ``(suite, setting, n, seed, method)``."""
    cfg = cfg or DualGateConfig()
    key = lambda r: (r["suite"], r["setting"], r["n"], r["seed"], r["method"])  # noqa: E731
    b_map = {key(r): r for r in base_recs if r.get("method") in methods}
    c_map = {key(r): r for r in cand_recs if r.get("method") in methods}
    shared = sorted(set(b_map) & set(c_map))
    if not shared:
        raise ValueError("no matching empirical_bayes records between baseline and candidate")

    q_scores: list[int] = []
    log_speedups: list[float] = []
    hard_failures: list[str] = []
    for k in shared:
        br, cr = b_map[k], c_map[k]
        q, fail = score_quality_pair(
            float(br["func_median"]),
            float(cr["func_median"]),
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
