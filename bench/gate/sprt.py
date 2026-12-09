"""Gaussian generalised SPRT on per-pass log speed scores (PLAN_0_3_0.md §6.5).

Each timing pass yields x = log M_pass (M = base time / candidate time, so x > 0 is
faster). The test compares two hypotheses on the mean mu of x:

* non-regression: H0 mu = log(1 - delta)  vs  H1 mu = 0
* gainer:         H0 mu = 0               vs  H1 mu = log(1 + g)

After n passes, with sigma^2 the sample variance of x (floored), the log-likelihood ratio is

    LLR = (mu1 - mu0) / sigma^2 * sum(x_i - (mu0 + mu1) / 2)

The test accepts H1 (pass) at LLR >= log((1 - beta) / alpha) and H0 (fail) at
LLR <= log(beta / (1 - alpha)). It decides nothing before ``min_passes`` and stops at
``max_passes``: there an undecided test is ``capped`` and the caller applies the mode's rule.
"""

import math
import random
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class Hypotheses:
    mu0: float
    mu1: float

    @classmethod
    def non_regression(cls, delta: float) -> "Hypotheses":
        return cls(math.log(1.0 - delta), 0.0)

    @classmethod
    def gainer(cls, gain: float) -> "Hypotheses":
        return cls(0.0, math.log(1.0 + gain))


@dataclass(frozen=True)
class Design:
    alpha: float
    beta: float
    sigma_floor: float
    min_passes: int
    max_passes: int

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1.0 - self.alpha))

    @property
    def upper(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)


def llr(xs, hyp: Hypotheses, design: Design) -> float:
    if len(xs) < 2:
        return 0.0
    variance = max(statistics.variance(xs), design.sigma_floor**2)
    midpoint = (hyp.mu0 + hyp.mu1) / 2.0
    return (hyp.mu1 - hyp.mu0) / variance * sum(x - midpoint for x in xs)


def state(xs, hyp: Hypotheses, design: Design) -> tuple[str, float]:
    """``("pass" | "fail" | "continue" | "capped", llr)`` after the passes in ``xs``."""
    value = llr(xs, hyp, design)
    if len(xs) >= design.min_passes:
        if value >= design.upper:
            return "pass", value
        if value <= design.lower:
            return "fail", value
    if len(xs) >= design.max_passes:
        return "capped", value
    return "continue", value


def simulate(mu: float, sigma: float, hyp: Hypotheses, design: Design, trials: int, seed=0):
    """Monte Carlo of the whole procedure with x ~ N(mu, sigma).

    Returns the share of trials ending pass, fail and capped, and the mean number of
    passes to the end of the test.
    """
    rng = random.Random(seed)
    ends = {"pass": 0, "fail": 0, "capped": 0}
    passes = 0
    for _ in range(trials):
        xs = []
        while True:
            xs.append(rng.gauss(mu, sigma))
            outcome, _ = state(xs, hyp, design)
            if outcome != "continue":
                ends[outcome] += 1
                passes += len(xs)
                break
    return {key: value / trials for key, value in ends.items()} | {"mean_passes": passes / trials}
