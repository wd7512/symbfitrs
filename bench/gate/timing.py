"""Per-case ABBA timing passes (PLAN_0_3_0.md §6.4).

Both builds run in warm workers on the same core. One pass visits every timed case once, in
an order shuffled by the pass index. Even positions measure A, B, B, A; odd positions
B, A, A, B. Each measurement is the median single-fit wall time over the case's ``repeats``
fits. Per case r = (tA1 + tA2) / (tB1 + tB2), so r > 1 means the candidate (B) is faster.
The pass score is the mean of log r over the cases: log M_pass.
"""

import math
import random

from .workers import ask


def _measure(proc, index, repeats):
    return ask(proc, f"time {index} {repeats}")["ns"]


ORDERS = ("alternate", "abba", "baab")


def one_pass(base, cand, timed: list[dict], pass_index: int, order_rule="alternate") -> dict:
    """``order_rule`` is ``alternate`` (the gate) or, for calibration, always ``abba``/``baab``."""
    order = list(range(len(timed)))
    random.Random(pass_index).shuffle(order)
    logs = {}
    for position, i in enumerate(order):
        repeats = timed[i]["repeats"]
        abba = position % 2 == 0 if order_rule == "alternate" else order_rule == "abba"
        if abba:
            a1 = _measure(base, i, repeats)
            b1 = _measure(cand, i, repeats)
            b2 = _measure(cand, i, repeats)
            a2 = _measure(base, i, repeats)
        else:
            b1 = _measure(cand, i, repeats)
            a1 = _measure(base, i, repeats)
            a2 = _measure(base, i, repeats)
            b2 = _measure(cand, i, repeats)
        logs[timed[i]["id"]] = math.log((a1 + a2) / (b1 + b2))
    return {"log_m": sum(logs.values()) / len(logs), "cases": logs}


def summarise(passes: list[float], confidence_z: float = 1.959964) -> dict:
    """M with a normal-approximation 95% interval over passes (report only)."""
    n = len(passes)
    mean = sum(passes) / n
    if n < 2:
        return {"m": math.exp(mean), "low": None, "high": None, "passes": n}
    sd = math.sqrt(sum((x - mean) ** 2 for x in passes) / (n - 1))
    half = confidence_z * sd / math.sqrt(n)
    return {
        "m": math.exp(mean),
        "low": math.exp(mean - half),
        "high": math.exp(mean + half),
        "passes": n,
        "sd": sd,
    }
