"""Per-case ABBA timing passes (PLAN_0_3_0.md §6.4).

Both builds run in warm workers on the same core. One pass visits every timed case once, in
an order shuffled by the pass index. Each case alternates between A, B, B, A and B, A, A, B
from one pass to the next (case ``i`` in pass ``k`` uses ABBA when ``i + k`` is even), so
over any two passes every case is measured in both orders once, and in every pass half the
cases use each order. The first and last of the four measurements read about 0.5% slower
than the middle two; choosing the order by shuffled position instead left some cases with
22 ABBA passes out of 30, and identical builds measured up to 0.5% apart
(GATE_V2_VALIDATION.md, third round). Each measurement is the median single-fit wall time over the case's ``repeats``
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
    for i in order:
        repeats = timed[i]["repeats"]
        abba = (i + pass_index) % 2 == 0 if order_rule == "alternate" else order_rule == "abba"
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
    # M is the panel's alone, so the small fits keep their own line however the area cases
    # (areas.py) move; those are judged by area (pool.py).
    panel = [v for case, v in logs.items() if not case.startswith("area/")]
    return {"log_m": sum(panel) / len(panel), "cases": logs}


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
