"""Single-start package scaling diagnostics outside the millisecond comparison."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from .config import SINGLE_THREAD_ENV

# Keep the cooperative budget below the process cap. A dense factorisation
# can run past a deadline, so each size gets a fresh, killable process.
# p -> (fit budget in ms, process timeout in seconds)
LIMITS = {128: (250, 8), 256: (500, 8), 512: (1500, 12), 999: (5000, 20)}
FAMILIES = ("coupled_tanh", "exp_mixture")


def expression(family, p):
    # Print the known sums directly to avoid quadratic SymPy construction.
    if family == "coupled_tanh":
        terms = "+".join(f"t{i}*cos({i}*pi*x)" for i in range(p))
        return f"tanh(({terms})/sqrt({p}))"
    if family == "exp_mixture":
        terms = "+".join(f"a{i}*exp(-b{i}*x)" for i in range(p // 2))
        return terms + ("+c" if p % 2 else "")
    raise ValueError(family)


def measure(family, p, seed):
    import numpy as np

    import symbfitrs

    from .suites.synthetic import make_problem

    pb = make_problem(family, p, np.random.default_rng(seed))
    expr = expression(family, p)
    start = time.perf_counter()
    model = symbfitrs.compile(expr, params=pb.model.param_names)
    compiled = time.perf_counter()
    result = model.fit(pb.model.x, pb.y, p0=pb.starts["near"], budget_ms=LIMITS[p][0])
    finished = time.perf_counter()
    return {
        "compile_ms": (compiled - start) * 1000,
        "fit_ms": (finished - compiled) * 1000,
        "status": result.status,
        "steps": result.steps,
        "nfev": result.nfev,
        "initial_mse": float(np.mean((pb.model.predict(pb.starts["near"]) - pb.y) ** 2)),
        "mse": result.loss if math.isfinite(result.loss) else None,
    }


def run(path: Path, seed: int):
    with path.open("w") as out:
        for p, (budget, timeout) in LIMITS.items():
            for family in FAMILIES:
                cmd = [sys.executable, "-m", "bench.scale", family, str(p), str(seed)]
                try:
                    raw = subprocess.check_output(
                        cmd, env={**os.environ, **SINGLE_THREAD_ENV}, timeout=timeout
                    )
                    result = json.loads(raw)
                except subprocess.TimeoutExpired:
                    result = {"status": "watchdog"}
                row = dict(
                    family=family,
                    p=p,
                    m=4 * p,
                    seed=seed,
                    budget_ms=budget,
                    timeout_s=timeout,
                    **result,
                )
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(f"{family} p={p}: {result}")


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))))
