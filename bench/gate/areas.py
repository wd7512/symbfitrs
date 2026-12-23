"""Gate cases for the competitive map's kinds of problem and sizes that the panel lacks.
Each kind is an area with its own line beside the overall one (pool.py).

The problems are the gate's own: no model, data or seed is shared with the benchmarks
behind the map, so a change tuned to the gate cannot tune to our scoreboard. Above 1,000
parameters nothing is timed: one such fit takes several seconds.
"""

from dataclasses import asdict

import numpy as np

from .workload import Case, canonical

SEED = 20261222
NOISE = 1e-3  # added to y, so a fit ends at a noise floor and not at rounding error
BUDGET_MS = 10_000.0
SHA256 = "ce61d51623bfccb423ae8adebc23a9684b8b4efd9a428292d5b80fba00805f83"


def _sum(terms):
    """A balanced sum, which keeps the expression's depth logarithmic."""
    if len(terms) == 1:
        return terms[0]
    half = len(terms) // 2
    return f"({_sum(terms[:half])} + {_sum(terms[half:])})"


def _dense(kind, p, n, rng):
    """One response of a linear combination of p inputs (large dense models)."""
    x = rng.uniform(-1.0, 1.0, (p, n)) * np.sqrt(3.0 / p)
    truth = rng.uniform(-1.5, 1.5, p)
    z = _sum([f"w{i}*v{i}" for i in range(p)])
    text, value = {
        "softplus": (f"log(1 + exp({z}))", lambda u: np.logaddexp(0.0, u)),
        "atan": (f"atan({z})", np.arctan),
    }[kind]
    names = [f"w{i}" for i in range(p)]
    return text, tuple(f"v{i}" for i in range(p)), x, names, truth, truth * 0.5, value(truth @ x)


def _peaks(shape, p, n, rng):
    """Height and centre of p/2 peaks: broad overlapping ones (separable) or narrow ones,
    where each point feels only its neighbours (sparse)."""
    k = p // 2
    x = np.linspace(0.0, float(k), n)
    height = rng.uniform(0.6, 1.8, k)
    centre = np.arange(k) + 0.5 + rng.uniform(-0.1, 0.1, k)
    if shape == "broad":
        terms = [f"h{i}/(1 + ((x - c{i})/0.5)^2)" for i in range(k)]
        y = height @ (1.0 / (1.0 + ((x - centre[:, None]) / 0.5) ** 2))
    else:
        terms = [f"h{i}*exp(-((x - c{i})/0.25)^2)" for i in range(k)]
        y = height @ np.exp(-(((x - centre[:, None]) / 0.25) ** 2))
    truth = np.r_[height, centre]
    start = np.r_[height * 0.8, centre + rng.uniform(-0.08, 0.08, k)]
    names = [f"h{i}" for i in range(k)] + [f"c{i}" for i in range(k)]
    return _sum(terms), ("x",), x[None], names, truth, start, y


def _steps(p, n, rng):
    """p - 1 smooth steps at known places, sharing one width (a structured model)."""
    k = p - 1
    x = np.linspace(0.0, float(k), n)
    height = rng.uniform(0.5, 1.5, k)
    centre = np.arange(k) + 0.5
    terms = [f"h{i}*tanh((x - {c})/s)" for i, c in enumerate(centre)]
    y = height @ np.tanh((x - centre[:, None]) / 0.6)
    names = [f"h{i}" for i in range(k)] + ["s"]
    return _sum(terms), ("x",), x[None], names, np.r_[height, 0.6], np.r_[height * 0.8, 1.0], y


def _long(kind, p, n, rng):
    """Few parameters, many observations."""
    x = np.linspace(0.0, 4.0, n)
    if kind == "logistic":
        truth = np.array([2.0, 1.7, 1.9, 0.4])
        y = truth[0] / (1 + np.exp(-truth[1] * (x - truth[2]))) + truth[3]
        text, names = "a/(1 + exp(-b*(x - c))) + d", ["a", "b", "c", "d"]
    else:
        truth = np.array([2.0, 0.7, 2.2, 0.3, 1.1, 3.0, 0.5, 0.2])
        a, m, b, q, c, r, s, d = truth
        y = a * np.exp(-((x - m) ** 2)) + b * np.exp(-((x - q) ** 2) / 0.5)
        y = y + c * np.exp(-((x - r) ** 2) / s) + d
        text = "a*exp(-(x - m)^2) + b*exp(-(x - q)^2/0.5) + c*exp(-(x - r)^2/s) + d"
        names = ["a", "m", "b", "q", "c", "r", "s", "d"]
    return text, ("x",), x[None], names, truth, truth * rng.uniform(0.92, 1.08, len(truth)), y


# (area, builder, its first argument, p, n, fits per timing measurement, also in STC)
CASES = (
    ("large_dense", _dense, "softplus", 50, 200, 8, True),
    ("large_dense", _dense, "atan", 150, 600, 1, True),
    ("large_dense", _dense, "softplus", 320, 960, 1, False),
    ("large_dense", _dense, "atan", 504, 1008, 1, False),
    ("sparse", _peaks, "narrow", 60, 360, 2, True),
    ("sparse", _peaks, "narrow", 160, 960, 1, True),
    ("sparse", _peaks, "narrow", 320, 960, 1, False),
    ("sparse", _peaks, "narrow", 504, 1008, 1, False),
    ("separable", _peaks, "broad", 160, 960, 1, True),
    ("separable", _peaks, "broad", 320, 960, 1, False),
    ("separable", _peaks, "broad", 504, 1008, 1, False),
    ("structured", _steps, None, 160, 800, 1, True),
    ("structured", _steps, None, 320, 960, 1, False),
    ("structured", _steps, None, 504, 1008, 1, False),
    ("large_n", _long, "logistic", 4, 20_000, 2, True),
    ("large_n", _long, "peaks", 8, 20_000, 1, True),
    ("large_n", _long, "logistic", 4, 200_000, 1, False),
    ("large_n", _long, "peaks", 8, 200_000, 1, False),
)


def _case(index, area, build, kind, p, n, repeats):
    rng = np.random.default_rng([SEED, index])
    args = (p, n, rng) if kind is None else (kind, p, n, rng)
    expr, variables, x, names, truth, start, clean = build(*args)
    noise = NOISE * rng.standard_normal(n)
    case = Case(
        f"area/{area}/p{p}-n{n}",
        expr,
        x[0].tolist() if len(x) == 1 else x.tolist(),
        (clean + noise).tolist(),
        start.tolist(),
        1.001 * float(np.mean(noise**2)),  # just above what the true parameters give
        BUDGET_MS,
        variables=variables,
        names=names,
    )
    return asdict(case) | {"repeats": repeats}


def cases(stage: str) -> list[dict]:
    """The stage's cases, with ``repeats``; the whole block is checked against ``SHA256``."""
    rows = [_case(i, *spec[:-1]) for i, spec in enumerate(CASES)]
    if canonical(rows) != SHA256:
        raise ValueError("the area cases changed: a new panel version is required")
    return [row for row, spec in zip(rows, CASES, strict=True) if stage == "ltc" or spec[-1]]


def stc_ids() -> set[str]:
    return {f"area/{a}/p{p}-n{n}" for a, _, _, p, n, _, stc in CASES if stc}
