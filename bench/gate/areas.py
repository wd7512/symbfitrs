"""Gate cases for the kinds of problem and sizes that the panel lacks: the competitive map's
large ones, queues of fits, bounded fits, fits with no start and one-off fits. Each kind is an area of
about 13 cases with its own line beside the overall one (pool.py). Timed in the LTC only.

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
SHA256 = "0f0b1c01845f9d25b346545ef62c47602a876a04b641c435d24f0c553dc6365c"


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


def _shared(shape, p, n, rng):
    """Height and centre of (p - 1)/2 peaks that share one width, as lines measured by one
    instrument do."""
    k = (p - 1) // 2
    x = np.linspace(0.0, float(k), n)
    height = rng.uniform(0.6, 1.8, k)
    centre = np.arange(k) + 0.5 + rng.uniform(-0.1, 0.1, k)
    u = (x - centre[:, None]) / 0.25
    if shape == "gauss":
        terms = [f"h{i}*exp(-((x - c{i})/s)^2)" for i in range(k)]
        y = height @ np.exp(-(u**2))
    else:
        terms = [f"h{i}/(1 + ((x - c{i})/s)^2)" for i in range(k)]
        y = height @ (1.0 / (1.0 + u**2))
    truth = np.r_[height, centre, 0.25]
    start = np.r_[height * 0.8, centre + rng.uniform(-0.08, 0.08, k), 0.29]
    names = [f"h{i}" for i in range(k)] + [f"c{i}" for i in range(k)] + ["s"]
    return _sum(terms), ("x",), x[None], names, truth, start, y


def _baseline(p, n, rng):
    """A peak on a baseline that is a linear spline through p - 3 knots."""
    k = p - 3
    x = np.linspace(0.0, 1.0, n)
    knots = np.linspace(0.0, 1.0, k)
    level = 1.0 + 0.3 * np.sin(5.0 * knots + rng.uniform(0.0, 6.0))
    terms = [f"a{i}*max(1 - abs(x - {t!r})*{k - 1}, 0)" for i, t in enumerate(knots.tolist())]
    terms.append("h*exp(-((x - m)/s)^2)")
    peak = np.array([0.8, 0.45, 0.12])
    y = np.interp(x, knots, level) + peak[0] * np.exp(-(((x - peak[1]) / peak[2]) ** 2))
    names = [f"a{i}" for i in range(k)] + ["h", "m", "s"]
    truth = np.r_[level, peak]
    return _sum(terms), ("x",), x[None], names, truth, np.r_[level * 0.95, 0.7, 0.47, 0.14], y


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


def _net(kind, p, n, rng):
    """One hidden tanh layer on ``kind`` inputs: the textbook large dense fit."""
    d, k = kind, (p - 1) // (kind + 2)
    x = rng.standard_normal((d, n))
    w = rng.standard_normal((k, d)) * (1.5 / np.sqrt(d))
    b = rng.uniform(-2.0, 2.0, k)
    a = rng.uniform(0.5, 1.5, k) * rng.choice([-1.0, 1.0], k)
    terms = [
        f"a{i}*tanh(b{i} + " + " + ".join(f"w{i}_{j}*v{j}" for j in range(d)) + ")"
        for i in range(k)
    ]
    names = [m for i in range(k) for m in (f"a{i}", f"b{i}", *[f"w{i}_{j}" for j in range(d)])]
    truth = np.r_[np.c_[a, b, w].ravel(), 0.5]
    y = a @ np.tanh(w @ x + b[:, None]) + 0.5
    start = truth * rng.uniform(0.95, 1.05, len(truth))
    return _sum(terms) + " + c", tuple(f"v{j}" for j in range(d)), x, [*names, "c"], truth, start, y


def _composed(kind, p, n, rng):
    """The map's two large dense shapes: a saturating and a rational function of weighted
    sums of the inputs."""
    d = p if kind == "tanh_sin" else p // 2
    x = rng.standard_normal((d, n)) / np.sqrt(d)
    truth = rng.standard_normal(p)
    if kind == "tanh_sin":
        z = _sum([f"w{i}*v{i}" for i in range(d)])
        u = truth @ x
        text, y, start = f"tanh({z}) + 0.1*sin({z})", np.tanh(u) + 0.1 * np.sin(u), 0.0 * truth
    else:
        top = _sum([f"w{i}*v{i}" for i in range(d)])
        bottom = _sum([f"w{d + i}*v{i}" for i in range(d)])
        text = f"{top}/(1 + {bottom}^2)"
        y = (truth[:d] @ x) / (1 + (truth[d:] @ x) ** 2)
        start = truth + 0.3 * rng.standard_normal(p)
    names = [f"w{i}" for i in range(p)]
    return text, tuple(f"v{i}" for i in range(d)), x, names, truth, start, y


def _lines(p, n, rng):
    """A mixture of p/3 spectral lines: two amplitudes and a frequency each."""
    k = p // 3
    x = np.linspace(0.0, 20.0, n)
    a, b = rng.uniform(0.5, 1.5, (2, k))
    w = 0.6 * (np.arange(k) + 1) + rng.uniform(-0.1, 0.1, k)
    terms = [f"a{i}*cos(w{i}*x) + b{i}*sin(w{i}*x)" for i in range(k)]
    y = a @ np.cos(np.outer(w, x)) + b @ np.sin(np.outer(w, x))
    names = [f"{c}{i}" for c in "abw" for i in range(k)]
    start = np.r_[a * 0.8, b * 0.8, w + rng.uniform(-0.02, 0.02, k)]
    return _sum(terms), ("x",), x[None], names, np.r_[a, b, w], start, y


def _many(p, n, rng):
    """(p - 1)/3 peaks of their own heights and widths on a level: a formula long enough that
    compiling it is a share of its first fit."""
    k = (p - 1) // 3
    x = np.linspace(0.0, 10.0, n)
    height = rng.uniform(0.7, 1.3, k)
    centre = (np.arange(k) + 0.5) * 10.0 / k
    width = np.full(k, 4.0 / k)
    terms = [f"a{i}*exp(-((x - c{i})/w{i})^2)" for i in range(k)]
    y = height @ np.exp(-(((x - centre[:, None]) / width[:, None]) ** 2)) + 0.2
    names = [f"{c}{i}" for i in range(k) for c in "acw"]
    truth = np.r_[np.c_[height, centre, width].ravel(), 0.2]
    start = np.r_[np.c_[height * 1.1, centre, width * 1.1].ravel(), 0.2]
    return _sum(terms) + " + b", ("x",), x[None], [*names, "b"], truth, start, y


# Small models for the queue, bounds and default-start areas: expression, names, truth.
SMALL = {
    "decay": ("a*exp(-b*x) + c", "abc", (2.0, 0.9, 0.4)),
    "gauss": ("a*exp(-((x - m)/s)^2) + d", "amsd", (1.8, 1.9, 0.7, 0.3)),
    "logistic": ("a/(1 + exp(-b*(x - c))) + d", "abcd", (2.0, 1.7, 1.9, 0.4)),
    "power": ("a*(x + 1)^b + c", "abc", (0.8, 1.4, 0.5)),
    "rational": ("a/(1 + b*x) + c", "abc", (2.2, 1.3, 0.3)),
    "wave": ("a*sin(b*x + c) + d", "abcd", (1.5, 1.2, 0.6, 0.2)),
    "biexp": ("a*exp(-b*x) + c*exp(-d*x)", "abcd", (2.0, 3.0, 1.0, 0.4)),
}


def _value(kind, x, t):
    if kind == "decay":
        return t[0] * np.exp(-t[1] * x) + t[2]
    if kind == "gauss":
        return t[0] * np.exp(-(((x - t[1]) / t[2]) ** 2)) + t[3]
    if kind == "logistic":
        return t[0] / (1 + np.exp(-t[1] * (x - t[2]))) + t[3]
    if kind == "power":
        return t[0] * (x + 1) ** t[1] + t[2]
    if kind == "rational":
        return t[0] / (1 + t[1] * x) + t[2]
    if kind == "wave":
        return t[0] * np.sin(t[1] * x + t[2]) + t[3]
    return t[0] * np.exp(-t[1] * x) + t[2] * np.exp(-t[3] * x)


def _terms(k, text):
    return " + ".join(text.replace("#", str(i)) for i in range(k))


# One-off fits of formulas people fit, short to long: expression, parameter values, x range.
# Each is compiled and fitted inside the timed call.
FORMULAS = {
    "exp": ("a*exp(-b*x)", {"a": 2.0, "b": 0.9}, (0, 4)),
    "michaelis": ("v*x/(k + x)", {"v": 2.0, "k": 0.8}, (0.1, 5)),
    "power": ("a*x^b + c", {"a": 0.8, "b": 1.4, "c": 0.5}, (0.1, 4)),
    "logistic": ("d + (a - d)/(1 + (x/c)^b)", {"a": 0.3, "b": 2.5, "c": 1.8, "d": 2.4}, (0.1, 5)),
    "gauss": ("a*exp(-0.5*((x - m)/s)^2) + c", {"a": 1.8, "m": 2.0, "s": 0.6, "c": 0.3}, (0, 4)),
    "weibull": ("a - (a - b)*exp(-(k*x)^d)", {"a": 2.0, "b": 0.3, "k": 0.6, "d": 1.8}, (0.1, 5)),
    "biexp": (
        "a*exp(-b*x) + c*exp(-d*x) + e",
        {"a": 2.0, "b": 3.0, "c": 1.0, "d": 0.4, "e": 0.2},
        (0, 5),
    ),
    "damped": (
        "a*exp(-g*x)*sin(w*x + f) + c",
        {"a": 1.8, "g": 0.3, "w": 2.5, "f": 0.6, "c": 0.2},
        (0, 6),
    ),
    "logistic5": (
        "d + (a - d)/(1 + (x/c)^b)^g",
        {"a": 0.3, "b": 2.5, "c": 1.8, "d": 2.4, "g": 1.3},
        (0.1, 5),
    ),
    "poly5": (
        "c0 + c1*x + c2*x^2 + c3*x^3 + c4*x^4 + c5*x^5",
        {f"c{i}": v for i, v in enumerate((0.5, 1.2, -0.8, 0.3, -0.05, 0.004))},
        (0, 4),
    ),
    "peaks3": (
        _terms(3, "h#*exp(-((x - m#)/s#)^2)") + " + b0 + b1*x",
        {f"h{i}": 1.0 + 0.3 * i for i in range(3)}
        | {f"m{i}": 1.5 + 2.5 * i for i in range(3)}
        | {f"s{i}": 0.6 for i in range(3)}
        | {"b0": 0.3, "b1": 0.05},
        (0, 8),
    ),
    "fourier": (
        "c + " + _terms(6, "a#*cos((# + 1)*x) + b#*sin((# + 1)*x)"),
        {"c": 0.5}
        | {f"a{i}": 1.0 / (i + 1) for i in range(6)}
        | {f"b{i}": 0.7 / (i + 1) for i in range(6)},
        (0, 6),
    ),
    "spectrum": (
        _terms(8, "h#/(1 + ((x - m#)/s#)^2)") + " + b0 + b1*x + b2*x^2",
        {f"h{i}": 1.0 + 0.1 * i for i in range(8)}
        | {f"m{i}": 1.0 + 2.0 * i for i in range(8)}
        | {f"s{i}": 0.4 for i in range(8)}
        | {"b0": 0.3, "b1": 0.02, "b2": 0.001},
        (0, 16),
    ),
}


def _formula(kind, p, n, rng):
    expr, base, span = FORMULAS[kind]
    x = np.linspace(*span, n)
    truth = np.array(list(base.values())) * rng.uniform(0.95, 1.05, p)
    # A peak's place is read off the data, so it starts closer than the rest.
    spread = np.where([name.startswith("m") and kind != "michaelis" for name in base], 0.02, 0.1)
    start = truth * (1 + spread * rng.uniform(-1.0, 1.0, p))
    scope = {"x": x, "exp": np.exp, "sin": np.sin, "cos": np.cos}
    y = eval(expr.replace("^", "**"), scope | dict(zip(base, truth, strict=True)))
    return expr, ("x",), x[None], list(base), truth, start, y


def _small(kind, p, n, rng):
    expr, names, base = SMALL[kind]
    x = np.linspace(0.0, 4.0, n)
    truth = np.array(base) * rng.uniform(0.9, 1.1, len(base))
    start = truth * rng.uniform(0.85, 1.15, len(truth))
    return expr, ("x",), x[None], list(names), truth, start, _value(kind, x, truth)


def _waves(p, n, rng):
    """p/2 periodic terms of known frequency, each acting on every point (large dense models).
    Unlike sines they could be exactly zero somewhere as far as the sparse solve can tell."""
    k = p // 2
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    height, pace = rng.uniform(0.5, 1.5, k), np.arange(1.0, k + 1.0)
    names = [f"a{i}" for i in range(k)] + [f"b{i}" for i in range(k)]
    y = height @ np.exp(np.sin(pace[:, None] * x))
    text = _sum([f"a{i}*exp(sin(b{i}*x))" for i in range(k)])
    return text, ("x",), x[None], names, np.r_[height, pace], np.r_[np.ones(k), pace], y


# (area, builder, its first argument, p, n, fits per timing measurement, extra case keys)
# Sizes are spread evenly; fits per measurement aim at about 4 ms.
def _table():
    rows = []

    def add(area, build, kind, p, n, repeats=1, **extra):
        rows.append((area, build, kind, p, n, repeats, extra))

    dense = ((100, 400, 2), (120, 480, 1), (150, 600, 1), (180, 720, 1), (200, 800, 1))
    for i, (p, n, r) in enumerate((*dense, (220, 880, 1), (250, 1000, 1), (280, 1120, 1))):
        add("large_dense", _dense, ("softplus", "atan")[i % 2], p, n, r)
    add("large_dense", _dense, "softplus", 320, 960)
    add("large_dense", _dense, "atan", 504, 1008)
    add("large_dense", _net, 8, 251, 1000)
    add("large_dense", _net, 16, 253, 1000)
    add("large_dense", _dense, "softplus", 1000, 2000)
    for p, n in (
        (60, 360),
        (80, 480),
        (100, 600),
        (110, 660),
        (120, 720),
        (140, 840),
        (160, 960),
        (180, 900),
        (200, 1000),
        (220, 880),
        (240, 960),
        (280, 840),
        (320, 960),
    ):
        add("sparse", _peaks, "narrow", p, n, max(1, 160 // p))
    for p in (100, 110, 120, 130, 140, 150, 160, 180, 200, 220, 240, 280, 320):
        add("separable", _peaks, "broad", p, 3 * p)
    for p in (101, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240):
        add("structured", _steps, None, p, 4 * p)
    for n in (10_000, 15_000, 20_000, 30_000, 50_000, 80_000, 120_000):
        add("large_n", _long, "logistic", 4, n, max(1, 40_000 // n))
    for n in (10_000, 15_000, 20_000, 30_000, 50_000, 80_000):
        add("large_n", _long, "peaks", 8, n)
    kinds = tuple(SMALL)
    for i in range(13):
        kind, n = kinds[i % len(kinds)], (30, 100, 300)[i % 3]
        p = len(SMALL[kind][2])
        add("queue", _small, kind, p, n, queue=64, threads=4 if i % 3 == 2 else 1)
        add("bounds", _small, kind, p, n + 7, 100, bounds_on=i % 2 == 0)
        add(
            "default_start",
            _small,
            ("decay", "rational", "logistic", "power")[i % 4],
            3 if i % 4 != 2 else 4,
            n + 13,
            100,
            default_start=True,
        )
    # Appended, so that the cases above keep their seeds (each is seeded by its index): larger
    # local models of other shapes. memory.py skips `later` ones, so its scenarios keep their cases.
    for shape, p, n in (("gauss", 201, 1200), ("gauss", 401, 1600), ("lorentz", 201, 1200)):
        add("sparse", _shared, shape, p, n, later=True)
    add("sparse", _baseline, None, 203, 1000, later=True)
    for i, (kind, (_, base, _)) in enumerate(FORMULAS.items()):
        n = max((30, 100, 300)[i % 3], 10 * len(base))
        add("one_off", _formula, kind, len(base), n, 150, compile=True)
    # 32 to 63 parameters, between the panel's small models and the large areas above.
    for build, kind, p, n, r in (
        (_peaks, "broad", 32, 96, 48),
        (_peaks, "broad", 48, 960, 4),
        (_peaks, "narrow", 40, 200, 16),
        (_peaks, "narrow", 60, 1500, 4),
        (_shared, "gauss", 33, 400, 8),
        (_shared, "lorentz", 49, 150, 16),
        (_lines, None, 36, 100, 40),
        (_lines, None, 60, 600, 4),
        (_composed, "tanh_sin", 32, 640, 12),
        (_composed, "tanh_sin", 56, 170, 16),
        (_composed, "rational", 40, 120, 32),
        (_composed, "rational", 62, 1000, 4),
        (_net, 4, 37, 500, 12),
        (_net, 8, 51, 160, 16),
        (_baseline, None, 43, 300, 12),
        (_steps, None, 52, 210, 4),
    ):
        add("mid_size", build, kind, p, n, r, later=True)
    # One-off fits of long formulas, where the compile grows faster than the formula.
    for p in (100, 301):
        add("one_off", _many, None, p, 2 * (p - 1), compile=True)
    # Dense sums large enough for the sparse solve to look at them: what that look costs.
    for p, n in ((360, 720), (400, 800), (500, 1000)):
        add("large_dense", _waves, None, p, n, later=True)
    return rows


CASES = tuple(_table())


def _case(index, area, build, kind, p, n, repeats, extra):
    rng = np.random.default_rng([SEED, index])
    args = (p, n, rng) if kind is None else (kind, p, n, rng)
    expr, variables, x, names, truth, start, clean = build(*args)
    noise = NOISE * rng.standard_normal(n)
    y = np.round(clean + noise, 9)  # shorter numbers: the workers parse them every pass
    x = np.round(x, 9)
    target = 1.001 * float(np.mean(noise**2))  # just above what the true parameters give
    extra = dict(extra)
    if "bounds_on" in extra:
        extra |= _bounds(kind, names, truth, start, x[0], y, extra.pop("bounds_on"))
        target = extra.pop("target", target)
        start = np.array(extra.pop("start", start))
    case = Case(
        f"area/{area}/p{p}-n{n}-{index}",
        expr,
        x[0].tolist() if len(x) == 1 else x.tolist(),
        y.tolist(),
        start.tolist(),
        target,
        BUDGET_MS,
        variables=variables,
        names=names,
    )
    return asdict(case) | {"repeats": repeats} | extra


def _bounds(kind, names, truth, start, x, y, active):
    """A box round the truth. When ``active``, the offset (the last parameter, or ``c``)
    may not reach its true value, and the best fit sits on that edge."""
    lo, hi = 0.25 * truth, 4.0 * truth
    out = {"bounds": {n: [float(a), float(b)] for n, a, b in zip(names, lo, hi, strict=True)}}
    if not active or kind == "biexp":
        return out
    j = 2 if kind in ("decay", "power", "rational") else 3
    edge = 0.5 * truth[j]
    out["bounds"][names[j]] = [float(lo[j]) / 2, float(edge)]
    # The other parameters refit: Gauss-Newton with the offset held on the edge.
    free = [i for i in range(len(truth)) if i != j]
    t = truth.copy()
    t[j] = edge
    for _ in range(100):
        r = y - _value(kind, x, t)
        jac = []
        for i in free:
            u = t.copy()
            u[i] += 1e-7
            jac.append((_value(kind, x, u) - _value(kind, x, t)) / 1e-7)
        step = np.linalg.lstsq(np.array(jac).T, r, rcond=None)[0]
        t[free] += 0.5 * step
    begin = np.clip(
        start, [b[0] for b in out["bounds"].values()], [b[1] for b in out["bounds"].values()]
    )
    return out | {
        "target": 1.001 * float(np.mean((y - _value(kind, x, t)) ** 2)),
        "start": begin.tolist(),
    }


def cases(stage: str) -> list[dict]:
    """The LTC's area cases, checked as one block against ``SHA256``; the STC has none."""
    if stage == "stc":
        return []
    rows = [_case(i, *spec) for i, spec in enumerate(CASES)]
    if canonical(rows) != SHA256:
        raise ValueError("the area cases changed: a new panel version is required")
    return rows
