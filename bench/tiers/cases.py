"""Deterministic workloads shared by both sides of a run.

Tier 1 is a fast, independent synthetic panel. Tier 2 is a fixed, stratified
subset of the actual Tier 3 workload (issue #106). Tier 3 is the release sweep
and its case list is pinned by ``tests/unit/test_tier_contract.py``.
"""

from dataclasses import asdict, dataclass, field
from itertools import cycle, permutations

import numpy as np

from bench.config import CONFIG_DIR
from bench.experiment import load_config
from bench.fitter.export import symbolic_form
from bench.suites import build_problems, mgh, nist

SYNTHETIC_SEED = 57_013
SYNTHETIC_FAMILIES = (
    "linear",
    "exp",
    "gaussian",
    "rational",
    "damped",
    "sigmoid",
    "power",
    "multi",
)
SYNTHETIC_SIZES = (20, 42, 96, 128, 210, 512, 1024, 2000)
TIER1_CORE_CASES = 512
# 48 per added family keeps the panel at 662 cases: ~2.9 s at 4 blocks and ~5.9 s
# including the allowed retry on the slowest hosted runner observed. A 600-per-family
# panel (2,318 cases) measured 7.3-10.3 s at 4 blocks and breached the hard 10 s limit
# in 3 of 5 hosted A/A runs before any retry, so it is not a usable gate.
TIER1_EXTRA_CASES = 48  # per added family
TIER3_SYNTHETIC_CASES = 1536

# Tier 3 case groups that Tier 2 keeps in full. They are 17.6% of the new Tier 2
# block cost (mgh 11.1%, fitbenchmarking 5.1%, nist 0.7%) and 0.2% of Tier 3, so
# dropping any would lose real coverage without buying meaningful time.
TIER2_WHOLE_GROUPS = ("reproducer", "mgh", "nist", "fitbenchmarking")
TIER2_HELICAL_KEY = "mgh/07_helical_valley"  # all starts kept: guards the atan2 expression


@dataclass
class Case:
    id: str
    expr: str
    x: list
    y: list
    p0: list
    target_loss: float
    budget_ms: float
    variables: tuple = ("x",)
    names: list | None = None
    weights: list | None = None
    truth: list | None = None
    param_tol: float = 1e-5
    batch: bool = False
    rank_deficient: bool = False
    equivalent_truth: list[list[float]] = field(default_factory=list)
    minimum_norm: float | None = None


def _synthetic(index, family, rng, size):
    x = np.linspace(0.05, 2.0, size)
    truth = rng.uniform(0.3, 1.7, 4)
    a, b, c, d = truth
    p0 = truth * rng.uniform(0.87, 1.13, 4)
    expressions = {
        "linear": ("a*x + b*x^2 + c", a * x + b * x**2 + c, 3),
        "exp": ("a*exp(-b*x) + c", a * np.exp(-b * x) + c, 3),
        "gaussian": ("a*exp(-b*(x-c)^2) + d", a * np.exp(-b * (x - c) ** 2) + d, 4),
        "rational": ("a/(1+b*x) + c", a / (1 + b * x) + c, 3),
        "damped": ("a*exp(-b*x)*sin(c*x) + d", a * np.exp(-b * x) * np.sin(c * x) + d, 4),
        "sigmoid": ("a/(1+exp(-b*(x-c))) + d", a / (1 + np.exp(-b * (x - c))) + d, 4),
        "power": ("a*x^b + c", a * x**b + c, 3),
    }
    expr, y, count = expressions[family]
    return Case(
        f"synthetic/{family}/{index:04}",
        expr,
        x.tolist(),
        y.tolist(),
        p0[:count].tolist(),
        1e-16,
        25.0,
        truth=truth[:count].tolist(),
        batch=family in ("linear", "exp"),
    )


def _multivariate(index, rng, size):
    x = rng.uniform(-1, 1, (3, size))
    a, b, c, k = rng.uniform(0.3, 1.7, 4)
    y = a * x[0] + b * x[1] + c * np.tanh(k * x[2])
    return Case(
        f"synthetic/multivariate/{index:04}",
        "a*x + b*y + c*tanh(k*z)",
        x.tolist(),
        y.tolist(),
        [a * 1.1, b * 0.9, c * 1.1, k * 0.9],
        1e-16,
        25.0,
        variables=("x", "y", "z"),
        truth=[a, b, c, k],
    )


def _overlapping_peaks(index, rng, size):
    """Two Gaussians whose centres are closer than their widths (overlapping peaks)."""
    x = np.linspace(0.05, 2.0, size)
    a1, a2 = rng.uniform(0.3, 1.7, 2)
    b1, b2 = rng.uniform(15.0, 80.0, 2)
    c1 = rng.uniform(0.7, 1.2)
    c2 = c1 + rng.uniform(0.06, 0.18)
    truth = np.array([a1, b1, c1, a2, b2, c2])
    y = a1 * np.exp(-b1 * (x - c1) ** 2) + a2 * np.exp(-b2 * (x - c2) ** 2)
    return Case(
        f"synthetic/overlap/{index:04}",
        "a1*exp(-b1*(x-c1)^2) + a2*exp(-b2*(x-c2)^2)",
        x.tolist(),
        y.tolist(),
        (truth * rng.uniform(0.87, 1.13, truth.size)).tolist(),
        1e-16,
        25.0,
        truth=truth.tolist(),
    )


def _multiple_frequencies(index, rng, size):
    """Two damped sinusoids with incommensurate frequencies."""
    x = np.linspace(0.05, 2.0, size)
    a1, a2 = rng.uniform(0.3, 1.7, 2)
    b1, b2 = rng.uniform(0.3, 1.2, 2)
    c1 = rng.uniform(3.0, 6.0)
    c2 = c1 * rng.uniform(1.4, 1.8)
    truth = np.array([a1, b1, c1, a2, b2, c2])
    y = a1 * np.exp(-b1 * x) * np.sin(c1 * x) + a2 * np.exp(-b2 * x) * np.sin(c2 * x)
    return Case(
        f"synthetic/multifreq/{index:04}",
        "a1*exp(-b1*x)*sin(c1*x) + a2*exp(-b2*x)*sin(c2*x)",
        x.tolist(),
        y.tolist(),
        (truth * rng.uniform(0.87, 1.13, truth.size)).tolist(),
        1e-16,
        25.0,
        truth=truth.tolist(),
    )


def _fitted_change_point(index, rng, size):
    """A piecewise-linear hinge whose breakpoint x0 is a fitted parameter."""
    x = np.linspace(0.05, 2.0, size)
    a = rng.uniform(0.3, 1.7)
    b = rng.uniform(-1.5, 1.5)
    c = rng.uniform(0.3, 1.7)
    x0 = rng.uniform(0.5, 1.5)
    truth = np.array([a, b, c, x0])
    y = a + b * x + c * np.maximum(x - x0, 0.0)
    return Case(
        f"synthetic/change/{index:04}",
        "a + b*x + c*max(x-x0,0)",
        x.tolist(),
        y.tolist(),
        (truth * rng.uniform(0.87, 1.13, truth.size)).tolist(),
        1e-16,
        25.0,
        truth=truth.tolist(),
    )


def _synthetic_panel(count):
    """The shared synthetic generator, unchanged for every count it is given."""
    rng = np.random.default_rng(SYNTHETIC_SEED)
    families = cycle(SYNTHETIC_FAMILIES)
    cases = []
    for i in range(count):
        family = next(families)
        size = SYNTHETIC_SIZES[(i // 8 + i) % len(SYNTHETIC_SIZES)]
        if family == "multi":
            cases.append(_multivariate(i, rng, size))
        else:
            cases.append(_synthetic(i, family, rng, size))
    return cases, rng


def _reproducers():
    x = np.arange(1.0, 21.0)
    target = float(1.0 - x.sum() ** 2 / (x.size * (x @ x)))
    for k in (2, 3, 5, 10, 12):
        expr = "x*(" + "+".join(f"{j}*p{j}" for j in range(1, k + 1)) + ")"
        yield Case(
            f"reproducer/rank-{k:02}",
            expr,
            x.tolist(),
            [1.0] * x.size,
            [1.0] * k,
            target + 1e-12,
            25.0,
            rank_deficient=True,
            minimum_norm=float(x.sum() / ((x @ x) * np.linalg.norm(np.arange(1, k + 1)))),
        )
    yield Case(
        "reproducer/varpro-zero-column",
        "a*(1-b^x)",
        [1.0, 2.0, 3.0],
        [1.5, 2.25, 2.625],
        [1.0, 1.0],
        1e-16,
        25.0,
        truth=[3.0, 0.5],
    )


def _exchanged_truth(model, truth):
    # These models are sums of exchangeable terms. The certified parameter values
    # describe one ordering of the same function.
    groups = {
        "MGH17": ((1, 3), (2, 4)),
        "Lanczos1": ((0, 1), (2, 3), (4, 5)),
        "Lanczos2": ((0, 1), (2, 3), (4, 5)),
        "Lanczos3": ((0, 1), (2, 3), (4, 5)),
        "Gauss1": ((2, 3, 4), (5, 6, 7)),
        "Gauss2": ((2, 3, 4), (5, 6, 7)),
        "Gauss3": ((2, 3, 4), (5, 6, 7)),
    }.get(model)
    if groups is None or truth is None:
        return []
    alternatives = []
    for ordering in permutations(groups):
        if ordering == groups:
            continue
        values = truth.copy()
        for source, dest in zip(ordering, groups, strict=True):
            values[list(dest)] = truth[list(source)]
        alternatives.append(values.tolist())
    return alternatives


def _suite(name, budget_ms):
    cfg = load_config(CONFIG_DIR / f"{name}.toml")
    problems = build_problems(cfg, np.random.default_rng(cfg.seed))
    expected = {"mgh": len(mgh.load()), "nist_strd": len(nist.NAMES)}
    if not problems or (name in expected and len(problems) != expected[name]):
        raise ValueError(
            f"{name} has {len(problems)} problems, expected {expected.get(name, 'data')}"
        )
    for pb in problems:
        if not pb.starts:
            raise ValueError(f"{pb.pid} has no starts")
        expr, variables, params, cols = symbolic_form(pb.model)
        for start, p0 in pb.starts.items():
            initial_loss = pb.loss_at(p0)
            reference = pb.ref_loss if pb.ref_loss is not None else 0.8 * initial_loss
            if name == "mgh":
                slack = 1e-7 * max(initial_loss - reference, 1e-9)
            else:
                slack = 1e-8 * max(abs(reference), 1e-8)
            yield Case(
                f"{pb.pid}/{start}",
                expr,
                [c.tolist() for c in cols],
                pb.y.tolist(),
                p0.tolist(),
                (reference + slack) * pb.denom,
                budget_ms,
                variables=tuple(variables),
                names=params,
                weights=pb.weights.tolist() if pb.weights is not None else None,
                truth=pb.ref_params.tolist() if pb.ref_params is not None else None,
                param_tol=1e-4,
                equivalent_truth=_exchanged_truth(pb.model_name, pb.ref_params),
            )


def _tier1_cases():
    """Broad synthetic panel, independent of the Tier 2 sample.

    The first 512 cases keep the historical generator exactly. Three families are
    appended on the same RNG stream (so no existing case changes) to cover
    overlapping peaks, multiple frequencies and a fitted change point. Because the
    panel continues past 512 with distinct families, it is not a prefix of Tier 2
    or Tier 3.
    """
    cases, rng = _synthetic_panel(TIER1_CORE_CASES)
    makers = (_overlapping_peaks, _multiple_frequencies, _fitted_change_point)
    for k, make in enumerate(makers):
        for j in range(TIER1_EXTRA_CASES):
            index = TIER1_CORE_CASES + k * TIER1_EXTRA_CASES + j
            size = SYNTHETIC_SIZES[j % len(SYNTHETIC_SIZES)]
            cases.append(make(index, rng, size))
    cases.extend(_reproducers())
    return cases


def _tier3_cases():
    cases, _ = _synthetic_panel(TIER3_SYNTHETIC_CASES)
    cases.extend(_reproducers())
    cases.extend(_suite("mgh", 25.0))
    cases.extend(_suite("nist_strd", 25.0))
    for suite in ("synthetic_scale", "fitbenchmarking", "stringer2019_gratings"):
        cases.extend(_suite(suite, 25.0))
    return cases


def _select_tier2(cases):
    """Pick the fixed Tier 2 sample out of the actual Tier 3 list.

    The rule depends only on the Tier 3 case ids and ``batch`` flags:

    * ``reproducer`` is kept whole (sub-millisecond).
    * ``mgh``, ``nist`` and ``fitbenchmarking`` keep one in every three distinct
      problems by position (0, 3, 6, ...) with all of that problem's starts,
      plus every start of ``mgh/07_helical_valley`` so the original ``atan2``
      expression is always executed.
    * ``synthetic``: every ``batch`` case (all ``linear`` and ``exp``) is kept, so
      ``batch_ms`` measures exactly the same 384-job pool workload as Tier 3.
      Each of the other six families keeps four equally spaced cases (positions
      0, 48, 96 and 144 of 192).
    * ``scale``: curve 0, one start per family x p in {2, 8, 32, 64, 99} (15
      cases), alternating near/far by group position.
    * ``stringer2019``: the first sampled cell for all ten equations (10 cases),
      so ``paper``, ``double_gaussian`` and every ``idea_*`` group appears.

    The measured Tier 3 mix is stringer2019 58.7%, scale 22.0%, mgh 11.1%,
    fitbenchmarking 5.1%, synthetic 2.3%, nist 0.7%, reproducer 0.0%; the old
    Tier 2 cost 0.248 s rust per block-side and this sample targets <= 0.32 s.
    The selected cases preserve Tier 3 order. ``tests/unit/test_tier_contract.py``
    pins this list, the Tier 3 list and the covering guarantees.
    """
    problems = {group: {} for group in TIER2_WHOLE_GROUPS if group != "reproducer"}
    scale_starts = {}
    for case in cases:
        parts = case.id.split("/")
        if parts[0] in problems:
            problems[parts[0]].setdefault(case.id.rsplit("/", 1)[0], None)
        elif parts[0] == "scale" and parts[2] == "0":
            scale_starts.setdefault(parts[1], ("near", "far")[len(scale_starts) % 2])
    kept_problems = set().union(*(list(keys)[::3] for keys in problems.values()))
    kept_problems.add(TIER2_HELICAL_KEY)
    stringer_cell = next(
        (case.id.split("/")[2] for case in cases if case.id.startswith("stringer2019/")), None
    )
    selected = []
    for case in cases:
        parts = case.id.split("/")
        group = parts[0]
        if group == "reproducer":
            keep = True
        elif group in problems:
            keep = case.id.rsplit("/", 1)[0] in kept_problems
        elif group == "synthetic":
            keep = case.batch or (int(parts[2]) // 8) % 48 == 0
        elif group == "scale":
            keep = parts[2] == "0" and parts[3] == scale_starts[parts[1]]
        elif group == "stringer2019":
            keep = parts[2] == stringer_cell
        else:
            raise ValueError(f"Tier 3 group {group!r} has no Tier 2 selection rule")
        if keep:
            selected.append(case)
    return selected


def _tier2_cases():
    return _select_tier2(_tier3_cases())


def build_cases(tier: str) -> list[dict]:
    builders = {"tier1": _tier1_cases, "tier2": _tier2_cases, "tier3": _tier3_cases}
    if tier not in builders:
        raise ValueError(f"unknown tier {tier!r}")
    return [asdict(case) for case in builders[tier]()]
