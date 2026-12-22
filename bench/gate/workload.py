"""The gate's case workload: every case the panel, the frontier and pre-release draw from.

Synthetic families, rank-deficient reproducers and the mgh, nist, synthetic-scale,
fitbenchmarking and stringer2019 suites, each case with its starting point, target loss and
budget. Panel v2 and pre-release use the compact workload. An independent pin keeps
the original panel-v1 workload reproducible.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from itertools import cycle, permutations

import numpy as np

from bench.config import CONFIG_DIR, NOISE_AUDIT_FAMILIES, NOISE_AUDIT_TYPES
from bench.experiment import load_config
from bench.fitter.export import symbolic_form
from bench.metrics import reaches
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
SYNTHETIC_CASES = 1536
STATUSES = {"converged", "stalled", "deadline", "failure"}

# Repinned for the Roszman1 atan2 fix (#134). The unrounded (full-repr) digest at base
# 7f6b54e8b46884e0cb672674013b15936a44f1fd is
# 35757b02634bc33663087ea7aba286f8752b4dcd660dc9fd1479b90766bc98ff.
# Repinned for the weighted reproducer (panel v3, #191): both digests now include
# weighted/linear-cancellation.
WORKLOAD_SHA256 = "da7f0dda8afc24267e00f0cf6f36dce9b4ef6a0feaf4b3012d42666ba7128a57"
COMPACT_SHA256 = "b7ae027ae40328549406041e4bce4da91718375db642f37efaeba44ea1caa892"
# Panel-v4 candidate workload (experiment branch): the compact pool plus compact pools
# for the promoted empirical suites (soil, E. coli, XPS, physics/impedance in-tree
# fixtures; PSTR fetched-only — the pinned archive is downloaded and converted in-job
# by bench.fetch_pstr, SHA-256 fail-closed, never bundled, pending redistribution
# permission; see bench/PSTR.md). Pinned separately; the v3 builder above is untouched
# until/unless a panel-v4 activation is approved.
COMPACT_V4_SHA256 = "421b919cee82c6e4ff0eb923cf0108395e271f16159b1c96ace025c84349f7e0"
# Panel-v5 workload: the v4 compact rows verbatim plus the deterministic
# piecewise frontier cases above. The v4 builder and pin stay intact for history.
COMPACT_V5_SHA256 = "eb2353aa4440dd373ef7dfeb09d820e0206cd324a51750bf34ffaa52b388195b"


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
        "biexponential": ((0, 2), (1, 3)),  # noise audit: (a, b) and (c, d) terms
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


def _mirrored_truth(model, truth):
    """Sign and phase images of the noise-audit generators that give the same curve."""
    if truth is None:
        return []
    a, b, c, d = (truth.tolist() + [0.0] * 4)[:4]
    tau = 2 * math.pi
    images = {
        "multi": [[a, b, -c, -d]],  # c*tanh(k*z) is even in (c, k)
        "periodic": [  # a*sin(b*x + c) + d
            [a, b, c + tau, d],
            [a, b, c - tau, d],
            [-a, b, c + math.pi, d],
            [-a, b, c - math.pi, d],
            [-a, -b, -c, d],
            [a, -b, math.pi - c, d],
        ],
    }
    return images.get(model, [])


def _suite(name, budget_ms, config_dir=CONFIG_DIR):
    cfg = load_config(config_dir / f"{name}.toml")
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
        # The pinned engineering panel checks both certified fits and generators.
        truth = pb.generating_params if pb.generating_params is not None else pb.fitted_params
        for start, p0 in pb.starts.items():
            initial_loss = pb.loss_at(p0)
            reference = pb.ref_loss if pb.ref_loss is not None else 0.8 * initial_loss
            if name == "mgh":
                slack = 1e-7 * max(initial_loss - reference, 1e-9)
            else:
                slack = 1e-8 * max(abs(reference), 1e-8)
            # A noisy start can already sit at the sample's optimum: nothing to fit.
            noisy = name == "noise_audit" and pb.tags["noise"] != "none"
            if noisy and initial_loss <= reference + slack:
                continue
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
                truth=truth.tolist() if truth is not None else None,
                param_tol=1e-4,
                equivalent_truth=_exchanged_truth(pb.model_name, truth)
                + _mirrored_truth(pb.model_name, truth),
            )


def _weighted_reproducers():
    """Weighted residuals at a scale where w*f and w*y round before subtracting.

    x ~ 1e16 with w = 0.1 makes each weighted term ~1e15 (float spacing 0.125), so
    residuals formed as w*f - w*y quantise and the fit lands at a = 2.5 instead of
    the exact optimum a = 2; formed as w*(f-y) params, optimum and reported loss
    are exact. Panel v3's only addition over v2 (see bench/panel/panel-v3.json).
    """
    offsets = np.array([-2.0, 6.0])
    target = float(np.mean((0.1 * (2.0 - offsets)) ** 2))
    yield Case(
        "weighted/linear-cancellation",
        "x + a",
        [1e16, 1e16],
        (1e16 + offsets).tolist(),
        [0.0],
        target + 1e-12,
        25.0,
        names=["a"],
        weights=[0.1, 0.1],
        truth=[2.0],
    )


def _piecewise_cases():
    """Deterministic piecewise-expression cases (panel v5, #264).

    Builds predating ordered comparisons / ``where`` / ``clip`` cannot compile
    these expressions at all, so they enter the panel as frontier cases: never
    solved by the last release, solved by the build that adds the syntax. Starts
    stay close to the truth as in ``_synthetic`` (the asymmetric widths start
    equal, the symmetric start the syntax exists for); data is noiseless.
    """
    rng = np.random.default_rng(264_001)
    sizes = (64, 128, 256, 512)
    for k in range(4):
        size = sizes[k]
        x = np.linspace(-2.0, 2.0, size)
        a, c, wl, wr, p = (
            rng.uniform(1.5, 3.5),
            rng.uniform(-0.4, 0.4),
            rng.uniform(0.3, 0.6),
            rng.uniform(0.7, 1.1),
            rng.uniform(1.8, 2.6),
        )
        d = (x - c + np.pi) % (2 * np.pi) - np.pi
        width = np.where(d >= 0, wr, wl)
        mid = 0.5 * (wl + wr)
        yield Case(
            f"piecewise/asym_gaussian/{k:04}",
            "a*exp(-0.5*(abs(wrap(x-c))/where(wrap(x-c)>=0,wr,wl))**p)",
            x.tolist(),
            (a * np.exp(-0.5 * (np.abs(d) / width) ** p)).tolist(),
            [0.9 * a, c - 0.08, mid, mid, 2.0],
            1e-16,
            25.0,
            truth=[a, c, wr, wl, p],
        )
    for k in range(4):
        size = sizes[k]
        x = np.linspace(-1.0, 2.0, size)
        a, b = rng.uniform(0.5, 1.5), rng.uniform(-1.0, 1.0)
        d = b + rng.uniform(0.8, 1.5)
        yield Case(
            f"piecewise/segmented_linear/{k:04}",
            "where(x>=0.4,a*x+b,a*x+d)",
            x.tolist(),
            np.where(x >= 0.4, a * x + b, a * x + d).tolist(),
            [0.9 * a, b + 0.1, 0.9 * d],
            1e-16,
            25.0,
            truth=[a, b, d],
        )
    for k in range(4):
        size = sizes[k]
        x = np.linspace(0.0, 3.0, size)
        a, b, c = rng.uniform(1.0, 3.0), rng.uniform(0.5, 1.5), rng.uniform(-0.5, 0.5)
        yield Case(
            f"piecewise/clipped_exp/{k:04}",
            "a*exp(-b*clip(x,0,1))+c",
            x.tolist(),
            (a * np.exp(-b * np.clip(x, 0, 1)) + c).tolist(),
            [0.9 * a, 1.1 * b, c + 0.05],
            1e-16,
            25.0,
            truth=[a, b, c],
        )


def _cases(*, compact=False, empirical_compact=False):
    cases, _ = _synthetic_panel(SYNTHETIC_CASES)
    cases.extend(_reproducers())
    cases.extend(_weighted_reproducers())
    cases.extend(_suite("mgh", 25.0))
    cases.extend(_suite("nist_strd", 25.0))
    for suite in ("synthetic_scale", "fitbenchmarking", "stringer2019_gratings"):
        directory = CONFIG_DIR / "compact" if compact and suite != "fitbenchmarking" else CONFIG_DIR
        cases.extend(_suite(suite, 25.0, directory))
    if empirical_compact:
        for suite in (
            "soil_retention",
            "ecoli_growth",
            "xps_spectra",
            "pstr_investment",
            "impedance",
        ):
            cases.extend(_suite(suite, 25.0, CONFIG_DIR / "compact"))
    return cases


def round_floats(value):
    # Six significant digits: full-precision values differ in their last bits between the
    # macOS/arm64 dev machine and the Linux/x86 CI runner, so a tighter digest is not
    # portable (a twelve-digit version failed on Linux). This still catches
    # any meaningful change to a case, data point, start, target or budget; verbatim
    # membership is checked by the panel digests.
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item) for item in value]
    return value


def canonical(cases):
    encoded = json.dumps(
        round_floats(cases), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def build_workload() -> list[dict]:
    """Every case as a dict, checked against ``WORKLOAD_SHA256``."""
    rows = [asdict(case) for case in _cases()]
    if canonical(rows) != WORKLOAD_SHA256:
        raise ValueError("the gate workload changed: re-pin WORKLOAD_SHA256 and the panel digests")
    return rows


def build_compact_workload() -> list[dict]:
    """The shared panel-v3 and pre-release workload."""
    rows = [asdict(case) for case in _cases(compact=True)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate compact workload case id")
    if canonical(rows) != COMPACT_SHA256:
        raise ValueError("the compact workload changed: verify its inputs before re-pinning")
    return rows


def build_compact_v4_workload() -> list[dict]:
    """Panel-v4 candidate workload: compact pool plus promoted empirical compact pools."""
    rows = [asdict(case) for case in _cases(compact=True, empirical_compact=True)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate compact v4 workload case id")
    if canonical(rows) != COMPACT_V4_SHA256:
        raise ValueError("the compact v4 workload changed: verify its inputs before re-pinning")
    return rows


def build_compact_v5_workload() -> list[dict]:
    """Panel-v5 workload: v4 compact rows plus the piecewise frontier cases."""
    rows = build_compact_v4_workload()
    rows.extend(asdict(case) for case in _piecewise_cases())
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate compact v5 workload case id")
    if canonical(rows) != COMPACT_V5_SHA256:
        raise ValueError("the compact v5 workload changed: verify its inputs before re-pinning")
    return rows


GATED_NOISE = tuple(law for law in NOISE_AUDIT_TYPES[1:] if law != "cauchy")
NOISE_SHA256 = "0b93068e9ae5f986a52784586f254c9bc34da45317b9c46c60b737b8fab224e6"


def noise_cases():
    """One recovery case per family and gated noise law, rotating size and scale.

    Cauchy is reported by the audit but not gated: least squares has no stable optimum to
    recover under infinite-variance noise. Cases whose noisy optimum failed the recovery
    screen (no ``truth``) are left out for the same reason.
    """
    groups = {}
    for case in _suite("noise_audit", 25.0):
        _, family, noise, *_ = case.id.split("/")
        if noise in GATED_NOISE and case.truth is not None:
            groups.setdefault((family, noise), []).append(case)
    rows = []
    for i, family in enumerate(NOISE_AUDIT_FAMILIES):
        # Rotate each family's law order so the STC stride (every tenth case) meets all four.
        for offset in range(len(GATED_NOISE)):
            j = (offset + i + 2 * (i // 2)) % len(GATED_NOISE)
            group = groups[family, GATED_NOISE[j]]
            rows.append(asdict(group[(i + j) % len(group)]))
    if canonical(rows) != NOISE_SHA256:
        raise ValueError("the panel-v6 noise workload changed")
    return rows


def build_compact_v6_workload():
    """Independently pinned v5 and noise blocks, in that order."""
    return build_compact_v5_workload() + noise_cases()


# The audit's strict recovery target. Noisy panel cases use 1e-4, which a fit that
# stops while its parameters are still moving already meets.
SETTLE_TOL = 1e-6
SETTLE_SHA256 = "af89d0563f623e626f9b74724d957ab4b82bccf08894fdfbc6760b4f5cc5f62b"


def settle_pool():
    """Every eligible gated-law noise-audit case, scored at ``SETTLE_TOL``.

    Eligibility is that of ``noise_cases`` (gated law, screened optimum). Membership in
    the gate is decided from release evidence (``panel.build_settle``).
    """
    return [
        asdict(case)
        | {"id": case.id.replace("noise_audit/", "settle/", 1), "param_tol": SETTLE_TOL}
        for case in _suite("noise_audit", 25.0)
        if case.id.split("/")[2] in GATED_NOISE and case.truth is not None
    ]


def _coarse(value):
    return [_coarse(v) for v in value] if isinstance(value, list) else float(f"{value:.4g}")


def settle_digest(rows):
    """``canonical`` with the optima at four digits.

    A flat optimum is only reproducible to about 1e-7 between runner CPUs, which can
    flip its sixth digit. Data, starts and targets stay at six.
    """
    optima = ("truth", "equivalent_truth")
    return canonical([row | {key: _coarse(row[key]) for key in optima} for row in rows])


def settle_cases(ids):
    """The pool cases the panel file lists, pinned."""
    rows = [row for row in settle_pool() if row["id"] in set(ids)]
    if settle_digest(rows) != SETTLE_SHA256:
        raise ValueError("the panel-v7 settle workload changed")
    return rows


def valid(record):
    return (
        record.get("status") in STATUSES
        and record.get("finite_params") is True
        and record.get("loss") is not None
        and math.isfinite(record["loss"])
    )


def solved(case, record):
    """A fit solves a case: a valid record within the target loss and, with known parameters,
    within the case's parameter tolerance."""
    if (
        not valid(record)
        or record["status"] == "failure"
        or not reaches(record["loss"], 0.0, case["target_loss"], 0.0)
    ):
        return False
    if case["truth"] is None:
        return True
    error = record.get("parameter_error")
    return error is not None and error <= case["param_tol"]
