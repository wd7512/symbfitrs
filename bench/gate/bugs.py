"""Gate cases for solver bugs: a wrong or unfinished fit (issues 327-330, 351, 314, 368, 374 and 414) or
a wrong status (331). The guards check that a right start still ends right, and for 331 and 314
that a right answer still says converged.

All but the guards start unsolved and count towards S once fixed, so bringing a bug back
lowers S. They are judged on quality only, never timed, and stay outside ``PANEL_SHA256``:
adding one must not reopen a build the ledger has failed. They have known parameters where
these are unique, so a wrong answer cannot pass whatever loss or status the build reports.

Crashes (332) would end the whole gate run, so that bug belongs in ordinary tests.
"""

from dataclasses import asdict

import numpy as np

from .workload import Case, _suite, canonical

SHA256 = "39c6ca8f6ac485b070b2bf7255b2f29923a43c0f6bbd55f503884b716eb6d2c6"
BUDGET_MS = 25.0
# The jump sits midway between two points, not at the median of x as in issue 351, where a
# restart from the median would solve it. The loss pins the gap; this relative tolerance on
# the position (+/- 0.055) covers it.
JUMP = 1.37755
STEP_TOL = 0.04


def _case(name, expr, x, y, p0, truth, target=1e-12, **extra):
    case = Case(f"bug/{name}", expr, x.tolist(), y.tolist(), p0, target, BUDGET_MS, truth=truth)
    return asdict(case) | extra


def _absorbed() -> list[dict]:
    """Issue 374: a linear parameter absorbs another one, which leaves nothing of that one's
    column but rounding, and the fit ends "converged" with the rest unfitted."""
    x = np.linspace(0.0, 5.0, 50)
    decay = 2.0 * np.exp(-0.7 * (x - 1.0))
    rise = np.linspace(0.2, 5.0, 60)
    steep = 2.0 * (rise / 1.5) ** 1.3 + 1.0
    off = [2.04, 0.69, 1.1]
    return [
        _case("374-shift", "a*exp(-b*(x - c))", x, decay, off, None),
        _case("374-far", "a*exp(-b*(x - c))", x + 1000.0, decay, [2.04, 0.69, 1001.02], None),
        _case("374-offset", "a*exp(-b*(x - c)) + d", x, decay + 0.5, off + [0.51], None),
        _case(
            "374-power",
            "a*(x/c)^b + d",
            rise,
            steep,
            [1.88, 1.44, 0.54, 1.07],
            None,
            names=["a", "c", "b", "d"],
        ),
        _case(
            "374-right",
            "a*exp(-b*x)",
            x,
            decay,
            [3.5, 0.8],
            [2.0 * float(np.exp(0.7)), 0.7],
            converges=True,
        ),
    ]


def _leaps() -> list[dict]:
    """Issue 314: the first step leaps far out, where the fit stops as "converged"."""
    peak = np.linspace(-10.0, 10.0, 100)
    # FitBenchmarking's gauss_exact: 12 decimals, so the far tails are 0, and Poisson weights.
    gauss = np.round(5.0 * np.exp(-((peak + 3.0) ** 2) / 4.5), 12)
    poisson = (1.0 / np.maximum(np.sqrt(gauss), 1e-8)).tolist()
    bell = "a*exp(-(c - x)^2/(2*w^2))"
    at = np.linspace(0.0, 16.0, 17)
    tan = 140.0 * np.tan(0.15 * (1 - at / 16) - 0.25 * (at / 16))
    # YFITU's weights, but with the zero's error kept at 0.01, not 1e-8: its weight of 1e8 made
    # the outcome depend on the last bit of the data.
    by_root = (1.0 / np.maximum(np.sqrt(np.abs(tan)), 1e-2)).tolist()
    rise = np.linspace(0.3, 8.0, 60)
    bump = np.linspace(0.0, 10.0, 60)
    pulse = np.linspace(-8.0, 8.0, 80)
    ramp = np.linspace(-5.0, 5.0, 60)
    right = [5.0, -3.0, 1.5]
    return [
        _case(
            "314-gauss",
            bell,
            peak,
            gauss,
            [1.0, -3.0, 14.0],
            right,
            target=1e-10,
            weights=poisson,
        ),
        _case(
            "314-tan",
            "d*tan(a*(1 - x/16) + b*(x/16))",
            at,
            tan,
            [0.6, -0.6, 20.0],
            [0.15, -0.25, 140.0],
            target=1e-10,
            weights=by_root,
            names=["a", "b", "d"],
        ),
        _case(
            "314-hill",
            "v*x^n/(k^n + x^n)",
            rise,
            10.0 * rise**2 / (2.5**2 + rise**2),
            [4.1, 11.0, 12.5],
            [10.0, 2.5, 2.0],
            names=["v", "k", "n"],
        ),
        _case(
            "314-flat-top",
            "a*exp(-((x - c)/w)^4) + b",
            bump,
            4.0 * np.exp(-(((bump - 6.0) / 1.2) ** 4)) + 1.0,
            [1.0, 1.4, 7.0, 2.1],
            None,
        ),
        _case(
            "314-sech",
            "a/cosh((x - c)/w)^2 + b",
            pulse,
            3.0 / np.cosh((pulse + 2.0) / 1.2) ** 2 + 0.5,
            [12.9, -9.4, 5.7, 0.4],
            None,
        ),
        _case(
            "314-tanh",
            "a*tanh(k*(x - c)) + b",
            ramp,
            2.0 * np.tanh(3.0 * (ramp - 1.0)) + 1.0,
            [7.7, 10.7, 4.0, 0.3],
            None,
        ),
        _case(
            "314-right",
            bell,
            peak,
            gauss,
            [5.1, -2.9, 1.6],
            right,
            target=1e-10,
            weights=poisson,
            converges=True,
        ),
    ]


def _cancels() -> list[dict]:
    """Issue 368: parts of the model cancel at a huge parameter, and the fit reports a loss of 0
    for a wrong answer. The gate reads the reported loss, so only known parameters show it."""
    u = np.linspace(-1.5, 2.0, 20)
    w = np.cos(1.7 * np.arange(20))
    x = np.array([u, w])
    one = "(u/(1+w^2)-a/(1+w^2))*(c+exp(a))"
    two = "(w/(1+u^2)-a/(1+u^2))*(c+exp(a))"

    def row(name, expr, y, p0):
        return _case(name, expr, x, y, p0, [-1.6, 1.7], variables=["u", "w"])

    def value(p, q):
        return (p / (1 + q**2) + 1.6 / (1 + q**2)) * (1.7 + np.exp(-1.6))

    return [
        row("368-first", one, value(u, w), [1.0, 1.0]),
        row("368-second", two, value(w, u), [1.0, 1.0]),
        row("368-right", one, value(u, w), [-1.5, 1.8]),
    ]


def _at_zero() -> list[dict]:
    """Issue 331: a square root fit stops with a parameter at 0, where the loss is lower just to
    either side, and ends "converged" or "stalled" at a wrong answer."""
    x = np.linspace(-4.0, 6.0, 73)
    positive = np.linspace(0.2, 12.0, 57)
    slope = 0.7 * (x - 1.2)
    ripple = 2.0 * np.abs(x) + 0.5 - 0.05 * np.cos(7.0 * x) * (np.abs(x) < 1.0)
    return [
        _case(
            "331-zero-asym",
            "m*(x-c)+n*sqrt((x-c)^2+d*d)+k",
            x,
            slope + 1.1 * np.sqrt((x - 1.2) ** 2 + 0.4**2) - 1.0,
            [0.0] * 5,
            None,
            names=["m", "c", "n", "d", "k"],
        ),
        _case(
            "331-zero-gain",
            "a*x/sqrt(1+(x/f)^2)+c",
            x,
            1.4 * x / np.sqrt(1.0 + (x / 2.2) ** 2) + 0.3,
            [0.0] * 3,
            None,
            names=["a", "f", "c"],
        ),
        _case(
            "331-zero-signed",
            "a*(x-c)/sqrt(abs(x-c)+w*w)+b",
            x,
            2.5 * (x - 0.8) / np.sqrt(np.abs(x - 0.8) + 0.3**2) + 1.0,
            [0.0] * 4,
            None,
            names=["a", "c", "w", "b"],
        ),
        _case(
            "331-zero-freq",
            "a*sqrt((w*w-x*x)^2+(g*x)^2)",
            positive,
            0.3 * np.sqrt((3.0**2 - positive**2) ** 2 + (0.9 * positive) ** 2),
            [3.0, 0.9, 0.0],
            None,
            names=["a", "w", "g"],
        ),
        # A right fit of noisy data whose w is 0.
        _case(
            "331-zero-right",
            "a*sqrt(x*x+w*w)+b",
            x,
            ripple,
            [1.0, 0.0, 0.0],
            None,
            target=0.000254,  # the minimum is 0.00025366
            converges=True,
            names=["a", "w", "b"],
        ),
    ]


def _bends() -> list[dict]:
    """Issue 331: a fit of a square root model stops where a bend meets the data, with a lower
    loss right beside it, and ends "converged" at a wrong answer."""
    x = np.linspace(0.0, 5.0, 51)
    wide = np.linspace(-4.0, 6.0, 73)
    model = "a*sqrt(max(x - c, 0)) + b"

    def onset(name, a, c, b, p0):
        y = a * np.sqrt(np.maximum(x - c, 0.0)) + b
        return _case(name, model, x, y, p0, None, names=["a", "c", "b"])

    def cusps(name, p0):
        y = 1.5 * np.sqrt(np.abs(wide + 1.3)) + 2.0 * np.sqrt(np.abs(wide - 2.4)) + 0.2
        expr = "a*sqrt(abs(x-u))+b*sqrt(abs(x-v))+c"
        return _case(name, expr, wide, y, p0, None, names=["a", "u", "b", "v", "c"])

    ripple = 3.0 * np.sqrt(np.maximum(x - 2.05, 0.0)) + 0.7 + 0.02 * np.sin(37.0 * x)
    return [
        onset("331-onset", 3.0, 2.05, 0.7, [4.43, 0.68, 0.91]),
        onset("331-onset-low", 3.0, 2.05, 0.7, [3.9, 0.24, 0.82]),
        onset("331-onset-late", 2.0, 3.27, 0.4, [0.85, 0.86, 0.2]),
        cusps("331-cusps", [2.67, -1.24, 2.68, 2.24, 0.16]),
        cusps("331-cusps-low", [1.27, -1.65, 3.04, 2.15, 0.12]),
        # A right fit of noisy data, which must still say converged.
        _case(
            "331-onset-right",
            model,
            x,
            ripple,
            [3.0, 1.83, 0.7],
            None,
            target=0.000197,  # the minimum is 0.00019682
            converges=True,
            names=["a", "c", "b"],
        ),
    ]


# Issue 414: each noisy sample's least-squares optimum, which a fit that stops early misses.
NOISY_TOL = 1.5e-6
NOISY = {
    "multi/gaussian/0.1/n512": [
        1.2933607696005027,
        0.9126110939305507,
        0.6879294348191014,
        0.3432672258808495,
    ],
    "sigmoid/uniform/0.1/n512": [
        0.878007441115458,
        1.2353806528735076,
        1.3759676395241454,
        1.2778408333296931,
    ],
    "logarithmic/multiplicative/0.1/n128": [
        0.5326499768856268,
        2.0089599717787077,
        0.8242987909379181,
    ],
    "multi/laplace/0.1/n512": [
        1.2966017599650321,
        0.9229863147312918,
        1.5471167132720918,
        0.14699517831428074,
    ],
    "biexponential/gaussian/0.1/n512": [
        1.1809826013622255,
        1.6859830729477174,
        1.8093674483534592,
        0.38097883612791056,
    ],
    "damped/gaussian/0.01/n128": [
        1.492340696537787,
        0.9740661255679378,
        0.4650086680990768,
        1.0029651731181817,
    ],
    "power/uniform/0.1/n512": [1.13064118027501, 0.5492560269591449, 1.2260416154185347],
}


def _noisy() -> list[dict]:
    """Issue 414: fits of noisy data that end a step short of the optimum."""
    audit = {case.id: case for case in _suite("noise_audit", BUDGET_MS)}
    found = []
    for name, optimum in NOISY.items():
        case = asdict(audit[f"noise_audit/{name}/0/near"])
        case.update(id=f"bug/414-{name}", truth=optimum, param_tol=NOISY_TOL)
        found.append(case)
    return found


def cases() -> list[dict]:
    """The bug cases, noise-free but for 414's, checked against ``SHA256``."""
    t = np.linspace(0.0, 10.0, 50)
    seconds = 1.7e9 + 60.0 * np.arange(100)
    angle = np.linspace(-4.0, 4.0, 81)
    kink = 1.0 + t
    roots = np.linspace(0.0, 5.0, 51)
    vee = np.abs(kink - 4.3) + 2.0
    positions = np.linspace(0.0, 5.0, 50)
    step = 2.0 * (positions > JUMP) + 1.0
    sign = 2.0 * np.sign(positions - JUMP) + 1.0
    # A right fit that is not exact: the loss is the least-squares minimum over a*|b| and c.
    ripple = 3.0 * np.sqrt(roots) + 0.7 + 0.05 * np.sin(7.0 * roots)
    best = 0.0012104  # that minimum is 0.00121038
    rows = [
        _case(
            "327-timestamps",
            "a*x + b",
            seconds,
            0.002 * seconds - 3.4e6,
            [1.0, 1.0],
            [0.002, -3.4e6],
        ),
        _case(
            "328-sqrt-threshold",
            "a*sqrt(max(x - c, 0)) + b",
            t,
            2.0 * np.sqrt(np.maximum(t - 3.05, 0.0)) + 0.1,
            [1.0, 1.0, 1.0],
            [2.0, 3.05, 0.1],
        ),
        _case(
            "328-sqrt-at-zero", "sqrt(b*x) + c", t, np.sqrt(1.5 * t) + 0.7, [1.0, 1.0], [1.5, 0.7]
        ),
        _case(
            "329-tiny-y",
            "a*exp(-b*x) + c",
            t,
            2e-15 * np.exp(-0.7 * t) + 3e-16,
            [1e-15, 0.3, 0.0],
            [2e-15, 0.7, 3e-16],
            target=1e-40,
        ),
        _case(
            "330-step",
            "a*step(x - c) + b",
            t,
            2.0 * (t > 4.05) + 1.0,
            [1.0, 4.05, 0.0],
            [2.0, 4.05, 1.0],
        ),
        _case(
            "330-sign",
            "a*sign(x - c) + b",
            t,
            2.0 * np.sign(t - 4.05) + 1.0,
            [1.0, 4.05, 0.0],
            [2.0, 4.05, 1.0],
        ),
        _case(
            "330-wrap",
            "wrap(c*x)",
            angle,
            (2.3 * angle + np.pi) % (2 * np.pi) - np.pi,
            [2.25],
            [2.3],
        ),
        # Any a and b with a*|b| = 3 fit exactly, so there are no parameters to compare.
        _case(
            "331-sqrt",
            "a*sqrt(b*b*x) + c",
            roots,
            3.0 * np.sqrt(roots) + 0.7,
            [1.0, 0.0, 0.0],
            None,
        ),
        _case(
            "331-stuck",
            "a*abs(x - b) + c",
            kink,
            vee,
            [1.1, -1.5, 5.9],
            [1.0, 4.3, 2.0],
            stuck=True,
        ),
        _case(
            "331-right",
            "a*abs(x - b) + c",
            kink,
            vee,
            [1.0, 4.3, 2.0],
            [1.0, 4.3, 2.0],
            converges=True,
        ),
        # The same fit as 331-sqrt, also passed by saying that it is stuck.
        _case(
            "331-flat",
            "a*sqrt(b*b*x) + c",
            roots,
            3.0 * np.sqrt(roots) + 0.7,
            [1.0, 0.0, 0.0],
            None,
            stuck=True,
        ),
        _case(
            "331-ripple",
            "a*sqrt(b*b*x) + c",
            roots,
            ripple,
            [1.0, 1.0, 0.0],
            None,
            target=best,
            converges=True,
        ),
        # A right, inexact fit whose b is exactly 0: that alone does not make it stuck.
        _case(
            "331-zero",
            "a*sqrt(x*x + b*b) + c",
            roots,
            3.0 * roots + 0.7 + 0.05 * np.sin(7.0 * roots),
            [1.0, 0.0, 0.0],
            None,
            target=0.0012129,  # the minimum is 0.0012128
            converges=True,
        ),
        # The issue's start a=1, b=0, c=1, in order of appearance (a, c, b).
        _case(
            "351-step",
            "a*step(x - c) + b",
            positions,
            step,
            [1.0, 1.0, 0.0],
            [2.0, JUMP, 1.0],
            param_tol=STEP_TOL,
        ),
        _case(
            "351-sign",
            "a*sign(x - c) + b",
            positions,
            sign,
            [1.0, 1.0, 0.0],
            [2.0, JUMP, 1.0],
            param_tol=STEP_TOL,
        ),
        _case(
            "351-right",
            "a*step(x - c) + b",
            positions,
            step,
            [1.0, JUMP, 0.0],
            [2.0, JUMP, 1.0],
            param_tol=STEP_TOL,
        ),
    ]
    rows += _leaps()
    rows += _cancels()
    rows += _absorbed()
    rows += _at_zero()
    rows += _bends()
    rows += _noisy()
    if canonical(rows) != SHA256:
        raise ValueError("the bug cases changed: re-pin SHA256")
    return rows
