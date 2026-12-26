"""Gate cases for solver bugs: a wrong or unfinished fit (issues 327-330, 351 and 368) or a
wrong status (331). The guards check that a right start still ends right, and for 331 that a
right answer still says converged.

All but the guards start unsolved and count towards S once fixed, so bringing a bug back
lowers S. They are judged on quality only, never timed, and stay outside ``PANEL_SHA256``:
adding one must not reopen a build the ledger has failed. They have known parameters where
these are unique, so a wrong answer cannot pass whatever loss or status the build reports.

Crashes (332) would end the whole gate run, so that bug belongs in ordinary tests.
"""

from dataclasses import asdict

import numpy as np

from .workload import Case, canonical

SHA256 = "04e0bfd64c5f816355d7bb5b6960ba5b945a2e3ea25d1277fbfa3efa4c2e5c38"
BUDGET_MS = 25.0
# The jump sits midway between two points, not at the median of x as in issue 351, where a
# restart from the median would solve it. The loss pins the gap; this relative tolerance on
# the position (+/- 0.055) covers it.
JUMP = 1.37755
STEP_TOL = 0.04


def _case(name, expr, x, y, p0, truth, target=1e-12, **extra):
    case = Case(f"bug/{name}", expr, x.tolist(), y.tolist(), p0, target, BUDGET_MS, truth=truth)
    return asdict(case) | extra


def _cancels() -> list[dict]:
    """Issue 368: parts of the model cancel at a huge parameter, and the fit reports a loss of 0
    for a wrong answer. The gate reads the reported loss, so only known parameters show it."""
    u = np.linspace(-1.5, 2.0, 20)
    w = np.cos(1.7 * np.arange(20))
    x = np.array([u, w])
    one, two = "(w/(1+a^2)+(b+a))*a", "(w/(1+u^2)-a/(1+u^2))*(c+exp(a))"

    def row(name, expr, y, truth, p0):
        return _case(name, expr, x, y, p0, truth, variables=["u", "w"])

    def first(a, b):
        return (w / (1 + a**2) + (b + a)) * a

    def second(a, c):
        return (w / (1 + u**2) - a / (1 + u**2)) * (c + np.exp(a))

    return [
        row("368-sum", one, first(-1.5, 1.9), [-1.5, 1.9], [1.0, 1.0]),
        row("368-product", two, second(-1.6, 1.7), [-1.6, 1.7], [1.0, 1.0]),
        row("368-right", one, first(-1.5, 1.9), [-1.5, 1.9], [-1.4, 2.0]),
    ]


def cases() -> list[dict]:
    """The bug cases, noise-free, checked against ``SHA256``."""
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
    rows += _cancels()
    if canonical(rows) != SHA256:
        raise ValueError("the bug cases changed: re-pin SHA256")
    return rows
