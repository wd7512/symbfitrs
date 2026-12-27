"""
Implements a controller for symbfitrs (https://github.com/wd7512/symbfitrs).

symbfitrs compiles a symbolic expression, so only problems whose model is
available as a formula can be run: NIST equations, and the Mantid-format
components written out below. Every other
problem raises IncompatibleProblemError in setup.
"""

import re

import numpy as np
from fitbenchmarking.controllers.base_controller import Controller
from fitbenchmarking.utils.exceptions import IncompatibleProblemError

import symbfitrs

# Mantid fit functions (from the Mantid documentation), as formulas.
MANTID = {
    "FlatBackground": "{A0}",
    "LinearBackground": "{A0} + {A1}*x",
    "Gaussian": "{Height}*exp(-(x - {PeakCentre})^2 / (2*{Sigma}^2))",
    "GausDecay": "{A}*exp(-({Sigma}*x)^2)",
    "GausOsc": "{A}*exp(-({Sigma}*x)^2 / 2)*cos(2*pi*{Frequency}*x + {Phi})",
    "ExpDecayOsc": "{A}*exp(-{Lambda}*x)*cos(2*pi*{Frequency}*x + {Phi})",
    "StretchExpMuon": "{A}*exp(-({Lambda}*x)^{Beta})",
    "BackToBackExponential": (
        "{I}*{A}*{B}*(exp({A}*({A}*{S}^2 + 2*x - 2*{X0})/2)"
        "*erfc(sqrt(2)*({A}*{S}^2 + x - {X0})/(2*{S}))"
        " + exp({B}*({B}*{S}^2 + 2*{X0} - 2*x)/2)"
        "*erfc(sqrt(2)*({B}*{S}^2 + {X0} - x)/(2*{S}))) / (2*({A} + {B}))"
    ),
}

# "default" is the library's out-of-the-box 5 ms budget; "converge" lets the
# solver run until its own stopping rule fires (10 s safety cap).
BUDGET_MS = {"symbfitrs-default": 5.0, "symbfitrs-converge": 10000.0}


class SymbfitrsController(Controller):
    """
    Controller for the symbfitrs fitting software
    """

    controller_name = "symbfitrs"

    algorithm_check = {
        "all": list(BUDGET_MS),
        "ls": list(BUDGET_MS),
        "deriv_free": [],
        "general": [],
        "simplex": [],
        "trust_region": list(BUDGET_MS),
        "levenberg-marquardt": list(BUDGET_MS),
        "gauss_newton": [],
        "bfgs": [],
        "conjugate_gradient": [],
        "steepest_descent": [],
        "global_optimization": [],
        "MCMC": [],
    }

    support_for_bounds = True

    def __init__(self, cost_func):
        super().__init__(cost_func)
        self._model = None
        self._result = None

    def _expression(self):
        problem = self.problem
        if problem.multifit:
            raise IncompatibleProblemError("symbfitrs: multifit not handled")
        names = list(self.par_names)
        if problem.format == "nist":
            return problem.equation, names
        if problem.format in ("mantid", "mantiddev"):
            return _mantid_expression(problem, names)
        raise IncompatibleProblemError(
            f"symbfitrs needs a formula; {problem.format} gives a black box"
        )

    def setup(self):
        try:
            expr, names = self._expression()
            self._model = symbfitrs.compile(expr, ["x"], names)
            self._formula = expr, names
        except IncompatibleProblemError:
            raise
        except Exception as e:
            raise IncompatibleProblemError(f"symbfitrs: {e}") from e

        # The formula must reproduce FitBenchmarking's own model, otherwise
        # the comparison would be on a different problem.
        p0 = np.asarray(self.initial_params, float)
        x = np.asarray(self.data_x, float)
        ours = self._model.predict(x, p0)
        theirs = np.asarray(self.problem.eval_model(p0, x=x), float)
        if not np.allclose(ours, theirs, rtol=1e-6, atol=1e-8, equal_nan=True):
            raise IncompatibleProblemError("symbfitrs: translated formula disagrees with the model")

        self._bounds = None
        if self.value_ranges is not None:
            self._bounds = {
                n: r
                for n, r in zip(self.par_names, self.value_ranges, strict=False)
                if r is not None
            }

    def fit(self):
        weights = None
        if type(self.cost_func).__name__ == "WeightedNLLSCostFunc":
            weights = 1.0 / np.asarray(self.data_e, float)
        # Compiled here, not in setup, so that every timed run pays for it.
        expr, names = self._formula
        self._result = symbfitrs.compile(expr, ["x"], names).fit(
            np.asarray(self.data_x, float),
            np.asarray(self.data_y, float),
            p0=self.initial_params,
            weights=weights,
            bounds=self._bounds,
            budget_ms=BUDGET_MS[self.minimizer],
        )

    def cleanup(self):
        r = self._result
        if not np.isfinite(r.loss):
            self.flag = 3
        elif r.status == "converged":
            self.flag = 0
        elif r.status in ("deadline", "max_iterations"):
            self.flag = 1
        else:  # stalled: a finite best-so-far answer
            self.flag = 2
        self.final_params = np.asarray(r.params)


def _mantid_expression(problem, names):
    """The sum of a Mantid function's components, with parameters p0, p1, ..."""
    func = problem.additional_info.get("mantid_equation")
    if func is None:
        raise IncompatibleProblemError("symbfitrs: no function string")
    if "ties=" in func or "constraints=" in func:
        raise IncompatibleProblemError("symbfitrs: ties and constraints not handled")
    components = [c for c in func.split(";") if c.strip()]
    used = set()
    terms = [
        _term(c, f"f{i}." if len(components) > 1 else "", names, used)
        for i, c in enumerate(components)
    ]
    if len(used) != len(names):
        raise IncompatibleProblemError("symbfitrs: parameter names differ")
    return " + ".join(f"({t})" for t in terms), [f"p{i}" for i in range(len(names))]


def _term(component, prefix, names, used):
    """One component as a formula, naming its parameter `prefix + name` as p<index>."""
    kind = re.search(r"name\s*=\s*(\w+)", component)[1]

    def parameter(name):
        index = names.index(prefix + name)
        used.add(index)
        return f"p{index}"

    if kind == "UserFunction":
        formula, rest = re.search(r"Formula\s*=([^,]+),(.*)", component).groups()
        own = {a.split("=")[0].strip() for a in rest.split(",") if "=" in a}
        return re.sub(r"[A-Za-z_]\w*", lambda m: parameter(m[0]) if m[0] in own else m[0], formula)
    if kind in MANTID:
        return re.sub(r"\{(\w+)\}", lambda m: parameter(m[1]), MANTID[kind])
    raise IncompatibleProblemError(f"symbfitrs: function {kind} has no formula")
