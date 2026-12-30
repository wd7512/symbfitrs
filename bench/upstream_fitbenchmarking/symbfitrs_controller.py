"""
Implements a controller for the symbfitrs fitting software
https://github.com/wd7512/symbfitrs

symbfitrs compiles a model from a formula, so it can only run problems whose
model is available as one: NIST equations, and Mantid function strings built
from the functions in ``MANTID_FORMULAS`` or from ``UserFunction``. Other
problems raise IncompatibleProblemError.
"""

import re

import numpy as np
import symbfitrs

from fitbenchmarking.controllers.base_controller import Controller
from fitbenchmarking.cost_func.nlls_cost_func import NLLSCostFunc
from fitbenchmarking.cost_func.weighted_nlls_cost_func import (
    WeightedNLLSCostFunc,
)
from fitbenchmarking.utils.exceptions import IncompatibleProblemError

#: Mantid fit functions (as defined in the Mantid documentation) as formulas
MANTID_FORMULAS = {
    "FlatBackground": "{A0}",
    "LinearBackground": "{A0} + {A1}*x",
    "Gaussian": "{Height}*exp(-(x - {PeakCentre})^2 / (2*{Sigma}^2))",
    "GausDecay": "{A}*exp(-({Sigma}*x)^2)",
    "GausOsc": ("{A}*exp(-({Sigma}*x)^2 / 2)*cos(2*pi*{Frequency}*x + {Phi})"),
    "ExpDecayOsc": "{A}*exp(-{Lambda}*x)*cos(2*pi*{Frequency}*x + {Phi})",
    "StretchExpMuon": "{A}*exp(-({Lambda}*x)^{Beta})",
    "BackToBackExponential": (
        "{I}*{A}*{B}*(exp({A}*({A}*{S}^2 + 2*x - 2*{X0})/2)"
        "*erfc(sqrt(2)*({A}*{S}^2 + x - {X0})/(2*{S}))"
        " + exp({B}*({B}*{S}^2 + 2*{X0} - 2*x)/2)"
        "*erfc(sqrt(2)*({B}*{S}^2 + {X0} - x)/(2*{S}))) / (2*({A} + {B}))"
    ),
}

#: Time budget in milliseconds of each minimizer. symbfitrs-default is the
#: library's own default; symbfitrs-converge runs until the solver stops by
#: itself, with a 10 second safety limit.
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
        """
        Initialises variables used for temporary storage.

        :param cost_func: Cost function object selected from options.
        :type cost_func: subclass of
                :class:`~fitbenchmarking.cost_func.base_cost_func.CostFunc`
        """
        super().__init__(cost_func)
        self._formula = None
        self._weights = None
        self._bounds = None
        self._result = None
        self._status = None

    def setup(self):
        """
        Setup problem ready to be run with symbfitrs
        """
        if type(self.cost_func) not in (NLLSCostFunc, WeightedNLLSCostFunc):
            raise IncompatibleProblemError(
                "symbfitrs only supports the nlls and weighted_nlls cost "
                "functions"
            )
        if self.problem.multifit:
            raise IncompatibleProblemError("symbfitrs: multifit not supported")

        expr, names = self._expression()
        x = np.asarray(self.data_x, float)
        p0 = np.asarray(self.initial_params, float)
        try:
            ours = symbfitrs.compile(expr, ["x"], names).predict(x, p0)
        except Exception as e:
            raise IncompatibleProblemError(f"symbfitrs: {e}") from e

        # The formula must reproduce FitBenchmarking's own model, otherwise
        # a different problem would be fitted.
        theirs = np.asarray(self.problem.eval_model(p0, x=x), float)
        if not np.allclose(ours, theirs, rtol=1e-6, atol=1e-8, equal_nan=True):
            raise IncompatibleProblemError(
                "symbfitrs: the formula disagrees with the problem's model"
            )
        self._formula = expr, names

        self._weights = None
        if isinstance(self.cost_func, WeightedNLLSCostFunc):
            self._weights = 1.0 / np.asarray(self.data_e, float)

        self._bounds = None
        if self.value_ranges is not None:
            self._bounds = {
                name: bound
                for name, bound in zip(names, self.value_ranges)
                if bound is not None
            }

    def _expression(self):
        """
        The problem's model as a formula in ``x``.

        :return: The formula and its parameter names, in the order of
                 ``self.par_names``
        :rtype: tuple(str, list[str])
        """
        if self.problem.format == "nist":
            return self.problem.equation, list(self.par_names)
        function = self.problem.additional_info.get("function_string")
        if function is None:
            raise IncompatibleProblemError(
                f"symbfitrs needs a formula, which {self.problem.format} "
                "problems do not provide"
            )
        # Multistart problems hold one string per set of starting values
        if isinstance(function, list):
            function = function[0]
        return _mantid_formula(function, list(self.par_names))

    def fit(self):
        """
        Run problem with symbfitrs
        """
        # Compiled here rather than in setup so that compile time is part of
        # the timed run
        expr, names = self._formula
        model = symbfitrs.compile(expr, ["x"], names)
        self._result = model.fit(
            np.asarray(self.data_x, float),
            np.asarray(self.data_y, float),
            p0=self.initial_params,
            weights=self._weights,
            bounds=self._bounds,
            budget_ms=BUDGET_MS[self.minimizer],
        )
        self._status = self._result.status

    def cleanup(self):
        """
        Convert the result to a numpy array and populate the variables results
        will be read from
        """
        if self._status == "converged":
            self.flag = 0
        elif self._status in ("deadline", "max_iterations"):
            self.flag = 1
        elif np.isfinite(self._result.loss):
            # stalled: a finite best-so-far answer
            self.flag = 2
        else:
            self.flag = 3

        self.final_params = np.asarray(self._result.params)


def _mantid_formula(function, names):
    """
    The sum of a Mantid function string's components as a formula.

    :param function: The Mantid function definition
    :type function: str
    :param names: The parameter names used by FitBenchmarking
    :type names: list[str]

    :return: The formula and its parameter names, p0, p1, ..., which follow
             the order of ``names``
    :rtype: tuple(str, list[str])
    """
    if "ties=" in function or "constraints=" in function:
        raise IncompatibleProblemError(
            "symbfitrs: Mantid ties and constraints are not supported"
        )
    components = [c for c in function.split(";") if c.strip()]
    used = set()
    terms = [
        _mantid_term(
            component,
            f"f{i}." if len(components) > 1 else "",
            names,
            used,
        )
        for i, component in enumerate(components)
    ]
    if len(used) != len(names):
        raise IncompatibleProblemError(
            "symbfitrs: the parameters of the Mantid function do not match"
        )
    formula = " + ".join(f"({term})" for term in terms)
    return formula, [f"p{i}" for i in range(len(names))]


def _mantid_term(component, prefix, names, used):
    """
    One component of a Mantid function as a formula.

    :param component: The definition of the component
    :type component: str
    :param prefix: Prefix of the component's parameters in ``names``
    :type prefix: str
    :param names: The parameter names used by FitBenchmarking
    :type names: list[str]
    :param used: The indices of the parameters found so far, updated in place
    :type used: set[int]

    :return: The formula
    :rtype: str
    """
    kind = re.search(r"name\s*=\s*(\w+)", component)[1]

    def parameter(name):
        if prefix + name not in names:
            raise IncompatibleProblemError(
                f"symbfitrs: parameter {prefix + name} is not being fitted"
            )
        index = names.index(prefix + name)
        used.add(index)
        return f"p{index}"

    if kind == "UserFunction":
        formula, rest = re.search(
            r"Formula\s*=([^,]+),(.*)", component
        ).groups()
        own = {a.split("=")[0].strip() for a in rest.split(",") if "=" in a}
        return re.sub(
            r"[A-Za-z_]\w*",
            lambda m: parameter(m[0]) if m[0] in own else m[0],
            formula,
        )
    if kind in MANTID_FORMULAS:
        return re.sub(
            r"\{(\w+)\}",
            lambda m: parameter(m[1]),
            MANTID_FORMULAS[kind],
        )
    raise IncompatibleProblemError(
        f"symbfitrs: no formula for the Mantid function {kind}"
    )
