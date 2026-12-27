"""
Implements a controller for symbfitrs (https://github.com/wd7512/symbfitrs).

symbfitrs compiles a symbolic expression, so only problems whose model is
available as a formula can be run: NIST equations, and the Mantid-format
components that symbfitrs' own benchmark translates to SymPy. Every other
problem raises IncompatibleProblemError in setup.
"""

import os
import time

import numpy as np
from fitbenchmarking.controllers.base_controller import Controller
from fitbenchmarking.utils.exceptions import IncompatibleProblemError

import symbfitrs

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
                n: r for n, r in zip(self.par_names, self.value_ranges, strict=False) if r is not None
            }

    def fit(self):
        weights = None
        if type(self.cost_func).__name__ == "WeightedNLLSCostFunc":
            weights = 1.0 / np.asarray(self.data_e, float)
        # Compiled here, not in setup, so that every timed run pays for it.
        expr, names = self._formula
        start = time.perf_counter()
        model = symbfitrs.compile(expr, ["x"], names)
        self._compile_s = time.perf_counter() - start
        self._result = model.fit(
            np.asarray(self.data_x, float),
            np.asarray(self.data_y, float),
            p0=self.initial_params,
            weights=weights,
            bounds=self._bounds,
            budget_ms=BUDGET_MS[self.minimizer],
        )

    def cleanup(self):
        r = self._result
        if os.environ.get("COMPILE_LOG"):
            with open(os.environ["COMPILE_LOG"], "a") as log:
                print(self.problem.name, self.parameter_set, self.minimizer, self._compile_s, sep="\t", file=log)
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
    """Rebuild the SymPy form of a Mantid-format function and print it."""
    import sympy as sp

    from bench.models.symbolic import expwerfc
    from bench.suites.fitbenchmarking import X, parse_function

    func = problem.additional_info.get("mantid_equation")
    if func is None:
        raise IncompatibleProblemError("symbfitrs: no function string")
    expr, params, _, _ = parse_function(func)
    by_name = {}
    for s in params:
        prefix, short = (
            s.name.split("_", 1) if s.name.startswith("f") and "_" in s.name else ("", s.name)
        )
        by_name[f"{prefix}.{short}"] = s
        by_name.setdefault(short, s)
    missing = [n for n in names if n not in by_name]
    if missing or len(names) != len(params):
        raise IncompatibleProblemError(f"symbfitrs: parameter names differ {missing}")
    safe = [sp.Symbol(f"p{i}") for i in range(len(names))]
    expr = expr.subs({by_name[n]: p for n, p in zip(names, safe, strict=False)}, simultaneous=True)
    expr = expr.subs(X, sp.Symbol("x"))
    expr = expr.replace(expwerfc, lambda a, b: sp.exp(a) * sp.erfc(b))
    return str(expr).replace("Abs(", "abs("), [s.name for s in safe]
