"""Models from expression strings, e.g. ``"b1 * (1 - exp(-b2 * x))"``.

SymPy parses the expression once, differentiates it symbolically and lambdifies
value and Jacobian to NumPy (with common-subexpression elimination). Compiled
kernels are cached per (expression, parameters, variables), so 1,000 curves sharing
one equation compile it once. Conditionally linear parameters are detected
automatically (all mixed second derivatives among them vanish) for VarPro.

Only parse expressions you trust: SymPy's parser evaluates Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from .base import Model


@dataclass(frozen=True)
class Compiled:
    expr: sp.Expr
    f: object
    jac: object
    linear: tuple[str, ...]


def _detect_linear(expr: sp.Expr, params: list[sp.Symbol]) -> list[sp.Symbol]:
    chosen: list[sp.Symbol] = []
    for p in params:
        cand = [*chosen, p]
        if all(sp.simplify(sp.diff(expr, p, q)) == 0 for q in cand):
            chosen.append(p)
    return chosen


@lru_cache(maxsize=256)
def compile_expression(expr: str, params: tuple[str, ...], variables: tuple[str, ...]) -> Compiled:
    psyms = [sp.Symbol(n, real=True) for n in params]
    vsyms = [sp.Symbol(n, real=True) for n in variables]
    local = {s.name: s for s in [*psyms, *vsyms]}
    e = parse_expr(expr, local_dict=local)
    unknown = {s.name for s in e.free_symbols} - set(local)
    if unknown:
        raise ValueError(f"expression {expr!r} uses undeclared symbols {sorted(unknown)}")
    args = [*vsyms, *psyms]
    f = sp.lambdify(args, e, modules="numpy", cse=True)
    jac = sp.lambdify(args, [sp.diff(e, s) for s in psyms], modules="numpy", cse=True)
    linear = tuple(s.name for s in _detect_linear(e, psyms))
    return Compiled(e, f, jac, linear)


class SymbolicModel(Model):
    def __init__(
        self,
        name: str,
        expr: str,
        params: list[str],
        variables: list[str],
        x: np.ndarray,
        linear: list[str] | None = None,
    ):
        x = np.asarray(x, dtype=float)
        x2 = x.reshape(len(x), -1)
        if x2.shape[1] != len(variables):
            raise ValueError(
                f"{name}: {len(variables)} variables {variables} but x has {x2.shape[1]} columns"
            )
        self.compiled = compile_expression(expr, tuple(params), tuple(variables))
        lin = self.compiled.linear if linear is None else linear
        if bad := set(lin) - set(params):
            raise ValueError(f"{name}: linear params {sorted(bad)} not in params")
        super().__init__(name, x2, params, linear_idx=[params.index(n) for n in lin])
        self.expr = expr
        self._cols = [x2[:, j] for j in range(x2.shape[1])]

    def predict(self, theta):
        return np.broadcast_to(self.compiled.f(*self._cols, *theta), (self.m,)).astype(
            float, copy=False
        )

    def jacobian(self, theta):
        cols = self.compiled.jac(*self._cols, *theta)
        return np.column_stack([np.broadcast_to(c, (self.m,)) for c in cols]).astype(
            float, copy=False
        )

    def describe(self) -> str:
        return f"{super().describe()}  f = {self.compiled.expr}"
