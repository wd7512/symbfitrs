"""C kernels for the native rivals, generated from a model expression without symbfitrs.

SymPy differentiates the expression, common subexpressions are shared between the residual and
its Jacobian, and gcc compiles the result with vectorised maths. Subexpressions that depend only
on the data are filled into a table once per fit when the table is small enough, as a careful
hand-written functor would do.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CRATE = Path(__file__).resolve().parents[1] / "native"
SOLVER_IDS = {"ceres_rs_tight": 0, "ceres_rs_chol": 1, "minpack_rs": 2}
CFLAGS = ["-O3", "-march=native", "-ffast-math", "-fPIC"]
TABLE_BYTES = 4 * 1024**3  # above this, data-only terms are recomputed on every evaluation
HISTORY = 4096
_D = ct.POINTER(ct.c_double)

_TEMPLATE = """#include <math.h>
#include <string.h>
#define BLOCK 256
typedef const double *restrict in;
typedef double *restrict out;
/* glibc before 2.40 has no vector tanh, so build one from the vector exp. */
static inline double vtanh(double z) {{ return 1.0 - 2.0 / (exp(2.0 * z) + 1.0); }}
void prepare(long n, const double *const *x, double *T) {{
{prepare}}}
static void block_f(long n, long N, const double *const *x, in T, in th, out f) {{
{f}}}
static void block_fj(long n, long N, const double *const *x, in T, in th, out f, out J) {{
{fj}}}
double eval(long N, const double *const *x, in T, in y, in th, out r, out jac, int layout, out g) {{
  double f[BLOCK], J[BLOCK * {p}], sse = 0;
  const double *xb[{nx}];
  if (g) memset(g, 0, {p} * sizeof(double));
  for (long s = 0; s < N; s += BLOCK) {{
    long n = N - s < BLOCK ? N - s : BLOCK;
    for (int k = 0; k < {nx}; k++) xb[k] = x[k] + s;
    const double *Tb = T ? T + s : T;
    if (layout || g) block_fj(n, N, xb, Tb, th, f, J); else block_f(n, N, xb, Tb, th, f);
    for (long i = 0; i < n; i++) f[i] -= y[s + i];
    for (long i = 0; i < n; i++) sse += f[i] * f[i];
    if (r) memcpy(r + s, f, n * sizeof(double));
    if (layout == 1)
      for (int j = 0; j < {p}; j++) memcpy(jac + j * N + s, J + j * BLOCK, n * sizeof(double));
    if (layout == 2)
      for (long i = 0; i < n; i++)
        for (int j = 0; j < {p}; j++) jac[(s + i) * {p} + j] = J[j * BLOCK + i];
    if (g)
      for (int j = 0; j < {p}; j++) {{
        double d = 0;
        for (long i = 0; i < n; i++) d += J[j * BLOCK + i] * f[i];
        g[j] += d;
      }}
  }}
  return sse;
}}
"""


class Job(ct.Structure):
    """Mirrors ``Job`` in ``native/src/lib.rs``."""

    _fields_ = [
        ("prepare", ct.c_void_p), ("eval", ct.c_void_p), ("x", ct.c_void_p), ("y", ct.c_void_p),
        ("theta0", ct.c_void_p), ("n", ct.c_int64), ("p", ct.c_int64), ("table_len", ct.c_int64),
        ("solver", ct.c_int32), ("budget_ms", ct.c_double), ("stop_mse", ct.c_double),
        ("history", ct.c_void_p), ("history_cap", ct.c_int64), ("history_len", ct.c_int64),
        ("setup_ms", ct.c_double), ("elapsed_ms", ct.c_double),
    ]  # fmt: skip


def source(expr: str, variables, params, cache: bool = True) -> tuple[str, int]:
    """C source for the expression, and the number of data-only columns it tabulates."""
    import sympy as sp

    def c(e):
        return re.sub(r"\btanh\(", "vtanh(", sp.ccode(e))

    xs = [sp.Symbol(v, real=True) for v in variables]
    ths = [sp.Symbol(v, real=True) for v in params]
    # The model's own names win: two Shapes models have a parameter called `e`.
    names = {"pi": sp.pi, "e": sp.E} | {s.name: s for s in (*xs, *ths)}
    f = sp.parse_expr(expr, local_dict=names)
    code = {s: sp.Symbol(f"x[{i}][i]") for i, s in enumerate(xs)}
    code |= {s: sp.Symbol(f"th[{i}]") for i, s in enumerate(ths)}
    table: dict = {}

    def body(outputs, targets):
        temps, reduced = sp.cse(outputs, symbols=sp.numbered_symbols("w"), order="none")
        data, fixed, defs = set(xs), set(ths), dict(temps)
        head, loop, static, tabulated = [], [], {}, {}
        for s, e in temps:
            free = e.free_symbols
            if free and free <= data:
                data.add(s)
                static[s] = e
            elif free <= fixed:
                fixed.add(s)
                head.append((s, e))
            else:
                loop.append((s, e))

        def whole(e):  # a data-only expression in terms of the variables alone
            while hit := e.free_symbols & static.keys():
                e = e.xreplace({s: defs[s] for s in hit})
            return e

        needed = [s for e in [*(e for _, e in loop), *reduced] for s in e.free_symbols]
        inline = []
        for s in dict.fromkeys(s for s in needed if s in static):
            e = whole(s)
            if cache and e.has(sp.Function, sp.exp, sp.log):
                k = table.setdefault(e, len(table))
                tabulated[s] = sp.Symbol(f"T[{k} * N + i]")
            else:
                inline.append((s, e))
        sub = code | tabulated
        line = lambda s, e: f"    const double {s} = {c(e.xreplace(sub))};\n"  # noqa: E731
        text = "".join(line(s, e)[2:] for s, e in head)
        text += "#pragma GCC ivdep\n  for (long i = 0; i < n; i++) {\n"
        text += "".join(line(s, e) for s, e in [*inline, *loop])
        for target, e in zip(targets, reduced, strict=True):
            text += f"    {target} = {c(sp.sympify(e).xreplace(sub))};\n"
        return text + "  }\n"

    value = body([f], ["f[i]"])
    both = body(
        [f, *(sp.diff(f, t) for t in ths)],
        ["f[i]", *(f"J[{j} * BLOCK + i]" for j in range(len(ths)))],
    )
    fill = "".join(
        f"  for (long i = 0; i < n; i++) T[{k} * n + i] = {c(e.xreplace(code))};\n"
        for e, k in table.items()
    )
    return _TEMPLATE.format(prepare=fill, f=value, fj=both, p=len(ths), nx=len(xs)), len(table)


def _build(text: str) -> ct.CDLL:
    key = hashlib.sha256(" ".join([*CFLAGS, text]).encode()).hexdigest()[:16]
    root = Path(os.environ.get("NATIVE_KERNEL_DIR") or tempfile.mkdtemp(prefix="kernel-"))
    lib = root / f"{key}.so"
    if not lib.exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f"{key}-{os.getpid()}"
        tmp.with_suffix(".c").write_text(text)
        c, obj, so = (str(tmp.with_suffix(s)) for s in (".c", ".o", ".so"))
        subprocess.run(["gcc", *CFLAGS, "-c", c, "-o", obj], check=True)
        # Linked without -ffast-math, which could switch the process to flush-to-zero.
        subprocess.run(["gcc", "-shared", obj, "-o", so, "-lmvec", "-lm"], check=True)
        os.replace(so, lib)
    return ct.CDLL(str(lib))


class Kernel:
    """The compiled residual and derivatives of one expression."""

    def __init__(self, expr: str, variables, params, cache: bool = True):
        text, self.table_len = source(expr, variables, params, cache)
        self.p = len(params)
        self._lib = _build(text)
        self._eval = self._lib.eval
        self._eval.restype = ct.c_double
        self._eval.argtypes = [ct.c_long, *[ct.c_void_p] * 6, ct.c_int, ct.c_void_p]

    def bind(self, x, y) -> Bound:
        return Bound(self, x, y)


def kernel_for(expr: str, variables, params, n: int) -> Kernel:
    """The kernel for data of ``n`` rows: tabulating data-only terms when the table fits."""
    k = Kernel(expr, variables, params)
    return k if k.table_len * n * 8 <= TABLE_BYTES else Kernel(expr, variables, params, False)


class Bound:
    """A kernel on one data set, with the calls the Python fitters need."""

    def __init__(self, kernel: Kernel, x, y):
        self.k = kernel
        self.cols = [np.ascontiguousarray(c, float) for c in np.atleast_2d(x)]
        self.y = np.ascontiguousarray(y, float)
        self.n = self.y.size
        self.x = (ct.c_void_p * len(self.cols))(*(c.ctypes.data for c in self.cols))
        self.table = None

    def prepare(self) -> Bound:
        """Fill the data-only table. The native rivals fill their own inside their clock."""
        if self.k.table_len:
            self.table = np.empty(self.k.table_len * self.n)
            self.k._lib.prepare(
                ct.c_long(self.n), self.x, ct.c_void_p(self.table.ctypes.data)
            )
        return self

    def _call(self, theta, r=None, jac=None, layout=0, g=None) -> float:
        assert self.table is not None or not self.k.table_len, "call prepare() first"
        theta = np.ascontiguousarray(theta, float)
        at = lambda a: None if a is None else a.ctypes.data  # noqa: E731
        return self.k._eval(
            self.n, self.x, at(self.table), at(self.y), at(theta), at(r), at(jac), layout, at(g)
        )

    def residual(self, theta) -> np.ndarray:
        r = np.empty(self.n)
        self._call(theta, r)
        return r

    def jacobian(self, theta) -> np.ndarray:
        j = np.empty((self.n, self.k.p), order="F")
        self._call(theta, None, j, 1)
        return j

    def value_and_gradient(self, theta) -> tuple[float, np.ndarray]:
        """Mean squared residual, and the gradient of half of it, without forming a Jacobian."""
        g = np.empty(self.k.p)
        sse = self._call(theta, g=g)
        return sse / self.n, g / self.n

    def job(self, solver: str, theta0, budget_ms, stop_mse=0.0, history=None) -> tuple[Job, tuple]:
        """A native fit, and the arrays that must outlive it."""
        theta0 = np.ascontiguousarray(theta0, float)
        history = np.zeros((HISTORY, 2)) if history is None else history
        fn = lambda name: ct.cast(getattr(self.k._lib, name), ct.c_void_p)  # noqa: E731
        job = Job(
            fn("prepare"), fn("eval"), ct.cast(self.x, ct.c_void_p), self.y.ctypes.data,
            theta0.ctypes.data, self.n, self.k.p, self.k.table_len, SOLVER_IDS[solver], budget_ms,
            stop_mse, history.ctypes.data, len(history),
        )  # fmt: skip
        return job, (self, theta0, history)


_rivals = None


def rivals() -> ct.CDLL:
    """The Ceres and MINPACK library, built on first use."""
    global _rivals
    if _rivals is None:
        env = os.environ | {"RUSTFLAGS": "-C target-cpu=native"}
        subprocess.run(
            ["cargo", "build", "--release", "--quiet", "--locked"], cwd=CRATE, env=env, check=True
        )
        _rivals = ct.CDLL(str(CRATE / "target" / "release" / "libcompetitive_rivals.so"))
        _rivals.rival_queue.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t]
        _rivals.rival_queue.restype = None
    return _rivals


def run_jobs(jobs: list[Job], threads: int = 1) -> ct.Array:
    """Run native fits on ``threads`` threads; returns them with their results filled in."""
    array = (Job * len(jobs))(*jobs)
    rivals().rival_queue(array, len(jobs), threads)
    return array
