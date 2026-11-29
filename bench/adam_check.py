"""symbfitrs's Adam against torch.optim.Adam: same trajectory, and the time per step.

  uv run python -m bench.adam_check      # needs torch (CPU): uv pip install torch

For each problem both run Adam from the same start with the same learning rate on the same loss,
mean((f(x; θ) − y)²), in float64, for a fixed number of steps. symbfitrs records θ after every
step (``trace=True``); torch's θ is recorded the same way. The report gives the largest relative
difference between the two trajectories, and the time per step of each:

* symbfitrs: the whole fit (``max_steps`` steps) divided by the steps, one call from Python;
* torch: a plain eager loop (zero_grad, forward, backward, step), its usual use;
* torch, compiled: the same loop with the loss under ``torch.compile`` where available.
"""

from __future__ import annotations

import time

import numpy as np

import symbfitrs as sf

# (name, expression, variables, true θ, start θ, lr, m points)
PROBLEMS = [
    ("exp decay, p=3", "a*exp(-b*x) + c", 3, [2.0, 0.7, 0.3], [1.5, 0.5, 0.0], 0.01, 100),
    (
        "gaussian peak, p=4",
        "a*exp(-((x - mu)/s)^2) + c",
        4,
        [3.0, 2.5, 0.8, 0.5],
        [2.0, 2.0, 1.0, 0.0],
        0.01,
        200,
    ),
    ("sin mixture, p=12", None, 12, None, None, 0.005, 500),
    ("sin mixture, p=48", None, 48, None, None, 0.002, 2000),
]


def sin_mixture(k: int):
    """sum_i a_i sin(w_i x + phi_i): 3 parameters per term."""
    terms = [f"a{i}*sin(w{i}*x + f{i})" for i in range(k)]
    rng = np.random.default_rng(k)
    true = []
    for i in range(k):
        true += [rng.uniform(0.5, 1.5), 1.0 + i + rng.uniform(-0.2, 0.2), rng.uniform(-1, 1)]
    true = np.array(true)
    start = true + rng.normal(0, 0.05, true.size)
    return " + ".join(terms), true, start


def torch_model(expr: str, names: list[str]):
    """A torch function of (θ, x) for the expression (same syntax: ^ -> **)."""
    import torch

    src = expr.replace("^", "**")
    ns = {"exp": torch.exp, "sin": torch.sin, "cos": torch.cos}

    def f(theta, x):
        env = dict(ns, x=x, **{n: theta[i] for i, n in enumerate(names)})
        return eval(src, {"__builtins__": {}}, env)  # noqa: S307 - our own expressions

    return f


def run_torch(f, x, y, theta0, lr, steps, compiled=False):
    import torch

    xt, yt = torch.tensor(x), torch.tensor(y)
    theta = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)  # betas (0.9, 0.999), eps 1e-8: the defaults

    def loss_fn(th):
        return ((f(th, xt) - yt) ** 2).mean()

    if compiled:
        loss_fn = torch.compile(loss_fn)
    trace = [theta.detach().numpy().copy()]
    for _ in range(3):  # warm-up (compile), then reset
        opt.zero_grad()
        loss_fn(theta).backward()
    theta.data = torch.tensor(theta0, dtype=torch.float64)
    opt = torch.optim.Adam([theta], lr=lr)
    t = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(theta).backward()
        opt.step()
        if not compiled:
            trace.append(theta.detach().numpy().copy())
    dt = time.perf_counter() - t
    return np.array(trace), dt / steps


def main(steps: int = 2000) -> None:
    import torch

    torch.set_num_threads(1)
    rows = []
    for name, expr, p, true, start, lr, m in PROBLEMS:
        if expr is None:
            expr, true, start = sin_mixture(p // 3)
        model = sf.compile(expr)
        names = model.params
        x = np.linspace(0, 5, m)
        y = model.predict(x, true)
        r = model.fit(x, y, p0=start, method="adam", lr=lr, max_steps=steps, trace=True,
                      budget_ms=60_000)  # fmt: skip
        model.fit(x, y, p0=start, method="adam", lr=lr, max_steps=steps, budget_ms=60_000)
        t = time.perf_counter()
        r2 = model.fit(x, y, p0=start, method="adam", lr=lr, max_steps=steps, budget_ms=60_000)
        ours = (time.perf_counter() - t) / r2.steps
        f = torch_model(expr, names)
        tr, eager = run_torch(f, x, y, np.array(start, float), lr, steps)
        try:
            _, comp = run_torch(f, x, y, np.array(start, float), lr, steps, compiled=True)
        except Exception:  # noqa: BLE001 - torch.compile needs a C++ toolchain
            comp = float("nan")
        n = min(len(tr), len(r.trace))
        scale = np.maximum(np.abs(tr[:n]), 1e-12)
        diff = np.max(np.abs(r.trace[:n] - tr[:n]) / scale)
        rows.append((name, m, n - 1, diff, ours * 1e6, eager * 1e6, comp * 1e6))
    print(f"Adam, {steps} steps, float64, one thread\n")
    print("| problem | m | steps compared | max rel. diff of θ | symbfitrs µs/step |"
          " torch eager µs/step | torch.compile µs/step |")  # fmt: skip
    print("|:--|--:|--:|--:|--:|--:|--:|")
    for name, m, n, d, a, b, c in rows:
        print(f"| {name} | {m} | {n} | {d:.1e} | {a:.2f} | {b:.1f} | {c:.1f} |")


if __name__ == "__main__":
    main()
