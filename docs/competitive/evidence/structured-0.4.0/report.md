# Structured models above 32 parameters

symbfitrs 0.4.0 from PyPI on R1's coupled tanh problems, with the structured row's strong rivals.
Cloud container (Xeon 2.80 GHz, 4 vCPU), one fit at a time, not a GitHub runner.
`bench/competitive/experiments/structured_recovery.py` defines the run.

## Why re-time

R1 added all of symbfitrs' time outside its history clock to each history time, including work
after convergence. Rivals were timed to their first hit. On coupled tanh, where symbfitrs often
starts at the solution, this overstated its time about 2 to 6 times.

## Result

SciPy L-BFGS-B time over symbfitrs time (above 1: symbfitrs is faster), 60 s cap. L-BFGS-B is
the fastest rival at every size.

Neither clock is neutral. The whole call also charges L-BFGS-B for work after convergence (it
runs with `ftol=0`, `gtol=1e-15`). The first hit charges symbfitrs for data binding, which the
rivals' clocks leave out. So a box whose two verdicts differ shows "unsettled".

| Parameters | Problems | Strict: whole call / first hit | Loose: whole call / first hit | Strict box | Loose box |
|---|---|---|---|---|---|
| 33–100 | 30 | 2.23× / 1.75× | 2.23× / 1.33× | ahead | ahead |
| 101–250 | 15 | 1.81× / 1.23× | 1.81× / 0.84× | unsettled | unsettled |
| 251–500 | 15 | 1.07× / 0.76× | 1.07× / 0.58× | parity | unsettled |
| 501–1,000 | 10 | 0.60× / 1.08× | 0.60× / 0.68× | unsettled | behind |
| 1,001–5,000 | 10 | 0.29× / not measured | 0.29× / not measured | behind | behind |
| >5,000 | 3 | symbfitrs solves 0, L-BFGS-B 3 | same | behind | behind |

## Budget overrun at 5,200 parameters

One call with `budget_ms=60000` took 464 s and returned `converged` with the right answer.

```python
import numpy as np, symbfitrs as sf
from bench.competitive.experiments.r1_dense import balanced, build_case

p = 5200
c = build_case("coupled_tanh", p, 4 * p, 0, "numpy")
z = balanced([f"t{i}*cos({i}*pi*x)" for i in range(p)])
m = sf.compile(f"tanh(({z})/{np.sqrt(p):.17g})", variables=["x"], params=[f"t{i}" for i in range(p)])
m.fit(c["xarg"], c["y"], p0=c["theta0"], budget_ms=60000)
```

The deadline is checked only between evaluations, and one Jacobian and solver step at this size
takes that long. At 2,000 parameters the same call with `max_nfev=1` (start estimators off, one
evaluation) takes 29 s, and an 8 s budget takes 33 s. Data binding takes under 1 s. Cubic growth
from 29 s gives about 500 s at 5,200. The Jacobian and the solve were not timed apart.

## Limits

- One problem family.
- Ceres, MINPACK and GSL evaluate symbfitrs' derivative tape. L-BFGS-B has its own NumPy gradient.
- Native rivals ran 2 or 3 seeds at 2,000 parameters and none at 5,200.
- The two-hour run was stopped at its time limit. The last sizes ran symbfitrs and L-BFGS-B only.

## The other structured gaps

- **Fixed reference, above 32 parameters (6 cells):** no structured problem here has a certified or
  published loss at that size. Noise-free coupled tanh is scored by recovery.
- **Measured data, above 100 parameters (5 cells):** the largest bundled structured fit has 34
  parameters, and #228's candidates are small per curve.
