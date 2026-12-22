# Structured models above 32 parameters

symbfitrs 0.4.0 from PyPI on R1's coupled tanh problems, with the structured row's strong rivals.
Cloud container (Xeon 2.80 GHz, 4 vCPU), one fit at a time, not a GitHub runner.
`bench/competitive/experiments/structured_recovery.py` defines the run.

## Why re-time

R1 added all of symbfitrs' time outside its history clock to each history time, including work
after convergence. Rivals were timed to their first hit. On coupled tanh, where symbfitrs often
starts at the solution, this overstated its time about 2 to 6 times.

## Result

SciPy L-BFGS-B time over symbfitrs time (above 1: symbfitrs is faster), strict target, 60 s cap.
It is the fastest rival at every size.

| Parameters | Problems | Whole call (the grid) | First time at the loss target |
|---|---|---|---|
| 33–100 | 30 | 2.2× | 1.8× |
| 101–250 | 15 | 1.8× | 1.2× |
| 251–500 | 15 | 1.07× (parity) | 0.76× |
| 501–1,000 | 10 | 0.60× | 1.08× |
| 1,001–5,000 | 10 | 0.29× | not measured |
| >5,000 | 3 | symbfitrs solves 0, L-BFGS-B 3 | — |

The two timing rules disagree from 251 to 1,000 parameters. The grid uses the whole call, as
the release sweep does for parameter recovery.

At 5,200 parameters one symbfitrs call with a 60 s budget took 464 s and returned the right
answer, so the fit does not honour its budget there.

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
