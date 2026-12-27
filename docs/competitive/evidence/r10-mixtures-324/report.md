# Mixtures against variable projection

symbfitrs 0.5.0 plus the large-mixture kernels (commit ee1ce7b, not yet released), 2026-12-25, in a
cloud container (Intel Xeon 2.80 GHz, 4 vCPU), rivals timed on the same machine, four fits at a
time. `bench/competitive/experiments/r10_mixtures.py` defines the problems and solvers.

Rival time over symbfitrs' time on shared strict solves, `vp_lapack` (below 1: the rival is faster).

| Family | p | Ratio |
|---|---|---|
| Sine and Lorentzian lines | 15–100 | 1.06–1.29 |
| Sine and Lorentzian lines | 101–250 | 0.86–1.28 |
| Sine and Lorentzian lines | 251–500 | 1.10–1.36 |
| Sine and Lorentzian lines | 501–5,000 | 1.14–1.67 |
| Exponential mixtures | 101–250 | 1.50 |
| Exponential mixtures | 251–500 | 2.09 |
| Exponential mixtures | 501–5,000 | 3.73 |

- Ratios move with the machine. A hosted run of earlier kernels (126b8f5, run 51098476599) read
  0.88–1.24 on exponential mixtures at 101–500; timed here, one fit at a time, the current code is
  1.1–1.8× faster than those kernels on exponential mixtures at 101–1,000 and level on the lines.
- A sample re-timed one fit at a time gave ratios like the ones above, so running four at once did
  not make them.
- `vp_lapack` is our own variable projection, not a published library. Without it symbfitrs would
  look much better on the line problems.
- At p = 5,200 no solver finishes the line problems within 60 s. On exponential mixtures symbfitrs
  reaches the target after 3–4 s but can return late: 50 s and 71 s on two seeds timed alone,
  against a 60 s budget. So the map marks fixed loss above 5,000 unsettled, not ahead.
- Memory is not scored on the map: symbfitrs' process includes Python and NumPy, the rivals are bare
  Rust programs. Peak RSS is in `cases.csv.gz`.
- Exponential mixtures are unidentifiable, so they are scored on loss; the lines on the parameters.
- R1 adds everything after the last history entry to each symbfitrs hit. R10 times on the solver's
  clock.
