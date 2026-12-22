# Mixtures against variable projection

[Run 50923228216](https://github.com/wd7512/symbfitrs/actions/runs/50923228216): symbfitrs 0.4.0.
`bench/competitive/experiments/r10_mixtures.py` defines the problems and solvers.

Rival time over symbfitrs' time on shared strict solves (below 1: the rival is faster).

| Family | p | `vp_lapack` | varpro crate | MINPACK |
|---|---|---|---|---|
| Sine and Lorentzian lines | 15–100 | 0.86–2.4 | 2.4–14 | 1.7–6.8 |
| Sine and Lorentzian lines | 200 | 0.71–0.97 | 18 | 6.6–7.9 |
| Sine and Lorentzian lines | 400–2,000 | 0.36–0.70 | 23–27 at 400, unsolved above | 5.4–7.5 to 800, unsolved at 2,000 |
| Exponential mixtures | 250–2,000 | 0.26–0.49 | 0.27–0.55 | unsolved from 500 |

- `vp_lapack` is our own variable projection, not a published library. Without it symbfitrs would
  look much better on the line problems.
- At p = 5,200 no solver finishes the line problems within 60 s. On exponential mixtures only the
  two variable projection solvers do.
- Memory is not scored on the map: symbfitrs' process includes Python and NumPy, the rivals are bare
  Rust programs. Peak RSS is in `cases.csv.gz`; the rivals' was far lower.
- Exponential mixtures are unidentifiable (Jacobian condition 45 at p = 4, 1e16 at p = 12), so they
  are scored on loss. The lines stay at 4–7 up to p = 2,000, so they are scored on the parameters.
- R1 adds everything after the last history entry to each symbfitrs hit. R10 times on the solver's
  clock.
