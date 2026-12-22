# Mixtures against variable projection

[Run 51059771625](https://github.com/wd7512/symbfitrs/actions/runs/51059771625): symbfitrs 0.4.0
plus the large-mixture kernels of `src/blocked.rs` (commit 722d8ec, not yet released).
`bench/competitive/experiments/r10_mixtures.py` defines the problems and solvers.

Rival time over symbfitrs' time on shared strict solves (below 1: the rival is faster).

| Family | p | `vp_lapack` with 0.4.0 | `vp_lapack` now |
|---|---|---|---|
| Sine and Lorentzian lines | 15–100 | 0.92–1.71 | 0.91–1.77 |
| Sine and Lorentzian lines | 101–250 | 0.71–0.97 | 1.05–1.29 |
| Sine and Lorentzian lines | 251–5,000 | 0.36–0.70 | 1.10–2.29 |
| Exponential mixtures | 101–500 | 0.43–0.49 | 0.97–1.16 |
| Exponential mixtures | 501–5,000 | 0.26–0.30 | 1.91–3.34 |

- `vp_lapack` is our own variable projection, not a published library. Without it symbfitrs would
  look much better on the line problems.
- At p = 5,200 no solver finishes the line problems within 60 s. On exponential mixtures only the
  two variable projection solvers do: symbfitrs is killed 30 s past its budget, inside one
  uninterruptible SVD of the Jacobian.
- Memory is not scored on the map: symbfitrs' process includes Python and NumPy, the rivals are bare
  Rust programs. Peak RSS is in `cases.csv.gz`; the rivals' was far lower.
- Exponential mixtures are unidentifiable (Jacobian condition 45 at p = 4, 1e16 at p = 12), so they
  are scored on loss. The lines stay at 4–7 up to p = 2,000, so they are scored on the parameters.
- R1 adds everything after the last history entry to each symbfitrs hit. R10 times on the solver's
  clock.
