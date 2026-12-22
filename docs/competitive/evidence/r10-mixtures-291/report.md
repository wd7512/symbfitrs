# Mixtures against variable projection

[Run 51098476599](https://github.com/wd7512/symbfitrs/actions/runs/51098476599): symbfitrs 0.4.0
plus the large-mixture kernels of `src/blocked.rs` (commit 126b8f5, not yet released).
`bench/competitive/experiments/r10_mixtures.py` defines the problems and solvers.

Rival time over symbfitrs' time on shared strict solves (below 1: the rival is faster).

| Family | p | `vp_lapack` with 0.4.0 | `vp_lapack` now |
|---|---|---|---|
| Sine and Lorentzian lines | 15–100 | 0.92–1.71 | 1.22–1.45 |
| Sine and Lorentzian lines | 101–250 | 0.71–0.97 | 1.00–1.22 |
| Sine and Lorentzian lines | 251–5,000 | 0.36–0.70 | 1.27–1.33 |
| Exponential mixtures | 101–500 | 0.43–0.49 | 0.88–1.24 |
| Exponential mixtures | 501–5,000 | 0.26–0.30 | 1.80–3.43 |

Ratios move with the hosted CPU: an earlier run of the same kernels read 1.10–2.29 on lines at
251–5,000. On problems not in this run (seeds 101–105, p = 150–180, one core, cloud container) the
101–250 ratios were 1.23 (sine), 0.79 (Lorentzian) and 0.82 (exponential).

- `vp_lapack` is our own variable projection, not a published library. Without it symbfitrs would
  look much better on the line problems.
- At p = 5,200 no solver finishes the line problems within 60 s. On exponential mixtures symbfitrs
  reaches the target after 1.7 s here but does not stop: it returns after about 86 s, past its 60 s
  budget and only inside the 30 s grace, during one uninterruptible SVD of the Jacobian. **The
  map's advantage above 5,000 is therefore not reliable:** the earlier run, on a slower CPU, was
  killed, and local runs are killed too.
- Memory is not scored on the map: symbfitrs' process includes Python and NumPy, the rivals are bare
  Rust programs. Peak RSS is in `cases.csv.gz`; the rivals' was far lower.
- Exponential mixtures are unidentifiable (Jacobian condition 45 at p = 4, 1e16 at p = 12), so they
  are scored on loss. The lines stay at 4–7 up to p = 2,000, so they are scored on the parameters.
- R1 adds everything after the last history entry to each symbfitrs hit. R10 times on the solver's
  clock.
