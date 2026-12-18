# R7 - small dense p 9-32 vs MINPACK: mechanism

Mode: full trace. Cell (sweep-0.4.0, strict, 25 ms): 18 problems, 49 cases; symbfitrs 45 vs minpack_rs 46 strict; geomean minpack/sym 0.769 over 45 both-solve cases.

## Mechanism

- Iteration counts are the same order (median symbfitrs steps / SciPy-LM nfev = 1.08, median 18.0 steps, n=25), so this is not mainly a more-iterations gap.
- Per-step cost dominates: median 12.5 us/step (history gap 0.008 ms) at m=10, while sweep MINPACK strict times on slow problems total only 0.01-0.25 ms. Tens of microseconds of fixed per-fit/per-step overhead decide the ratio at this scale.
- Success gap is separate: mgh/26_trigonometric_n10@10x0 stop just short of strict (see trace final loss vs threshold) while MINPACK crosses it - a stopping/local-point effect worth ~1-2 success points, not the time ratio.
- Harness amplifier: MGH reaches symbfitrs via indicator columns, so each evaluation computes all m residuals on all m rows (1/m of the work contributes). Traces keep that route to match the sweep; it pessimises symbfitrs on exactly this cell and is not core-solver speed.

## Evidence (step 1, slowest first)

| problem | p | m | starts | geomean ratio | sym strict | minpack strict |
|---|---|---|---|---|---|---|
| mgh/23_penalty1_n10 | 10 | 11 | 3 | 0.138 | 3 | 3 |
| mgh/28_discrete_boundary_value_n10 | 10 | 10 | 3 | 0.238 | 3 | 3 |
| mgh/30_broyden_tridiagonal_n10 | 10 | 10 | 3 | 0.397 | 3 | 3 |
| mgh/26_trigonometric_n10 | 10 | 10 | 3 | 0.399 | 1 | 2 |
| mgh/25_variably_dimensioned_n10 | 10 | 12 | 3 | 0.424 | 3 | 3 |
| mgh/29_discrete_integral_equation_n10 | 10 | 10 | 3 | 0.449 | 3 | 3 |
| mgh/31_broyden_banded_n10 | 10 | 10 | 3 | 0.454 | 3 | 3 |
| mgh/20_watson_n9 | 9 | 31 | 1 | 0.468 | 1 | 1 |
| mgh/22_extended_powell_n12 | 12 | 12 | 3 | 0.549 | 3 | 3 |
| mgh/33_linear_rank1_n10_m20 | 10 | 20 | 3 | 1.049 | 3 | 3 |
| mgh/34_linear_rank1_zero_n10_m20 | 10 | 20 | 3 | 1.238 | 3 | 3 |
| mgh/32_linear_full_rank_n10_m20 | 10 | 20 | 3 | 1.394 | 3 | 3 |
| mgh/24_penalty2_n10 | 10 | 20 | 3 | 1.460 | 3 | 3 |
| mgh/19_osborne2 | 11 | 65 | 3 | 1.553 | 1 | 1 |
| mgh/27_brown_almost_linear_n10 | 10 | 10 | 3 | 1.699 | 3 | 3 |
| nist/ENSO | 9 | 168 | 2 | 2.364 | 2 | 2 |
| mgh/21_extended_rosenbrock_n10 | 10 | 10 | 3 | 2.938 | 3 | 3 |
| fitbenchmarking/Muon/EMU_67068_coadd_67108 | 13 | 612 | 1 | 8.172 | 1 | 1 |

## Traces (step 2)

| problem@start | solver | outcome | steps | nfev | us/step | local ttt_strict ms | final SSE | setup ms | RSS MiB |
|---|---|---|---|---|---|---|---|---|---|
| mgh/23_penalty1_n10@100x0 | symbfitrs | ran | 98 | 107 | 6.4 | 0.307 | 7.087651467111014e-05 | 110.3 | 206.3 |
| mgh/23_penalty1_n10@100x0 | scipy_lm | ran | None | 89 | - | 1.643 | 7.087651604199663e-05 | 39.4 | 183.0 |
| mgh/23_penalty1_n10@10x0 | symbfitrs | ran | 93 | 101 | 6.4 | 0.301 | 7.087651467095832e-05 | 46.0 | 184.6 |
| mgh/23_penalty1_n10@10x0 | scipy_lm | ran | None | 45 | - | 1.638 | 7.087651746055919e-05 | 39.7 | 183.2 |
| mgh/23_penalty1_n10@1x0 | symbfitrs | ran | 69 | 78 | 5.9 | 0.265 | 7.087651467107311e-05 | 45.3 | 184.2 |
| mgh/23_penalty1_n10@1x0 | scipy_lm | ran | None | 80 | - | 1.876 | 7.087651544974676e-05 | 39.8 | 182.8 |
| mgh/28_discrete_boundary_value_n10@100x0 | symbfitrs | ran | 13 | 14 | 11.1 | 0.143 | 5.111237516471438e-33 | 72.4 | 185.1 |
| mgh/28_discrete_boundary_value_n10@100x0 | scipy_lm | ran | None | 11 | - | 1.615 | 6.247987573490623e-33 | 66.7 | 182.8 |
| mgh/28_discrete_boundary_value_n10@10x0 | symbfitrs | ran | 9 | 10 | 12.5 | 0.124 | 6.37738599162914e-33 | 77.4 | 184.0 |
| mgh/28_discrete_boundary_value_n10@10x0 | scipy_lm | ran | None | 6 | - | 0.692 | 2.225351865428689e-33 | 65.4 | 183.2 |
| mgh/28_discrete_boundary_value_n10@1x0 | symbfitrs | ran | 8 | 9 | 15.3 | 0.146 | 1.361540913777779e-29 | 73.3 | 184.7 |
| mgh/28_discrete_boundary_value_n10@1x0 | scipy_lm | ran | None | 5 | - | 0.736 | 4.081316386054982e-33 | 66.2 | 183.4 |
| mgh/30_broyden_tridiagonal_n10@100x0 | symbfitrs | ran | 12 | 13 | 12.6 | 0.144 | 9.573600168544095e-25 | 53.5 | 184.2 |
| mgh/30_broyden_tridiagonal_n10@100x0 | scipy_lm | ran | None | 13 | - | 1.487 | 1.7749370367472766e-30 | 47.1 | 182.7 |
| mgh/30_broyden_tridiagonal_n10@10x0 | symbfitrs | ran | 9 | 10 | 13.8 | 0.134 | 2.509563754734344e-29 | 53.5 | 183.9 |
| mgh/30_broyden_tridiagonal_n10@10x0 | scipy_lm | ran | None | 10 | - | 1.353 | 2.2803010541544873e-30 | 47.4 | 182.8 |
| mgh/30_broyden_tridiagonal_n10@1x0 | symbfitrs | ran | 6 | 7 | 16.2 | 0.116 | 1.1339875512552046e-30 | 53.8 | 184.1 |
| mgh/30_broyden_tridiagonal_n10@1x0 | scipy_lm | ran | None | 6 | - | 0.906 | 1.7256332301709633e-30 | 47.2 | 183.6 |
| mgh/26_trigonometric_n10@100x0 | symbfitrs | ran | 42 | 51 | 11.0 | 0.374 | 2.7950561218793292e-05 | 90.4 | 184.5 |
| mgh/26_trigonometric_n10@100x0 | scipy_lm | ran | None | 36 | - | 3.208 | 2.79505612562763e-05 | 82.3 | 183.8 |
| mgh/26_trigonometric_n10@10x0 | symbfitrs | ran | 25 | 31 | 12.8 | - | 4.2186338879220955e-05 | 91.3 | 184.4 |
| mgh/26_trigonometric_n10@10x0 | scipy_lm | ran | None | 38 | - | 3.708 | 2.7950561221122223e-05 | 83.8 | 183.0 |
| mgh/26_trigonometric_n10@1x0 | symbfitrs | ran | 19 | 31 | 12.8 | - | 2.7950561218765967e-05 | 97.2 | 184.6 |
| mgh/26_trigonometric_n10@1x0 | scipy_lm | ran | None | 29 | - | - | 2.795056124171848e-05 | 82.8 | 183.2 |
| mgh/25_variably_dimensioned_n10@100x0 | symbfitrs | ran | 23 | 24 | 6.2 | 0.145 | 7.031955412946676e-29 | 90.7 | 184.2 |
| mgh/25_variably_dimensioned_n10@100x0 | scipy_lm | ran | None | 17 | - | 1.547 | 0.0 | 82.6 | 183.9 |
| mgh/25_variably_dimensioned_n10@10x0 | symbfitrs | ran | 18 | 19 | 6.0 | 0.137 | 2.038835661446993e-28 | 89.2 | 184.8 |
| mgh/25_variably_dimensioned_n10@10x0 | scipy_lm | ran | None | 13 | - | 1.518 | 1.4791141972893971e-31 | 83.0 | 184.0 |
| mgh/25_variably_dimensioned_n10@1x0 | symbfitrs | ran | 15 | 16 | 5.7 | 0.126 | 2.6563306975271792e-24 | 90.4 | 184.7 |
| mgh/25_variably_dimensioned_n10@1x0 | scipy_lm | ran | None | 11 | - | 1.697 | 5.069663911209409e-29 | 83.1 | 183.4 |
| mgh/29_discrete_integral_equation_n10@100x0 | symbfitrs | ran | 12 | 13 | 15.5 | 0.185 | 1.0524324929102394e-27 | 186.5 | 185.1 |
| mgh/29_discrete_integral_equation_n10@100x0 | scipy_lm | ran | None | 11 | - | 1.844 | 9.857225428255374e-34 | 172.0 | 184.3 |
| mgh/29_discrete_integral_equation_n10@10x0 | symbfitrs | ran | 5 | 6 | 23.2 | 0.135 | 1.1165315541850416e-32 | 188.7 | 186.1 |
| mgh/29_discrete_integral_equation_n10@10x0 | scipy_lm | ran | None | 6 | - | 0.887 | 7.750739551581835e-34 | 171.1 | 184.4 |
| mgh/29_discrete_integral_equation_n10@1x0 | symbfitrs | ran | 4 | 5 | 28.1 | 0.137 | 2.574536901007118e-29 | 188.4 | 185.2 |
| mgh/29_discrete_integral_equation_n10@1x0 | scipy_lm | ran | None | 5 | - | 0.942 | 1.9351458200976826e-33 | 174.3 | 184.8 |
| mgh/31_broyden_banded_n10@100x0 | symbfitrs | ran | 26 | 27 | 11.6 | 0.182 | 7.81046377603373e-24 | 88.5 | 184.8 |
| mgh/31_broyden_banded_n10@100x0 | scipy_lm | ran | None | 19 | - | 1.854 | 3.944304526105059e-31 | 78.5 | 183.2 |
| mgh/31_broyden_banded_n10@10x0 | symbfitrs | ran | 14 | 15 | 13.1 | 0.166 | 5.089385433839934e-29 | 89.1 | 184.0 |
| mgh/31_broyden_banded_n10@10x0 | scipy_lm | ran | None | 13 | - | 1.848 | 7.888609052210118e-31 | 79.0 | 184.1 |
| mgh/31_broyden_banded_n10@1x0 | symbfitrs | ran | 6 | 7 | 18.1 | 0.136 | 5.0966404002307866e-23 | 88.3 | 184.5 |
| mgh/31_broyden_banded_n10@1x0 | scipy_lm | ran | None | 7 | - | 1.188 | 1.5777218104420236e-30 | 79.1 | 183.4 |
| mgh/20_watson_n9@1x0 | symbfitrs | ran | 22 | 28 | 28.5 | 0.556 | 1.399760138097094e-06 | 3043.9 | 209.6 |
| mgh/20_watson_n9@1x0 | scipy_lm | ran | None | 8 | - | 2.526 | 1.3997601392042782e-06 | 3003.9 | 209.7 |
| mgh/22_extended_powell_n12@100x0 | symbfitrs | ran | 50 | 51 | 7.0 | 0.148 | 9.594707590460223e-32 | 61.7 | 184.9 |
| mgh/22_extended_powell_n12@100x0 | scipy_lm | ran | None | 73 | - | 1.862 | 3.398315569463407e-34 | 56.1 | 183.1 |
| mgh/22_extended_powell_n12@10x0 | symbfitrs | ran | 47 | 48 | 6.9 | 0.130 | 8.894256185674655e-32 | 61.5 | 184.3 |
| mgh/22_extended_powell_n12@10x0 | scipy_lm | ran | None | 70 | - | 1.872 | 3.156287223647879e-34 | 56.0 | 183.3 |
| mgh/22_extended_powell_n12@1x0 | symbfitrs | ran | 42 | 43 | 7.1 | 0.130 | 2.7016215520930753e-32 | 61.9 | 184.7 |
| mgh/22_extended_powell_n12@1x0 | scipy_lm | ran | None | 67 | - | 1.869 | 2.919270590159541e-34 | 56.2 | 183.5 |

## Suggested gate-sized follow-up (not done here)

Profile/trim fixed per-fit/per-step overhead for tiny dense fits (p<=32, m<=~20): reuse scratch/normal-equation buffers across LM iterations, and add a penalty1/discrete-boundary STC case (~10-100 cheap steps, strict 0.02-0.2 ms) so the gate sees this regime. Separately, give the bench a vector-residual route for MGH to remove the indicator export's m-fold redundancy from the comparison. Do not chase iteration count first; traced counts are comparable.

Estimated full run: 61 s (meta.json). Local scipy_lm times include Python/FD overhead and serve only as an iteration proxy; quick traces cover one case (indicative only).
