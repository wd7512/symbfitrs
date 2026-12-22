# Small-fit timing (R10 and native R3)

The scored times charge symbfitrs its whole Python call, but start the rivals' clocks inside
native code. A local check (4 vCPU Xeon, symbfitrs 0.4.0) timed both as whole Python calls.
Ratios are rival time over symbfitrs time (above 1: symbfitrs faster), against MINPACK and
Ceres, both targets.

| Cases, p <= 8 | As scored | Like for like | Verdict |
|---|---|---|---|
| Queue (500 fits) | 0.59-1.11 | 1.5-2.1 | **unsettled** |
| Queue, 512 points | 0.54-0.72 | 0.84-1.14 | **unsettled** |
| Large n, p = 4, n = 50 to 10^4 | 0.38-0.68 | 0.67-0.89 | behind |

"Like for like" spans whole call to whole call, and time to target plus each side's Python
overhead. The rivals' Python wrapper is this benchmark's own, so a lead that depends on
counting it is not settled. The map draws the two queue rows as unsettled. The check did not include Ceres with Cholesky, which
the map treats the same way.

Large n is clearly behind at n = 300 and 1000 (0.36-0.71), and close at n = 50 and 10^4.
symbfitrs' own history reaches the target early there, so the time goes into work before and
after the solve.
