# Small models, 9–32 parameters

[Run 50922468703](https://github.com/wd7512/symbfitrs/actions/runs/50922468703): symbfitrs 0.4.0
from PyPI, GitHub ubuntu-24.04, one CPU. `bench/competitive/experiments/small_mid.py` defines the
problems; they were committed before the hosted run. Versions are in `run.json`, cases in
`cases.csv.gz`, and `source.toml` holds the taxonomy entry that puts them on the map.

Three cells of the strict runtime map had too little evidence: small dense recovery (none), small
dense best found (1 problem) and structured fixed reference (8 shared solves, 10 needed).

## Result

Every solver that can express a problem solved all of its cases, so **time alone decides all three
cells**. Time ratio is the competitor's time over symbfitrs' (above 1: symbfitrs is faster), with
95% bootstrap intervals over problems.

| Cell | Problems / cases | MINPACK | GSL LM | Ceres |
|---|---|---|---|---|
| Dense, parameter recovery | 40 / 40 | 3.8× [3.4, 4.2] | 3.8× [3.5, 4.2] | 7.0× [6.5, 7.5] |
| Dense, best found | 40 / 40 | 4.9× [4.5, 5.4] | 6.3× [6.0, 6.6] | 9.1× [8.5, 9.7] |
| Structured, fixed reference | 8 / 16 | 7.3× [6.8, 7.9] | 29× [27, 32] | 35× [33, 38] |

Against MINPACK, the closest, the dense lead grows with size: 2.4× at p = 10, 3.6× at 16, 4.5×
at 24 and 5.1× at 32 (recovery). The slowest single case is still 2.1× ahead. The `varpro` crate
is not on the small dense row's strong list, and cannot express `tanh_sin` or the impedance fits
in this harness's terms.

## What this does not show

- **No measured data in the dense cells.** Both are seeded synthetic problems. In the bundled
  FitBenchmarking sets, the only skipped fits of this size are spline backgrounds (linear) and a
  peak fit with ties and a function the loader lacks. A look through upstream (commit 67bbc42)
  turned up nothing further to add.
- **Easy starts.** 100% success everywhere says nothing about robustness at this size.
- **A contrast worth knowing.** On the test-collection problems of the same size (dense, fixed
  reference, 9–32) symbfitrs is only level with MINPACK and GSL (see R7). This lead is not a
  claim about all small dense fits.
- **The structured cell is linear least squares.** With fixed relaxation times every impedance
  model is linear in its parameters. symbfitrs detects that and solves directly; the LM
  competitors iterate. The cell's earlier 8 cases were the same kind of problem.
- **Derivatives.** The native competitors are exact but evaluate symbfitrs' compiled model. No
  hand-written derivative code was compared, and L-BFGS-B, on the structured row's strong list,
  was not run.
- **One timing run.** Fits take 0.008–0.3 ms, where fixed per-call overhead matters.

## Effect on the map

With `source.toml` added and the map rebuilt, all three cells read ▲ advantage, next best
MINPACK. The same cases also fill observations-per-parameter boxes: small dense n:p ≤ 4 reads ▲,
and structured 4–16 moves from no strong rival to ▲. These are claim changes and need the owner.
