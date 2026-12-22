# Small models, 9–32 parameters

[Run 50925367753](https://github.com/wd7512/symbfitrs/actions/runs/50925367753): symbfitrs 0.4.0
from PyPI, GitHub ubuntu-24.04, one CPU. `bench/competitive/experiments/small_mid.py` defines the
problems. Versions are in `run.json`, cases in `cases.csv.gz`, and `source.toml` holds the
taxonomy entry that puts them on the map.

Three cells of the strict runtime map had too little evidence: small dense recovery (none), small
dense best found (1 problem) and structured fixed reference (8 shared solves, 10 needed).

A [first run](https://github.com/wd7512/symbfitrs/actions/runs/50922468703) used easy starts, only
linear structured problems and competitors on symbfitrs' derivative tape. Far starts, nonlinear
structured problems, independent MINPACK derivatives and L-BFGS-B were **added after seeing it**,
to test its wins harder. Nothing from the first run was removed.

## Result

Time ratio is the competitor's time over symbfitrs' on cases both solve (above 1: symbfitrs is
faster), strict target, 10 ms cap, 95% bootstrap over problems. MINPACK has its own closed-form
derivatives.

| Cell | Problems / cases | Solved: symbfitrs / MINPACK | MINPACK | GSL LM | Ceres | L-BFGS-B |
|---|---|---|---|---|---|---|
| Dense, parameter recovery | 40 / 80 | 90% / 89% | 3.0× [2.7, 3.2] | 3.2× | 7.1× | 12× |
| Dense, best found | 40 / 80 | 89% / 91% | 3.6× [3.3, 4.0] | 5.2× | 8.8× | 5.5× |
| Structured, fixed reference | 22 / 44 | 91% / 80% | 5.0× [4.3, 6.0] | 12× | 31× | 96× |

No success difference is decisive against MINPACK or GSL, so speed decides. L-BFGS-B solves 43% of
the structured cases within 10 ms, against symbfitrs' 91%.

### By problem type and start

| Cases | symbfitrs | MINPACK | GSL LM | varpro crate | L-BFGS-B |
|---|---|---|---|---|---|
| Dense recovery, R1 start (40) | 100% | 100% | 100% | 50% | 100% |
| Dense recovery, far start (40) | 80% | 78% | 83% | 30% | 78% |
| Dense best found, R1 start (40) | 100% | 100% | 100% | 50% | 100% |
| Dense best found, far start (40) | 78% | **83%** | 80% | 25% | 73% |
| Impedance, fixed times, linear (16) | 100% | 100% | 100% | 0% | 100% |
| Impedance, free times, estimated start (14) | 93% | 71% | 79% | 79% | 7% |
| Impedance, free times, perturbed start (14) | 79% | 64% | 79% | **86%** | 14% |

Against symbfitrs: MINPACK solves more noisy dense cases from far starts, and the `varpro` crate
solves more free-time impedance cases from perturbed starts. `varpro` is not on the structured
row's strong list, so it would decide the box only if it beat symbfitrs over the whole cell, and
it does not. It needs linear parameters, so it cannot run `tanh_sin`.

## Derivatives

The map's rule counts any exact derivative as strong, but R1 replaced competitors on symbfitrs'
model with independent ones because they measured derivative cost. So MINPACK was run both ways
(`minpack_rs_tape` in the cases). On the dense problems at this size the two are within a few
percent. On the linear impedance fits the closed-form one is 1.1–1.4× faster.

## What this does not show

- **No measured data in the dense cells.** Both are seeded synthetic problems. In the bundled
  FitBenchmarking sets, the only skipped fits of this size are spline backgrounds (linear) and a
  peak fit with ties and a function the loader lacks. A look through upstream (commit 67bbc42)
  turned up nothing further to add.
- **The structured cell is one physical model family,** impedance on two measured frequency grids.
  Its nonlinear spectra are generated, not measured, and are scored on zero loss rather than
  recovery, because the scorer has no symmetry rule for permuted RC terms.
- **Ceres, GSL and `varpro` still use symbfitrs' derivative tape.**
- **A contrast worth knowing.** On the test-collection problems of the same size (dense, fixed
  reference, 9–32) symbfitrs is only level with MINPACK and GSL (see R7). This lead is not a
  claim about all small dense fits.
- **One timing run per case.** Fits are fractions of a millisecond, where per-call overhead matters.
  L-BFGS-B also pays Python's.

## Effect on the map

With `source.toml` added and the map rebuilt, all three cells read ▲ advantage (next best GSL or
MINPACK). The same cases also fill observations-per-parameter boxes. These are claim changes and
need the owner.
