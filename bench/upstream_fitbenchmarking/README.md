# symbfitrs inside FitBenchmarking

Runs [FitBenchmarking](https://github.com/fitbenchmarking/fitbenchmarking) (commit `67bbc42`)
with symbfitrs (this checkout, 0.4.0) as one of its solvers. This is separate from
`bench/suites/fitbenchmarking.py`, which reads a few of its problem files into our own harness.
Run on 2026-12-21/22, 4 CPUs, weighted least squares, 3 runs per fit.

## Result

symbfitrs does **not** beat the competition on everything. It has the most solved fits and the
shortest runtimes on what it can run, but it cannot run most of the problem files, and it fails
7 fits that another solver manages.

**Coverage.** 106 of 257 problem files (136 fits, counting each start). It needs a formula, so
SASModels (60 files), HOGBEN (6) and bundle adjustment (4) are out, as are ties, constraints,
multi-dataset fits, B-splines and Kubo-Toyabe. SIF (49) and Horace (16) were not loaded for any
solver (no pycutest, no MATLAB).

**Fits solved** (chi-squared within 1e-4 of the best any solver found), of 136:

| Solver | Solved | Their time / ours, median |
|---|---:|---:|
| symbfitrs | 129 | 1 |
| bumps lm-bumps | 124 | 47x |
| Mantid Levenberg-Marquardt | 122 | 22x |
| lmfit leastsq | 120 | 47x |
| GSL lmder | 114 | 6x |
| SciPy least_squares (trf) | 111 | 31x |
| Ceres | 109 | 11x |
| Minuit migrad | 101 | 62x |

The 5 ms default and a 10 s cap give the same solved set. Time ratios are over fits both
solved, and on every such fit against the solvers above except GSL lmder (106 of 109)
symbfitrs was faster. Full tables are in [results.txt](results.txt).

**Where symbfitrs fails.** All report `converged`.

| Fit | chi-squared, ours / best | Steps |
|---|---|---:|
| NIST-format `gauss_exact`, start 2 (and the same data as `gauss-exact-fba`) | 93 / 4e-10 | 1 |
| CUTEst YFITU (amplitude runs to -3e14) | 269 / 3e-14 | 4 |
| Mantid test `osi97935` spectrum 7 | 24300 / 1890 | 1 |
| Muon EMU 67068 coadd 67108 | 39800 / 806 | 37 |
| ENGIN-X calibration peaks 5 and 6 | 4% and 8% above best | 56, 32 |

The very short runs that end far from the best look like premature stopping in a flat region.
That is an inference from the status and step count, not yet diagnosed.

## Caveats

- Times are not like for like. Competitors call Python or Mantid model functions, use
  FitBenchmarking's `best_available` Jacobian, and pay that overhead per evaluation.
  symbfitrs evaluates natively, and its compile time is in `setup`, which is not timed.
- Runs shared the machine three at a time, so millisecond timings are noisy.
- AOCL-DA and NLopt loop in native code on some problems and ignore `max_runtime`. A hang loses
  every minimizer of that package on that problem, so their scores here are **not reliable**.
- bumps scipy-leastsq, Galahad arc and tru, and GoFit never returned a result and are left out.
- RALFit, levmar, Theseus, Paramonte and the MATLAB solvers were not run.
- 42 of the 136 fits are similar spectra from one Mantid test file, and `simple_tests` repeats
  the same data in three formats.

## Reproducing

The environment is a conda one (`mantid=6.15`) with FitBenchmarking installed editable after
`git apply fitbenchmarking.patch`, the competitor packages and pygsl built against its GSL.

1. Copy `symbfitrs_controller.py` to `fitbenchmarking/controllers/`.
2. Make a work directory beside the FitBenchmarking clone (named `fb`) holding `opts.ini`.
3. Set `PYTHONPATH` to this repository's root.
4. From the work directory run the three NIST folders into `sets/NIST_<level>`:
   `fitbenchmarking -o opts.ini -p ../fb/examples/benchmark_problems/NIST/<level>_difficulty
   -r sets/NIST_<level>_difficulty --dont_make_plots --no_results_browser --dont_run_dash`
5. `mkdir -p sets problems && python isolate.py`, then `python analyse.py sets`.
