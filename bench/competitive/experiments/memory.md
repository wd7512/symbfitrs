# Peak memory against the strong rivals (symbfitrs 0.5.1)

![Peak memory added by the fit](../../../docs/competitive/evidence/memory-0.5.1/memory.png)

Every number is in [memory.csv](../../../docs/competitive/evidence/memory-0.5.1/memory.csv).
The competitive map is not changed by this.

## Where symbfitrs uses less

- **Total memory of a small job.** `import symbfitrs` and NumPy leave about 35 MiB resident,
  against about 71 MiB with SciPy's optimisers. For small fits and small queues that is nearly
  everything. Native rivals called from the same Python process also start at 35 MiB.
- **Against SciPy LM/TRF** on large mixtures (102 against 155 MiB at 1,000 parameters).
- **Small queues against a SciPy process pool** (18 against 30 MiB added, 4 workers).

## Where it uses more (MiB added by the fit)

| Workload | symbfitrs | Ceres | MINPACK | SciPy L-BFGS-B | specialist |
|---|---|---|---|---|---|
| Dense, 2,000 parameters | 856 | 303 | 127 (did not solve in 60 s) | 5 | |
| Exponential mixture, 1,000 parameters | 102 | 82 | 33 (did not solve) | 2 | 52 (our VarPro) |
| 4 parameters, 10 million points | 1,907 | 917 | 382 | under 1 | |
| 32 parameters, 1 million points | 1,289 | 757 | 488 | 237 | |
| Sparse peaks, 5,000 parameters | 5,219 (did not solve) | | | | 26 (SciPy sparse), 92 (Ceres sparse) |
| Queue: 16 fits of 500 parameters, 4 threads | 390 | 96 | 36 | | 174 (SciPy LM pool) |
| Queue: 64 fits of 100 parameters, 4 threads | 49 | 9 | 3 | | 26 (SciPy LM pool) |

`sparse/spline/p5000` did not return from symbfitrs within 15 minutes, although the fit had a
60 s budget.

## Why

From a heap profile (valgrind massif, unstripped build of 0.5.1) of a 4-parameter fit to 1 million
points and a dense 500-parameter fit:

- **The data is stored several times.** The Python binding copies it, each compiled tape holds
  another copy of the data columns, and the multistart path clones it.
- **Each tape holds whole columns** for every intermediate value, not blocks of rows.
- **Large fits build J'J from a transposed copy of J** (`blocked::tr_mul`).
- **Queues copy every job's data before the first fit starts** (`fit_many`).
- **Sparse models are solved as dense ones**, so memory grows with points × parameters.
- L-BFGS-B never forms J. Its kernel here streams the gradient in blocks, which is its best
  case; a hand-written NumPy gradient would hold temporaries.

## Worth fixing (savings are estimates from the profile, not measured)

1. `fit_many`: borrow or copy each job's data when it starts. About 30% on large queues.
2. Stop holding a copy of the data in every tape. About 15–20% on large fits.
3. J'J without the transposed copy. About 20% on large dense fits. Must be timed first.
4. Not now: a sparse solver and block-wise evaluation. Both are large pieces of work.

## Method

One fresh process per measurement on a 4-core cloud container (Intel Xeon 2.30 GHz, 16 GiB).
The child imports the solver, runs a tiny warm-up fit and loads the data, then resets the kernel's
peak counter. *Added* is the peak above that point: compiled model, solver workspace and any
copies. Rivals get exact derivatives from generated C kernels that do not use symbfitrs, loaded
after the reset. Our VarPro is a bare binary, so its footprint is its peak on a two-term problem.
`scipy_pool` sums proportional set size over forked workers. Single fits have a 60 s budget and
were measured once; queues three times (median). Small-fit queues use a 100 ms budget per fit.
Solved means a final MSE at most 1e-6 of the variance of `y`. Problems are noise-free and come
from the map's own generators. GSL and the `varpro` crate were not measured.

```sh
python -m bench.competitive.experiments.memory --out RUN
python -m bench.competitive.experiments.memory_report RUN docs/competitive/evidence/memory-0.5.1
```
