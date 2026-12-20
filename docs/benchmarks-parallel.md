# Parallel fits

symbfitrs 0.4.0 from PyPI, on the same hosted `ubuntu-24.04` runner (AMD EPYC 7763, four
vCPUs on 2 physical cores with 2 threads each) as the [main benchmark charts](../README.md#benchmarks), from
`benchmark-charts` [run 50530858589](https://github.com/wd7512/symbfitrs/actions/runs/50530858589).
The README keeps the single-thread comparison; parallel scaling lives here.

Share of problems symbfitrs brings to the strict target with 1 to 5 fits running at once,
over the four single-expression suites. Each cap is an independent call, and each problem
counts once against its own objective:

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-threads-dark.png"><img alt="Share of problems symbfitrs solves to the strict target against the time limit per fit, with 1 to 5 fits running at once on four vCPUs: one at a time 32% at 1 ms, 46% at 5 ms, 62% at 10 ms and 82% at 25 ms; two at once is the same; five at once 30%, 40%, 46% and 66%" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-threads-light.png"></picture>

Two fits at once lose almost nothing (at most 0.4 points), since the runner has two physical cores. From the third on,
fits share cores through SMT, and the fifth oversubscribes the vCPUs. The time limits are
per fit in wall-clock time, so a shared core leaves each fit less compute before its limit.

## Queue throughput

Speed-up in clearing a queue of 1,123 fits, 100 ms budget per fit. The runner exposed 4 vCPUs
as 2 physical cores with 2 threads each, recorded in the same sweep: scaling is near-linear to 2
workers, and the third to fifth workers share cores through SMT.

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-dark.png"><img alt="Speed-up in clearing a queue of 1,123 fits on a runner with 2 physical cores and 4 hardware threads, with 1 to 5 workers: 2.00x with 2 workers, 2.36x with 3, 2.78x with 4 and 2.97x with 5; wall time 13.2 s with one worker, 4.4 s with five" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-light.png"></picture>

## Method

- **Parallel chart:** rerun through the package on the four single-expression suites (NIST,
  FitBenchmarking, synthetic and Stringer; not MGH), with 1 to 5 fits running at once and
  independent calls at 1, 5, 10 and 25 ms. Drawn by `python -m bench.headline`. The runner exposed 4 vCPUs on 2 physical cores (2 threads per core),
  recorded in the sweep: from the third worker on, fits share cores, and the fifth oversubscribes the vCPUs.
- **Machine and versions:** the runner CPU and library versions are recorded in
  [`benchmark-manifest.json`](benchmark-manifest.json). Hosted runners vary in CPU, so
  absolute times move between sweeps; the comparison between solver counts in one sweep is
  what the charts show.
- **Reproduce:** dispatch `.github/workflows/benchmark-charts.yml` (see the README's
  Reproduce section); it rebuilds all charts, including these.
