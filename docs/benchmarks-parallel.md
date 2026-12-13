# Parallel fits and queue throughput

symbfitrs 0.3.4 from PyPI, on the same hosted `ubuntu-24.04` runner (Intel Xeon 6975P-C, four
CPUs) as the [main benchmark charts](../README.md#benchmarks), from
`benchmark-charts` run 49136227010. The main README keeps the single-thread data profile; the
parallel scaling lives here.

Share of fits reaching the target against time per fit with 1 to 5 fits running in parallel,
mean of the four single-expression suites:

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-threads-dark.png"><img alt="Share of symbfitrs fits reaching the target against time per fit with 1 to 5 fits running in parallel, mean of four suites: 86% at 1 ms, 99% at 5 ms and 100% at 25 ms with one at a time; 81%, 96% and 100% with five in parallel on four CPUs" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-threads-light.png"></picture>

Speed-up in clearing a queue of 1,123 fits, 100 ms budget per fit:

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-dark.png"><img alt="Speed-up in clearing a queue of 1,123 fits with 1 to 5 workers: 1.99x with 2 workers, 2.41x with 3, 2.83x with 4 and 2.99x with 5; wall time 10.9 s with one worker, 3.6 s with five" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-throughput-light.png"></picture>

## Method

- **Parallel charts:** rerun through the package on the four single-expression suites (not
  MGH); the queue uses a 100 ms budget per fit, and every fit that settles on its own gives
  the same loss at every worker count.
- **Machine and versions:** the runner CPU and library versions are recorded in
  [`benchmark-manifest.json`](benchmark-manifest.json). Hosted runners vary in CPU, so
  absolute times move between sweeps; the comparison between solver counts in one sweep is
  what the charts show.
- **Reproduce:** dispatch `.github/workflows/benchmark-charts.yml` (see the README's
  Reproduce section); it rebuilds all charts, including these.
