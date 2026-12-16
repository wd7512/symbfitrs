# Parallel fits

symbfitrs 0.3.4 from PyPI, on the same hosted `ubuntu-24.04` runner (Intel Xeon 6975P-C, four
vCPUs on 2 physical cores with 2 threads each) as the [main benchmark charts](../README.md#benchmarks), from
`benchmark-charts` run 49693735510. The main README keeps the single-thread data profile; the
parallel scaling lives here.

Share of fits reaching the target against time per fit with 1 to 5 fits running in parallel,
mean of the four single-expression suites:

<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-threads-dark.png"><img alt="Share of symbfitrs fits reaching the target against time per fit with 1 to 5 fits running in parallel, mean of four suites: 86% at 1 ms, 99% at 5 ms and 100% at 25 ms with one at a time; 81%, 96% and 100% with five in parallel on four vCPUs" src="https://raw.githubusercontent.com/wd7512/symbfitrs/dev/docs/benchmark-threads-light.png"></picture>

## Method

- **Parallel chart:** rerun through the package on the four single-expression suites (not
  MGH), with 1 to 5 fits running at once. The runner exposed 4 vCPUs on 2 physical cores (2 threads per core),
  recorded in the sweep: from the third worker on, fits share cores, and the fifth oversubscribes the vCPUs.
- **Machine and versions:** the runner CPU and library versions are recorded in
  [`benchmark-manifest.json`](benchmark-manifest.json). Hosted runners vary in CPU, so
  absolute times move between sweeps; the comparison between solver counts in one sweep is
  what the charts show.
- **Reproduce:** dispatch `.github/workflows/benchmark-charts.yml` (see the README's
  Reproduce section); it rebuilds all charts, including these.
