# Paired synthetic benchmarks

The standard chart sweep includes `noise_audit` alongside the noise-free
`synthetic_scale` parameter-count sweep. [Panel v6](../docs/calibration/panel-v6.md)
uses a compact sample of these same noisy observations.

## What varies

The grid has 396 problems. Each of 12 families at 42, 128 and 512 observations
has one clean control and five perturbations at 1% and 10%. Within each group
the abscissas, generating parameters and start are identical. Each noise law
uses a separate seeded stream and the same draw at both scales.

The original eight families cover polynomial, exponential, Gaussian, rational,
damped sine, sigmoid, power and multivariate tanh fits. The four additions
exercise logarithmic curvature, Lorentzian peak tails, two exchangeable
exponential decays and periodic phase/frequency ambiguity. See
[the equations](suites/noise_audit.py) for the parameter order.

For clean signal f, RMS R and relative scale s, add the following perturbation.

| Law | Added value | What it exercises |
|---|---|---|
| Gaussian | s R times a standard normal | Constant variance |
| Cauchy | s R times a standard Cauchy | Extreme outliers, undefined variance |
| Uniform | s R times a uniform draw on ±√3 | Bounded errors |
| Laplace | s R times a Laplace draw with scale 1/√2 | Heavy tails with finite variance |
| Multiplicative | s f times a standard normal | Signal-dependent variance |

## Reading results

The given reference is normalized loss at the generating parameters on the
observed data. A lower loss counts as success. A finite noisy sample generally
moves the least-squares optimum away from the generator. Read parameter
recovery (LRE) alongside loss, especially for Cauchy outliers and exchangeable
decay terms where swapping both terms preserves the curve.

Run either path locally with the standard settings.

```sh
uv run python -m bench run noise_audit --no-plot
uv run python -m bench run noise_audit --fitter --no-plot
```
