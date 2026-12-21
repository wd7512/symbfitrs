# Paired synthetic benchmarks

The standard chart sweep includes `noise_audit` alongside the noise-free
`synthetic_scale` parameter-count sweep. [Panel v7](../docs/calibration/panel-v7.md) adds strict-tolerance noisy fits to the gate's frontier.
[Panel v6](../docs/calibration/panel-v6.md)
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

Each clean control is scored as [recovery](../docs/benchmarks.md#recovery) of its
generator. A noisy sample moves the least-squares optimum away from the generator,
by roughly σ(JᵀJ)^(-1/2): about 1/√n with the noise width σ. The generator is therefore
not the right target. Even its loss gets looser as noise grows, since it exceeds the
optimum's by about σ²p/n on average.

Each noisy case is instead scored as recovery of the sample's own least-squares optimum.
A deterministic Levenberg–Marquardt polish finds it, starting from the generator.
A fit that reaches it has done all least squares can do with that sample. The
optimum is kept only when the polish reaches a stationary point and passes the same
conditioning check as the synthetic mixtures. Otherwise the case falls back to best
found, because no stable optimum exists to recover. At the standard settings 30 of
360 noisy cases fall back, 19 of them Cauchy. Losses below the optimum cannot occur
near it, so the scorer never rewards fitting noise beyond it.

Cauchy noise has infinite variance, so least squares gains nothing from more data.
Its cases are reported but not gated. The report adds a non-gating
`noise_diagnostics.csv` at the final cap. For each fit it gives the worst error against
the generating parameters, the RMS distance to the clean curve relative to the
signal, and whether the fit beat the stored optimum, which can only happen in
another basin.

Run either path locally with the standard settings.

```sh
uv run python -m bench run noise_audit --no-plot
uv run python -m bench run noise_audit --fitter --no-plot
```
