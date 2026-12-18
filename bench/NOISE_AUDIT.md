# Noise-robustness audit (synthetic)

Both existing synthetic systems are noise-free: the gate panel targets loss
`1e-16`, and `synthetic_scale` sets `ref_loss = 0.0`. This opt-in suite crosses
the gate's eight equation families with explicit noise bins to measure
robustness to observation noise, with **Cauchy vs Gaussian** as the headline
contrast.

## Grid

- **Equation families** (same expressions and parameter sampling as the gate's
  `_synthetic` / `_multivariate`, `bench/gate/workload.py`): `linear`, `exp`,
  `gaussian`, `rational`, `damped`, `sigmoid`, `power`, `multi`
  (`a*x + b*y + c*tanh(k*z)`). `x` is `linspace(0.05, 2.0, m)` for 1-D families
  and `uniform(-1, 1)` for `multi`; true parameters are `uniform(0.3, 1.7)`;
  the single `near` start is `theta_true * uniform(0.87, 1.13)`.
- **Noise types:** `none`, `gaussian`, `cauchy`.
- **Scales:** relative to the clean signal RMS, `rms(f) = sqrt(mean(f^2))`:
  `y = f(x; theta_true) + scale * rms(f) * eps`, with `eps ~ N(0, 1)` for
  Gaussian and `eps ~ standard Cauchy` for Cauchy (so the Cauchy scale parameter
  is `gamma = scale * rms(f)`). The `none` baseline appears once per family
  (scale is not applicable).
- **Sizes:** `m = 42, 128, 512` observations, one curve (seeded RNG) per cell and
  size by default.

Default config (`bench/configs/noise_audit.toml`): 8 families x (1 none +
2 noises x 2 scales) x 3 sizes = 120 problems.

## Reference semantics (#235/#236)

Under noise there is no zero-loss minimum, so every problem uses
`ref_mode = "given"` with:

- `ref_loss = loss_at(theta_true)` on the noisy observations, and
- `ref_params = theta_true`.

Reports therefore show both **loss-to-reference** (success targets) and
**parameter recovery** (LRE table and `tag_noise` / `tag_family` / `tag_scale`
breakdowns). Note that the squared-error least-squares optimum on finite noisy
data need not be at `theta_true`; Cauchy's heavy tails are expected to expose
the limits of squared-error fitting. That is a finding, not a fixture bug.

## Run

```sh
env -u PYTHONPATH uv run python -m bench run noise_audit --no-plot
env -u PYTHONPATH uv run python -m bench run noise_audit --fitter --no-plot
```
