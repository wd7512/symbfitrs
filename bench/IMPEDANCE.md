# Measured impedance physics pilot (#228)

See [source attribution and data licence](fixtures/impedance/README.md).
The 3 independent measured spectra comprise 225 frequencies, or 450 real
observations. For every frequency we stack real and imaginary residuals
with identical residual multiplier 1/|Z_measured|. Loss is
sum(|Z_fit-Z_measured|^2 / |Z_measured|^2) / n_frequency.
With 2n stacked residuals and modulus weighting, mean((w*y)^2) = 0.5,
so the benchmark's mean_square normalisation gives exactly this objective.

Two battery curves each use six model orders (1, 2, 4, 6, 8, 10 RC terms).
The model is R0 + i*w*L + sum(Rk/(1+i*w*tauk)). We scale w by its maximum;
the fitted inductive coefficient therefore equals max(w)*L and the
relaxation time coordinate is log(max(w)*tauk). Fixed-time models have
k+2 linear coefficients and an independently computed weighted OLS
minimum; neither start uses that optimum. Free-time models have 2k+2
parameters with k+2 conditionally linear coefficients. They are competitive
loss problems, not parameter recovery. Coefficients are unconstrained,
as in linear KK fitting: this is a numerical benchmark, not a claim of
physically identifiable positive RC values.

The Bayreuth measured circuit has a capacitor parallel to a lossy
inductor, Z=(R+iwL)/(1+iwC(R+iwL)). R, L, C are positive via logs.
No certified parameters are assumed, and it belongs to the competitive bin.
The model is fully nonlinear. Starts are declared approximate values,
not certified component values.

Total: 12 fixed and 13 competitive problems, two starts each, 50 fits
per solver. Default pilot budgets 1–1000 ms; smoke uses 3 orders and
a 100 ms cap. These are optional research configs plus CI smoke,
not a panel change or default release sweep. Promotion belongs to the
separate panel v4 work. All three spectra are retained; duplicate frequencies,
nonfinite observations, zero impedance or nonpositive frequencies fail closed.
The original acquisition order is preserved. RNG consumption: fixed-start
Gaussian draws followed by free-start uniform draws per battery and order;
no random draws for the circuit. Both configurations pin the full 14 Python
baseline roster; the fitter adds the native baselines.

Preliminary full-precision prototype: independently implemented
reorthogonalised QR for fixed-time least squares and a deterministic
coordinate search over log relaxation times, profiling linear coefficients
at each evaluation. Both reference-instrument spectra were read directly
from their pinned source. Best achieved weighted loss (not certified for
free time):

| k | p free | Samsung fixed | Samsung free | LG fixed | LG free |
|---:|---:|---:|---:|---:|---:|
|1|4|0.00570788|0.00196109|0.00238599|0.00236276|
|2|6|0.00197734|0.000842323|0.00210448|0.000874176|
|4|10|0.00101070|0.000348059|0.000791735|0.000296193|
|6|14|0.000536818|0.000125904|0.000390637|0.000136096|
|8|18|0.000443082|0.0000967900|0.000263088|0.000125610|
|10|22|0.000396445|0.0000947199|0.000201328|0.000123154|

The same coordinate search on the RLC circuit gave loss 0.000315836.
This is feasibility evidence only, not symbfitrs or SciPy performance.
Run the actual package and native baselines before approving this PR.

```bash
uv run python -m bench run impedance --no-plot
uv run python -m bench run impedance --fitter --no-plot
```

## Hosted smoke evidence

[Run 49045163756](https://github.com/wd7512/symbfitrs/actions/runs/49045163756),
commit `b35c531e`: smoke passed. The impedance combined summary reports 13 problems,
676/676 scheduled records (26 starts per configuration, 26 configurations). This
count includes unsuccessful/unsupported outcomes, not 676 successful fits.
At 100 ms symbfitrs reached loose targets on 22/26 starts and strict on 21/26;
all 12 fixed-loss starts reached loose targets. The run predates #236; its
reference/competitive reporting is the existing harness, not the deferred new
reporting protocol. Full smoke artifact: [16647077300](https://github.com/wd7512/symbfitrs/actions/runs/49045163756/artifacts/16647077300).
