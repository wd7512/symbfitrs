# Corporate investment panel smooth-transition regression (observational pilot)

Historical **observational** economic panel data, not a controlled experiment
(labelled as such per #228). Source: Hansen (1999), *Threshold effects in
non-dynamic panels*, replication archive
<https://users.ssc.wisc.edu/~behansen/progs/joe_99.html> (`joe_99m.zip`,
SHA-256-pinned in `bench/fetch_pstr.py`); the file derives from Hall & Hall's
pstar.dat investment data. **Rights caveat:** the archive states no data
licence, so no permissive reuse right is claimed and nothing is redistributed
by this repository — `uv run python -m bench.fetch_pstr` downloads the pinned
archive to the caller's machine and converts `invest.txt` locally into
`data/external/pstr_investment/panel.csv` (gitignored). Treat this pilot like
the noncommercial Stringer suite: opt-in, fetched, never bundled. The authors
provide the data for replication, but that is not a permissive licence:
written permission will be sought before this suite is promoted into any
publicly distributed benchmark, and until then the implementation is retained
as a segregated research pilot only. The PSTR R-package (GPL) Hansen99 dataset
is *not* used.

## Panel construction (deterministic, in the loader)

565 firms × 15 years (1973–1987) complete cases in the source; analysis years
1974–1987 (one lag): 7,910 rows. Response `inva` (investment/assets);
regressors are 13 year dummies (1975–1987) plus one-year-lagged Tobin's Q,
long-term debt/assets and cash-flow/assets (16 linear slopes); transition
variable is lagged Tobin's Q with the three lagged financials carrying
regime slopes. This follows the PSTR vignette specification
(González, Teräsvirta & van Dijk 2005) except that the vignette's fourth
financial covariate (`sales`, from the packaged Hansen99 data) is absent from
the original archive and is omitted — documented deviation, parameter counts
are 16 (linear) / 21 (one-transition smooth, 19 conditionally linear), not
the vignette's 17/23. Firm intercepts are profiled out by the within
transformation and are not counted in p.

## Exact native-compatible objective

For a balanced T-period panel, Helmert contrast rows `H` scaled by
sqrt((T-1)/T) make the contrast MSE equal the original within-transformed
MSE at every parameter vector, including the logistic gate applied *after*
within transformation of the multiplied design (demeaning first, then
multiplying, would be a different model). `contrast_model` encodes this
row-wise with preweighted covariates, so both runners (baselines and native
fitter) evaluate the identical objective; native prediction/Jacobian parity
and MSE equivalence are tested synthetically.

## Sampling, starts, validation

Firms are partitioned into 8 deterministic folds (one seeded permutation over
sorted firm IDs): 16 problems (linear + smooth per fold), m ≈ 923 contrast
residuals each, 2 starts → 32 fits per solver. Shared starts across solvers:
linear coefficients from within-OLS; smooth starts solve *all* linear
coefficients by conditional OLS at their gate (zero regime coefficients
would make the (s, c) Jacobian columns vanish), with estimate
`s = log(1/IQR(q))`, `c = median(q)` and far start a 4× smoother gate at
the first quartile. Unweighted MSE in raw units. References follow the
#235 classification: the eight linear problems are *reference optimisation*
(the within-OLS solution is their exact computable minimum, supplied as a
fixed `given` reference), while the eight smooth problems are *competitive
optimisation* against a best-found reference -- validation tables report
the two groups separately and never pooled. Run
`uv run python -m bench run pstr_investment --no-plot` and `--fitter` after
fetching; see PR #233 for validation tables. No solver, gate, smoke or chart
changes; the PSTR paper's two-threshold sharp specification of Hansen (1999)
is not reproduced.

**Panel-v4 candidate (fetched-only, experiment branch).** The consolidated
panel-v4 upgrade evaluates this suite for gate eligibility alongside the other
empirical suites, but the licensing position above is unchanged and still
outstanding: the archive states no licence, redistribution permission has not
been sought/granted, and the data are **not bundled** in this repository or in
any fixture. Gate/smoke/chart jobs on the experiment branch fetch the
SHA-256-pinned archive in-job (`bench.fetch_pstr`, fail-closed) and convert it
locally; the converted panel never enters git. Promotion into any publicly
distributed benchmark (bundled fixture, release charts artifact containing the
data, or a distributed panel naming redistributed cases) remains blocked until
written permission from the rights holders is obtained — the repository owner
is contacting them separately. Until then this suite's panel-vs-pilot status
must be read as "measured fetched-only; eligibility evaluated, distribution
pending permission".
