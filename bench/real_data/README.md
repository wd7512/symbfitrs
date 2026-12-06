# Real-data curve hypotheses (post-v0.2.0, report only)

From an environment containing the checked-out symbfitrs build and existing bench
dependencies:

```sh
mkdir -p results
uv run python -m bench.real_data > results/real-data.jsonl
uv run python -m bench.real_data --domain chemistry
uv run pytest -q tests/integration/test_real_data.py
```

This suite is **not** part of `bench run`, the default suite registry, the release
benchmark manifest or Tiers 1/2/3. It is deliberately a separate invocation:
a measured series has neither certified parameters nor a certified optimum.
No new solver configuration, thresholds, solved labels or gate decisions are
introduced. The fixtures total less than 20 KiB; loading is offline, with the
SHA-256 of each exact LF-terminated snapshot enforced in `cases.py`. The data
licenses below apply to the individual fixtures, independently of the
repository's code license.

## Sources and selection

* **Physics — Norfolk (Sewells Point, VA), NOAA/NOS/CO-OPS station 8638610.**
  Verified water heights, metres, hourly GMT/UTC, 2015-01-01 00:00 through
  2015-01-14 23:00 inclusive (336 rows); first 10 days train (240), last four
  days test (96). Direct [CO-OPS API](https://api.tidesandcurrents.noaa.gov/api/dev)
  access was blocked in the development environment, so this is an archived
  [Cornell course data copy](https://github.com/bee-envdata-cornell/hw03/blob/04ed102d678c439b452a74510ecc4a505483b740/data/norfolk-hourly-surge-2015.csv).
  [Course documentation](https://github.com/bee-envdata-cornell/hw03/blob/04ed102d678c439b452a74510ecc4a505483b740/hw03.qmd)
  identifies the station and Verified column. NOAA/CO-OPS
  [station](https://tidesandcurrents.noaa.gov/waterlevels.html?id=8638610)
  and [public-domain data terms](https://tidesandcurrents.noaa.gov/disclaimers.html).
  The archived CSV's SHA-256 is
  `f6f770942d6f49fe440c109a3963053205e9b9484f59b0a5e4c6568d7d805cc5`.
  Extract Date, Time (GMT), Verified (m) in the fixed interval, normalize dates
  to ISO UTC and drop both predictions and preliminary values. No gaps in
  that window. **The vertical datum is not named in the archived file**; the
  free offset absorbs the arbitrary height origin. Do not interpret the offset
  as a published tidal datum. Only federal observation values are redistributed,
  not the course's predictions or instructional material; the archive was not
  cross-checked against the live API. This is not official NOAA output or a
  navigational prediction.

* **Chemistry — 2-pentenenitrile**, CAS 13284-42-9. Cao, Y.; Liu, F.; Jiang, Z.;
  Li, T.; Tian, H.; Song, H.; Yao, S. (2025), *Vapor Pressure Measurement of
  2-Pentenenitrile and Vapor–Liquid Equilibrium for Its Mixtures with
  2-Methyl-3-Butenenitrile and 2-Methyl-2-Butenenitrile*, Processes 13(11), 3588,
  [doi:10.3390/pr13113588](https://www.mdpi.com/2227-9717/13/11/3588).
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), © 2025 authors.
  Transcribed Table 2's 26 experimental temperature (K) / pressure (kPa)
  pairs (298.5–401.4 K, 2.395–102.083 kPa), left then right block, increasing
  temperature; renamed columns and omitted calculated pressure and deviation.
  The paper reports standard uncertainties 0.1 K and 0.27 kPa. No missing
  values. Hold out zero-based rows 2, 7, 12, 17, 22 (5 interior temperatures,
  21 training); no published fit coefficients are used. These are independent
  measured data, **not** NIST Antoine-generated values, EOS reference samples,
  or the paper's predicted pressures. Log-space least squares is unweighted,
  not a metrological uncertainty fit.

* **Biology — Palmer Penguins.** Horst, A. M., Hill, A. P., & Gorman, K. B.
  (2020), *palmerpenguins: Palmer Archipelago (Antarctica) penguin data*,
  [package and CC0 notice](https://allisonhorst.github.io/palmerpenguins/),
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
  Original study: Gorman, Williams & Fraser (2014), PLoS ONE 9:e90081,
  [doi:10.1371/journal.pone.0090081](https://doi.org/10.1371/journal.pone.0090081).
  [Pinned source CSV](https://raw.githubusercontent.com/allisonhorst/palmerpenguins/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv),
  SHA-256 `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`.
  Select species, flipper length (mm) and body mass (g), preserving all 344
  source rows and their 1-based data-row numbers. Explicitly drop the two
  rows with missing mass or length before fitting; sex is not used, and
  missing sex alone is not a reason to drop a row. Within each species, in
  original row order, hold out every fifth retained row (indices 4, 9, ...):
  Adelie 121/30, Chinstrap 55/13, Gentoo 99/24 train/test. This is an
  illustrative association, not a causal or out-of-population validation.

* **Geography — Iceland population, World Bank WDI SP.POP.TOTL.**
  [Indicator/country page and CC BY 4.0 notice](https://data.worldbank.org/indicator/SP.POP.TOTL?locations=IS)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  World Bank compiles the series from UN, national statistical offices and
  Eurostat; these are published historical population estimates, not direct
  headcounts for every year. Direct API access was blocked; source is the
  WDI-derived [pinned DataHub CSV](https://raw.githubusercontent.com/datasets/population/89691a9bf36a2fb049eecedd6414d6324413d4c9/data/population.csv)
  ([source and PDDL package license](https://github.com/datasets/population/tree/89691a9bf36a2fb049eecedd6414d6324413d4c9)).
  SHA-256 `6d7c008acfdb28e920e268b10a15e64839d4308c3e24d767e84635e5a5e895f6`.
  Extract ISL, years 1980–2020, keep year and population, 41 complete rows.
  Train 1980–2010 (31), hold out 2011–2020 (10); snapshot values may differ from
  future WDI revisions. No claim of carrying capacity or general forecasting
  accuracy.

Source copies were accessed 2026-12-06. All snapshots represent transformed
extracts, not official agency datasets; original values are preserved. No
existing benchmark configuration or case ID was reused.

## Hypotheses and initial conditions

| Domain | Feature / response | Expressions and starts |
| --- | --- | --- |
| Physics | x = hours since 2015-01-01 00:00 UTC; y = height (m) | Offset + M2 cosine and sine; add K1 cosine and sine. Fixed angular speeds are 28.9841042 and 15.0410686 degrees/hour (converted to rad/hour), from [NOAA constituent reference](https://opendap.co-ops.nos.noaa.gov/axis/webservices/harmonicconstituents/samples/client.html). Start offset = training mean, each harmonic coefficient 0.1 m. |
| Chemistry | x = T / 300 K, y = ln(P / kPa) | Clausius–Clapeyron a−b/x ([15,13]); Antoine a−b/(x+c) ([15,13,0]). Dimensionless x; physical temperature-scale B and C are 300b and 300c K. No fitted pressure-space comparator because objectives would differ. |
| Biology | x = L / 200 mm, y = mass (kg) | a+b(x−1) vs a·x^b. Both start [training mean mass, 1]; separate fits per species. |
| Geography | x = decades from 1980, y = thousands of people | a+b·x (first training population, 10) vs a·exp(b·x) (first training population, 0.05). Exponential/log-linear shape fitted in the same population-space objective as linear, not log-transformed residuals. |

Use the same 25 ms per-fit budget as the benchmark deadline, one start, no
solver-specific tuning. Each model also has the same simple constant comparator
(the training mean); it is evaluated only on held-out rows. The report uses
existing `Problem`, `SymbolicModel` and symbolic export conventions, but never
sets a reference loss or truth. All fits are through the public package API.
Wall milliseconds include compile+fit; Rust milliseconds use the solver's
reported fit time. Neither includes data loading, preprocessing, symbolic
export or scoring. This is a smoke report, not a robust timing comparison.

JSON lines include finite validity (not convergence or quality gates), solver
status, package version, expression/parameter order and start, row counts,
loss, fitted parameters, training and held-out SSE/RMSE/R², and held-out mean
comparator metrics. R² uses each partition's own mean, and can be negative;
null if undefined. Residual units are stated in each record. Do not compare
raw residual magnitudes across domains. Holdout results describe these fixed
partitions only, not a general physical law, causal inference, or certified
minimum. No claim of a best solver follows from these cases.
