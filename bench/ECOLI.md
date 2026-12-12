# E. coli measured growth (optional)

Source: [Bacterial growth profiles across one-thousand chemical-defined media, version 1](https://doi.org/10.6084/m9.figshare.28342064.v1).
DataCite identifies the licence as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Source inspection](https://github.com/wd7512/symbfitrs/actions/runs/49022768795) verified the nine published workbooks.
Only the seven original growth sheets and the condition metadata sheet are used; the published fitted growth parameter workbook is excluded.
No source or derived data are bundled.

```bash
uv run --with openpyxl==3.1.5 python -m bench.fetch_ecoli
uv run python -m bench run ecoli_growth --no-plot
uv run python -m bench run ecoli_growth --fitter --no-plot
```

The fetcher verifies source SHA-256 digests before reading. Time is in hours and response is the measured optical density as published. Missing/nonfinite points are omitted; curves need eight distinct finite times and nonconstant responses. Sampling selects up to 100 distinct condition IDs with seed 42, and one eligible measured replicate from each selected condition. This avoids duplicate condition IDs within the pilot, but is not a held-out train/test split. No smoothing, rescaling, or published fit parameters are used. Logistic and Gompertz models have conditionally linear baseline and amplitude, log-rate, and time-shift; two common initialisations per curve. Unweighted MSE, best-found references, not certified minima. No calibrated gate or default release sweep changes. Actual eligible counts and runner results are pending validation.
