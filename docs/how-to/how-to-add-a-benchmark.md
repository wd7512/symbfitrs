# How to Add a Benchmark

A benchmark suite here is a loader that turns published measured data into
`Problem`s, plus the config, docs, and tests that make it reproducible. New
empirical suites land as **opt-in pilots first** (soil retention, E. coli
growth) and only earn their way into smoke, charts, or the gate panel through
the promotion ladder at the end. These notes distil what the first two
empirical suites (Hohenbrink soil retention #229, E. coli growth #230) taught.

## 1. Source, licence, and data provenance

- Verify the licence from the repository's rights metadata, not by assumption:
  the E. coli paper itself is CC BY-NC-ND while its Figshare dataset is
  CC BY 4.0 (per DataCite). State which licence covers the *data*.
- Prefer the original measured files. Never substitute published model
  predictions (e.g. `HydCurves.csv`) for measurements, and never import the
  source's fitted parameters as ground truth.
- Pin the **original source bytes** by SHA-256 and verify fail-closed before
  parsing. If you derive an artifact (e.g. an `.npz` converted from
  workbooks), pinning serialized bytes is brittle across library versions:
  either hash the canonical content, or record the prepared digest in the
  validation manifest and say explicitly that only the sources are pinned.
- Data lives in gitignored `data/external/...`; nothing is redistributed by
  the repo unless that is a deliberate, documented decision.
- After the one-time download/fetch, the benchmark run itself must work
  fully offline. Decide consciously between the two precedents: bundled
  verified fixtures restored by `bench.prepare`, or an explicit fetcher
  script (`bench/fetch_ecoli.py`, like `fetch_sagefit`). A fetcher must
  anchor output paths to the repo root, not the caller's CWD.

## 2. Loader contract

- Validate archive structure before use, and name which check failed
  (length mismatches, duplicate labels, offset spans) — a bare
  "invalid archive" wastes debugging time. Guard empty-index edge cases so
  structural failures raise `ValueError`, not `IndexError`.
- Missing-file errors must point at the *actual* instructions for that suite.
  Keep one docs home per suite and make sure the pointer matches it.
- Filter to finite points; eligibility is your documented choice (e.g. at
  least eight distinct x values and non-constant y). State it, test it, and
  report raw → eligible → sampled counts in validation.
- Decide the duplicate-x policy explicitly: retaining duplicates double-
  weights them in MSE. Either deduplicate or document retention.
- Sort points stably by x after any filtering; keep per-point metadata
  (instrument, condition) aligned through the sort if weighting or sampling
  needs it.
- Keep the loader free of network and optional-dependency imports so its
  tests run in CI. Put download/parse conversion behind a pure function
  (e.g. `build_archive(meta, frames)`) that tests can feed synthetic
  DataFrames — the network fetch is the only untested seam, and that is
  acceptable if everything downstream of it is tested.

## 3. Sampling and problems

- Sample deterministically from the config seed, and write down the RNG
  consumption order (choice, then per-group picks): changing it changes
  which curves are sampled and invalidates prior validation evidence.
- Stratify by the experimental unit that matters (one replicate per
  condition for E. coli; sampled sample IDs for soil) rather than raw rows.
  Report composition (per round/instrument) — eligibility rules can silently
  include no-growth or decreasing trajectories; that may be fine diversity,
  but say so.
- Make the cap semantics explicit: an uncappable-by-`None` limit (soil) or a
  plain integer (E. coli) are both precedented; pick one deliberately.
- Record condition/round/instrument in problem tags. It costs nothing and
  every later analysis (charts, weighting, promotion) wants it.

## 4. Equations, starts, and objective

- Verify each equation numerically against its textbook form in tests
  (inflection value and location, limits at ±∞, monotonicity), not just
  "loss is finite at the start". Check wild-parameter behaviour saturates
  finitely rather than NaN.
- Derive estimate starts from **each model's own inflection definition**,
  scale-aware (relative to the observed x-span, not an absolute "+1").
  A shared mid-height heuristic is the logistic inflection but systematically
  late for Gompertz (by 0.37/k) — either adjust per model or document the
  shared-start choice. Keep starts identical across solvers.
- Declare conditionally linear parameters explicitly; they change which
  solvers can exploit separability, so reviewers should see them.
- State the objective in one honest sentence: response as published or
  transformed, weighted or not, and what the source paper did differently.
  Soil retention weights WP4 dewpoint points 10× by term weight (residual
  multiplier √10, since bench weights multiply residuals) because they are
  ~1% of rows; E. coli instead samples one replicate per condition. If you
  adopt a paper weight factor, define whether it is a term weight or a
  residual multiplier.
- References from empirical data are **best-found losses**, not certified
  minima and not parameter recovery. Published fits from the source are a
  sanity reference at most: they were usually optimised under a different
  objective (joint, weighted, bounded, often global optimizers), so beating
  their retention MSE with your simpler objective is expected and proves
  little.

## 5. Registration (the opt-in guarantee)

A new suite touches, at minimum:

- the dataset class in `bench/experiment.py` (discriminated union **and**
  `PATH_DATASETS`, so relative data paths resolve),
- the builder map in `bench/suites/__init__.py`,
- a top-level config in `bench/configs/` (budgets/targets/deadline copied
  from the nearest sibling suite unless you justify otherwise),
- docs where the other suites' data live (canonical: a section in
  `bench/fixtures/README.md`),
- a `.github/changes/<slug>.md` fragment.

Then verify the negative: smoke globs `bench/configs/smoke/*.toml`, charts
use a hardcoded `SUITES` list, and the gate workload enumerates suites
explicitly — a top-level config must appear in **none** of them for a pilot.
Grep for the nearest existing suite's kind string to find every enumeration
site before assuming.

## 6. Minimum test bar

Mirror the soil suite's tests: eligibility inclusions/exclusions, format
dialect handling, every loader error path, cap behaviour, determinism under
a fixed seed, textbook equation numerics, finite losses at both starts, and
weighting semantics if weighted. Synthetic fixtures only — CI never
downloads the real data, which is exactly why the validation run (§7)
exists. Fetcher conversion logic gets synthetic-DataFrame tests; only the
network call itself stays untested.

## 7. Validation evidence (before marking ready)

- Run the fetcher/loader on the **real** data and both runners
  (`bench run <suite>` and `--fitter`) at the exact commit proposed for
  merge. Report: raw labels/points, eligible curves/conditions/points,
  sampled problems/fits, and per-round or per-instrument composition.
- Link the hosted run and its artifact from the PR body. Follow-up commits
  after validation must be non-numeric (formatting, docs, error messages) or
  the run must be repeated — say which, explicitly.
- Note honestly which solvers the local machine could not build (e.g. GSL/
  Ceres headers absent on macOS) and cover them on the hosted runner.
- Keep the PR draft until the above exists; ready-for-review means the
  evidence is linked, not promised.

## 8. Promotion ladder (follow-up PRs, each owner-approved)

1. **Prepare + smoke:** bundle the data as a verified fixture in
   `bench/fixtures/` with a `bench/prepare.py` digest (offline restore in
   CI), and add a tiny `bench/configs/smoke/<suite>.toml` (a few curves,
   short budgets). The smoke workflow picks it up by glob.
2. **Release charts:** add the suite name to the charts workflow's `SUITES`
   (and `THREAD_SUITES` only if thread scaling is wanted).
3. **Gate panel:** add a compact config under `bench/configs/compact/`,
   include it in `bench/gate/workload.py`, and recalibrate/pin a new panel
   version following [How to Change the Panel](how-to-change-the-panel.md).
   Revisit weighting and eligibility at this step: gate-grade suites need
   stable references, and best-found references move when solvers improve.

Until a suite climbs a rung, it is a pilot: opt-in, manually fetched, and
evidence lives in its PR, not in CI.
