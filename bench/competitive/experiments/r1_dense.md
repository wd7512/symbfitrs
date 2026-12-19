# R1 — Is the large-dense loss to L-BFGS structural?

Hypothesis (from `docs/competitive/methodology.md`, #291): at p >= 250, L-BFGS-B
reaches absolute MSE <= 1e-12 at least 5x faster than symbfitrs on at least 3 of
4 dense families, seeds pooled. This script only measures; draw no conclusion
until the full grid runs on an idle machine.

## Design

- Families (noise-free, y = predict(truth), reference MSE = 0): `tanh_sin` (pilot family, zero start), `exp_mixture` and `coupled_tanh` (`synthetic.py` conventions, near start scale 0.05), and `rational` = (A u)/(1+(A v)^2), A (n,p/2) ~ N(0,1)/sqrt(p/2), near start sd 0.3 (zero start is a saddle). Exact definitions are in `family_notes` in meta.json.
- Grid: p in {50,100,250,500,1000,2000}, n=4p, plus 16p/64p for p<=500; seeds 0..4 (280 problems x 6 solvers = 1680 fits). Cap 60 s/fit (parent kill 120 s), loose MSE 1e-8, strict 1e-12.
- Solvers: symbfitrs (`fit_with_history`, pilot-style history shift), SciPy L-BFGS-B/LM/TRF, Ceres LM via pyceres (DENSE_QR), SARAH (port of pilot `scale_pilot.py`). Every baseline gets residuals/derivatives from the same compiled symbfitrs model (`model.predict`/`model.jacobian`): interface "Python, symbfitrs-compiled derivatives" in meta.json. Threads pinned to 1.
- Fresh subprocess per fit under `/usr/bin/time -f peak_rss_kib=%M`; time-to-target from best-so-far history; setup (compile+data+solver imports) untimed, recorded as `setup_ms`.

## How to run

```
uv run --no-sync python -m bench.competitive.experiments.r1_dense --out DIR          # full grid
uv run --no-sync python -m bench.competitive.experiments.r1_dense --out DIR --quick  # smoke: p=50, 2 families, 1 seed
```

Writes `DIR/cases.csv` (suite `r1_dense`) and `DIR/meta.json`; prints a summary.

## Smoke result (execution check only — not a result)

`--quick` on one core (`taskset -c 0`), 2026-12-18: 12/12 fits `ran` in 11.8 s
wall. Median strict time-to-target: symbfitrs ~1 ms, L-BFGS-B ~28 ms, LM ~6 ms,
TRF ~11 ms, Ceres ~16 ms, SARAH ~2254 ms (1/2 hits: fixed pilot step size did
not reach 1e-8 on `exp_mixture`). Peak RSS 37-74 MiB. p=50 only: says nothing
about p >= 250.

## Estimated full-run time

Count-scaled from smoke wall: 1652 s (~0.5 h) — a lower bound, since large-p/n
fits cost far more and some solvers may hit the cap (worst case 1680x60 s
= 28 h, in meta.json). The 60 s cap was kept (estimate < 4 h); before launching,
time one p=250 and p=500 fit per solver and re-estimate, lowering the cap or
trimming the grid if large fits routinely hit it.

## Limitations / caveats

- Baselines pay Python predict/Jacobian call overhead through the compiled model, unlike the pilot's hand-vectorised derivatives — not comparable with pilot-0.3.4 timings, by design (same-expression rule).
- SARAH's pilot `lr=0.05*p` is fixed for all families, untuned per family.
- symbfitrs hit times get the pilot's conservative shift (elapsed - last history time), slightly favouring baselines.
- `exp_mixture` near starts are unclipped (as in `synthetic.py`); a rate can go slightly negative, finite on x in [0,1].
- symbfitrs may variable-project detected linear parameters (mixture amplitudes, rational u); baselines solve all parameters jointly. Intrinsic asymmetry.
- RSS is whole-process (interpreter+imports+data+model). Where `/usr/bin/time` is absent (smoke sandbox) the child reports its own `ru_maxrss` instead; see `rss_method` in meta.json.
