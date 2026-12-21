# Panel v7: noisy fits at the strict tolerance

Panel v6 times noisy fits but scores their parameters to 1e-4. A fit that stops
on a flat loss while its parameters are still moving passes that, so the gate
couldn't see a change to when noisy fits stop. Panel v7 scores such fits at the
[noise audit](../../bench/NOISE_AUDIT.md)'s strict recovery target, 1e-6.

## Selection rule

The rule uses only the released 0.4.0 wheel. No candidate build enters it.

1. **Pool:** every noise-audit case that panel v6 treats as eligible (Gaussian,
   uniform, Laplace or multiplicative noise, screened optimum), at its near
   start: 273 cases, scored at 1e-6.
2. **Frontier:** every pool case the release misses in all three
   [evidence runs](panel-v7-evidence.json) while finishing within 25% of the
   budget: 28 cases. This is the standard frontier rule, with no cap.
3. **STC:** every tenth of those, as for any frontier addition: 3 cases.

The release solves the other 245. They aren't added. Under the standard rule
they would be timed panel cases, which changes the timing mix enough to need a
new calibration.

The timed panel, repeats and thresholds are unchanged, so no recalibration is
needed, as for [panel v5](panel-v5.md).

| Stage | Timed (v6 and v7) | v6 frontier | v7 frontier |
|---|---:|---:|---:|
| STC | 122 | 24 | 27 |
| LTC | 1,064 | 239 | 267 |

## What it protects

A frontier case counts in S, and S may not fall in any mode. A change that loses
some of these cases while gaining as many elsewhere would still pass.

## Reproduction

```sh
python -m bench.gate.panel build-settle docs/calibration/panel-v7-evidence.json --source 'symbfitrs 0.4.0 PyPI, local Linux x86_64'
python -m bench.gate.panel evidence --workload settle --python /path/to/release/bin/python --runs 3 --out fresh.json
```
