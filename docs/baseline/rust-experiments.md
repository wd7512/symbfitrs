# Rust optimiser experiments

The reference remains `auto` (VarPro+LM with structural exceptions). New code is
opt-in under `exp_*`. Use the frozen dev gate (552 cases in 49 `suite/model`
families), leave test and rank untouched while exploring, and score suite-average
success at 5 ms first. A candidate needs +1 percentage point or 10% lower time
to target at equal success before final evaluation. Compare paired times on
cases both policies solve; also report rescues and losses.

| Version | Hypothesis | Result |
|---|---|---|
| V0, `auto` | Project eligible linear parameters and solve the nonlinear problem with LM. | 85.98% at 5 ms on `dev_20261126-132143`. |
| V1, `auto_lm` / `auto_gn_lm` | A full-space restart after convergence rescues projected misses. | Both +0.3 pp at 5 ms; median fit 7.03/6.70 ms vs 2.24 ms. At 5 ms the only gain was MGH. Not accepted. |
| R1, static clustering | Nearby equations in cheap structural features can share a solver. | Three clusters: −2.48 pp; five clusters: −2.98 pp on unseen dev families. Not accepted. |
| R2, guarded static threshold | A single cheap switch that wins across training families might generalise better than clusters. | −0.67 pp; four losses and no rescues. |
| R3, guarded probe threshold | Check initial conditioning, rank deficiency and GN step quality before picking a solver. | No change in success; 67.1% slower on shared hits including probe cost. |
| V2, `exp_v2_early` / `exp_v2_early_gn_lm` | A projected relative loss tolerance of `1e-8` lets a fit finish earlier or hand off earlier. An early-stop-only control isolates the fallback's effect. | Early stop alone −0.6 pp. Early stop + restart +0.7–0.8 pp, with SAGE-Fit +6.3 pp but NIST −3.8 pp. |
| V3, `exp_v3_reuse` | Take ownership of the full-rank projection basis instead of copying it, and reuse the parameter buffer in Jacobian evaluation. Rank-deficient projection retains the reference path. | Identical 5 ms success; paired time to target 4.2–4.7% lower. All 518 fits completed by both had exactly matching final losses in each repeat. |
| V4, `exp_v4_phase_restart` / `exp_v4_phase_warm` | Cap VarPro+LM at 2 ms, then try full-space GN→LM from the original or best point when the first phase hits its cap, stalls, or fails. | Original restart +0.9 pp in three runs; warm restart −0.3 to −0.5 pp. |
| V5, `exp_v5_restart_{1,2,3}ms` | Combine V3 buffer reuse and V4 original-start fallback; vary first-phase duration. | 3 ms passed dev and aggregate test success margins, but regressed on held-out Stringer and worsened SAGE-Fit rank agreement. Keep experimental. |
| R4, routing between timed fallbacks | Cluster or use residual operator flags to select a first-phase duration. | Five-cluster routing +1.13 pp on the middle V5 run, less than the fixed 3 ms fallback. Operator flags did not improve the guarded rule. |

## R1: static equation clusters

```sh
uv run python scripts/explore_gate_routing.py results/gate/dev_20261126-132143.jsonl
```

Features: fraction of linear parameters, parameter count, observation count,
residual tape work, and Jacobian/residual work ratio. Fit on distinct
family/feature combinations; pick a solver per cluster on training families
only, giving each family equal weight and defaulting to `auto` for ties or fewer
than three families. Scaling, centroids, and policy choices are refit for each
leave-one-family-out fold. The per-case oracle (choosing with hindsight among
the measured policies) is 92.54%; it is a ceiling, not a deployable rule.

| Router | 5 ms success | Rescues / losses vs `auto` | Paired time ratio, shared hits |
|---|---:|---:|---:|
| Always `auto` | 85.98% | — | 1.000× |
| 3 clusters | 83.50% | 6 / 26 | 1.289× |
| 5 clusters | 82.99% | 5 / 25 | 1.046× |

The five-cluster fit on all dev looked promising in one Stringer-heavy cluster
(GN→LM 70.8% vs `auto` 62.9%), but the held-out-family comparison reversed the
overall conclusion. Clusters describe equation shape/cost, not necessarily
which starting points are ill-conditioned or which steps are trustworthy.

R2 requires at least two improved training families, no net losing training
family, and support from three or more families. R3 applies the same rule to
starting-point features, charging the standalone probe to every case even
when the rule picks `auto`. Median probe cost was 0.137 ms (Stringer 0.521 ms).

R4 repeats the grouped check with the V5 candidate set. On `dev_20261126-133013`,
the three- and five-cluster routers gained +0.79 and +1.13 pp, respectively,
while the fixed 3 ms fallback gained +1.28 pp. Adding exponential/log,
trigonometric, piecewise, fractional-power and division flags to the guarded
threshold left its gain unchanged (+0.53 pp).

```sh
uv run python scripts/explore_gate_routing.py results/gate/dev_20261126-132143.jsonl --probe
uv run python scripts/explore_gate_routing.py results/gate/dev_20261126-133013.jsonl \
  --equations data/gate/dev.json
```

## V2–V5: timed solver experiments

V2/V3 records: `dev_20261126-132655`, `dev_20261126-132712`,
`dev_20261126-132727`. V3 paired time ratios were 0.9542, 0.9584 and 0.9535
on 447 shared 5 ms hits each. These are geometric means of per-case ratios,
not ratios of aggregate fit medians. On the middle V5 run, 518 completed
cases had equal evaluation counts. V3's cumulative residual-evaluation
time on those cases was 0.858× on SAGE-Fit and 0.933× on Stringer; Jacobian
time was essentially unchanged (0.996× and 0.999×). The projection
residual path is a better next profiling target than the Jacobian buffer.

V4 records: `dev_20261126-132843`, `dev_20261126-132857`,
`dev_20261126-132908`. At 5 ms, the original restart increased SAGE-Fit
from 52.4% to 56.3% and Stringer from 78.7% to 80.0%, with the other four
suite aggregates unchanged. The middle run switched on 264 cases, rescued
19 and lost 12; shared hits took 1.004× the baseline time. Both outcomes
could occur for the same equation structure, including Stringer's `paper`
and `idea_148`, so structure alone cannot tell when to abandon a fit.

V5 records: `dev_20261126-132946`, `dev_20261126-133013`,
`dev_20261126-133036`. The 3 ms policy improved SAGE-Fit by 6.3–7.1 pp and
Stringer by 1.3 pp at 5 ms; other suite aggregates were unchanged. Its
median time to target was higher (0.279–0.295 ms vs 0.215–0.226 ms). This
passed the dev success margin, so freeze the 3 ms candidate for test and
rank validation; do not select a phase duration on those tiers.

### Frozen V5 validation

One test run (`test_20261126-133117`, 521 cases per policy), and one rank run
(`rank_20261126-133131`, 1,250 cases per policy). No other phase duration
was evaluated on test or rank.

| Test metric | `auto` | 3 ms restart |
|---|---:|---:|
| Suite-average 5 ms success | 84.3% | 86.0% (+1.8 pp before rounding) |
| SAGE-Fit 5 ms success | 37.1% | 51.6% |
| Stringer 5 ms success | 83.3% | 79.3% |
| Median fit time | 4.657 ms | 6.669 ms |
| Median time to target | 0.181 ms | 0.228 ms |
| SAGE-Fit Kendall τ, 10 / 100 ms | 0.749 / 0.768 | 0.652 / 0.723 |
| Stringer Kendall τ, 10 / 100 ms | 0.655 / 0.674 | 0.712 / 0.750 |

The other four test suite aggregates were unchanged at 5 ms. Rank top-1
agreement at 100 ms rose on SAGE-Fit (72.2% → 77.8%) and fell on Stringer
(70.0% → 68.0%). The fixed restart improves coverage, but it does not
uniformly improve fit success, speed or ranking. Keep it opt-in, and use
it as a comparator rather than tuning it on test results.

```sh
uv run nlfit-mde gate run --tier dev \
  --policies auto,exp_v2_early,exp_v2_early_gn_lm,exp_v3_reuse
uv run nlfit-mde gate run --tier dev \
  --policies auto,exp_v4_phase_restart,exp_v4_phase_warm
uv run nlfit-mde gate run --tier dev \
  --policies auto,exp_v3_reuse,exp_v4_phase_restart,exp_v5_restart_1ms,exp_v5_restart_2ms,exp_v5_restart_3ms
```

Verification: five Rust tests passed, including incumbent policy settings
and phase deadline restoration. Python: 62 passed, one skipped (no PyArrow).
Ruff and `git diff --check` passed. Comparing baseline and V5-era `auto`
on dev gave exactly equal final losses on all 518 cases that completed in
both runs, and identical 5 ms success on all 552 cases.

## V6–V15: progress signals and Rust hot-path costs

The first five versions watch only the projected first phase, with V3 buffer
reuse as the starting point. The stall signals use work the solver already
does: three consecutive accepted steps with a relative SSE drop of at most
0.1%, or four rejected LM trials in one iteration. Neither can fire before
0.5 ms. A restart uses the original guess and shares the overall deadline.
The speed versions either test one change against V3 or combine the changes
and compare against V3 and V5 respectively.

| Version | Opt-in policy | Change |
|---|---|---|
| V6 | `exp_v6_progress_stop` | Stop on weak progress; no restart or phase cap. |
| V7 | `exp_v7_progress_restart` | Restart on weak progress or at the 3 ms cap. |
| V8 | `exp_v8_rejection_restart` | Restart on repeated rejections or at the 3 ms cap. |
| V9 | `exp_v9_dual_restart` | Use both signals with the 3 ms cap. |
| V10 | `exp_v10_dual_restart_4ms` | Use both signals with a 4 ms cap. |
| V11 | `exp_v11_in_place` | Reuse gradient and trial-step buffers; scale columns in place. |
| V12 | `exp_v12_scalar` | Bypass QR/SVD for one usable linear column; otherwise fall back to the general solve. |
| V13 | `exp_v13_jac_scratch` | Reuse the intermediate projected Jacobian matrix. |
| V14 | `exp_v14_combined` | Combine V11–V13, no restart. |
| V15 | `exp_v15_combined_restart` | Combine V11–V13 with V5's fixed 3 ms restart. |

Reproduce three paired dev runs (do not use test or rank for choosing a version):

```sh
policies=auto,exp_v3_reuse,exp_v5_restart_3ms,exp_v6_progress_stop,exp_v7_progress_restart,exp_v8_rejection_restart,exp_v9_dual_restart,exp_v10_dual_restart_4ms,exp_v11_in_place,exp_v12_scalar,exp_v13_jac_scratch,exp_v14_combined,exp_v15_combined_restart
for rep in 1 2 3; do
  uv run nlfit-mde gate run --tier dev --policies "$policies"
done
```

Use `scripts/compare_gate_repeats.py <records...>` to report the range across
repeats. `--baseline rs_exp_v3_reuse` isolates the speed changes from the
prior buffer improvement; `--baseline rs_exp_v5_restart_3ms` isolates them
for the restart policy. `--linear-columns 1` checks the scalar fast path on
the 80 eligible dev cases rather than diluting it across the other 472.

The scalar path changes floating-point operation order, so equal gate success
is not enough to call it numerically equivalent. In `dev_20261126-134627`,
V12 and V3 both finished 75 eligible fits: 12 final losses matched exactly,
73 matched at `rtol=1e-8, atol=1e-12`, and two differed beyond that tolerance.
The larger discrepancy was a SAGE-Fit `c5` case (0.308 vs 1.144; both missed
the 5 ms target). Keep the scalar path opt-in even if its timing is better.

### V6–V15 results

Records: `dev_20261126-134627`, `dev_20261126-134716`, and
`dev_20261126-134803`. Each completed all 7,176 fits (552 cases × 13
policies) in about 46 seconds, with no recorded failures or budget overruns.
Paired ratios below are the geometric mean time-to-target ratio on cases
both policies solved by 5 ms, not the ratio of median fit times.

| Version | 5 ms success (%) | Paired time vs `auto` | Median fit (ms) |
|---|---:|---:|---:|
| `auto` | 85.98 | 1.000× | 2.246–2.281 |
| V3 | 85.98 | 0.950–0.956× | 2.124–2.163 |
| V5 (3 ms) | 87.15–87.26 | 0.958–0.961× | 2.142–2.165 |
| V6 | 85.84 | 0.956–0.963× | 1.010–1.044 |
| V7 | 87.24–87.35 | 0.956–0.961× | 2.669–2.714 |
| V8 | 86.37–86.48 | 0.960–0.963× | 3.512–3.518 |
| V9 | 86.46 | 0.964–0.968× | 3.309–3.321 |
| V10 | 86.71–86.82 | 0.960–0.965× | 3.264–3.346 |
| V11 | 85.98–86.11 | 0.944–0.950× | 2.024–2.093 |
| V12 | 85.98 | 0.937–0.943× | 2.036–2.107 |
| V13 | 85.98 | 0.962–0.966× | 2.099–2.157 |
| V14 | 86.11 | 0.919–0.927× | 1.991–2.023 |
| V15 | 87.39 | 0.924–0.929× | 2.042–2.117 |

- **Stop/switch:** V6 cut median fit duration by over half but lost one
  5 ms hit and more at later checkpoints. V7 triggered early on 200 cases in
  each repeat and matched V5 approximately (−0.02 to +0.09 pp) while finishing
  more slowly overall. Rejection-triggered V8–V10 all lost ground to V5.
- **Speed:** V11 matched V3's exact final losses on all 518 jointly completed
  cases each time. V13 was slower than V3 on paired time to target. V12
  reduced paired time by 12.4–18.0% versus V3 on the 80 eligible one-column
  cases; V14 reduced it by 20.0–22.2% on that subset.
- **Combined:** V15 rescued 15 cases and lost four versus `auto` in each
  repeat. Against V5 it rescued one or two, lost none, and cut paired time
  by 3.2–3.6%. The gains over V5 are smaller than the acceptance margins,
  and V15 inherits the scalar numerical caveat. No new test or rank runs.
