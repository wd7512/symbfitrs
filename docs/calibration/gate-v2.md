# Gate v2 calibration record

Evidence behind gate v2's panel and thresholds (`docs/plans/PLAN_0_3_0.md` §6,
`DECISIONS_0_3_0.md`). Values live in `bench/gate/policy.toml` and `bench/gate/panel.py`.

## Panel v1 (2026-12-09)

Rule (owner decision, `DECISIONS_0_3_0.md` §5.1): Tier 3 cases that v0.2.0 solves comfortably
in every run, stratified, sized for about 1–2 minutes per ABBA pass on a hosted runner.

Evidence: the v0.2.0 PyPI wheel (manylinux x86_64), three quality runs of the 6,778-case
Tier 3 workload at the normal 25 ms budget, one thread, on a 4-CPU Linux x86-64 container
(each run pinned to its own core, about 78 s per run), plus one run at 20× the budget.
`python -m bench.gate.panel evidence` / `build` reproduce it.

- **Solved** means finished (`converged` or `stalled`) at the Tier 3 target (loss target,
  reference parameters, minimum-norm reference). A fit that ends at its deadline never
  counts, so a solved outcome is code-determined. v0.2.0 solves 3,070 cases in all three
  runs and 3,199 in at least one; 129 differ between runs and belong to neither set.
- **Determinism.** Every one of the 4,878 cases that finished in all three runs had identical
  status, nfev, steps and loss across the runs. All 2,064 panel and frontier cases gave
  identical records at 20× the budget: they never reach the deadline.
- **Panel:** 2,778 cases are comfortable (solved, at most 25% of the budget in every run).
  `mgh`, `nist`, `fitbenchmarking` and `reproducer` are kept whole; the other strata
  (synthetic family, scale family and p, Stringer equation) keep at most 64, evenly spaced
  in Tier 3 order. 1,322 cases in 25 strata.
- **STC:** every 10th panel case of each stratum: 147 cases.
- **Frontier:** 742 cases that v0.2.0 never solves but that finish on their own within 25%
  of the budget in every run (STC frontier: every 10th, 75 cases). They count towards S.
- **Repeats:** each timing measurement fits a case enough times to last at least 4 ms at
  v0.2.0's speed (1–200 fits); about 21 s of fitting per full-panel ABBA pass on this machine.

**Strata with no comfortable solve.** Eleven of the 37 Tier 3 strata have no case that v0.2.0
solves within 25% of the budget, so the panel cannot represent them: Stringer `paper`,
`idea_35`, `idea_37`, `idea_60`, `idea_88`, `idea_148`, and scale `exp_mixture` and
`sin_mixture` at p = 32, 64 and 99. `idea_60`, `exp_mixture_p32/p64` and `sin_mixture_p32/p64`
appear in the frontier; the other six appear only in the full-workload pre-release report.
Three further Stringer equations have one to three panel cases each. The ≤ 25% rule and
"every family represented" conflict here; the rule was applied as decided.

## Timing: a fresh worker pair per pass (2026-12-09)

PLAN §6.4 reused two warm workers for every pass. A local A/A run (two venvs with the same
v0.2.0 wheel, STC panel, 4-CPU Linux container, one core) showed why that is unsound:

- One worker pair, 10 passes: every pass read the candidate slower, M 0.9959
  [0.9950, 0.9969], pass SD 0.0016. Swapping which venv was A and B, with new processes,
  gave a different offset (M 0.9990, SD 0.0042).
- 16 fresh pairs, 3 passes each: the passes inside a pair cluster (e.g. −0.0059, −0.0074,
  −0.0086) while pairs range about ±0.008; over the 16 pairs M = 1.0005 [0.9982, 1.0027].

A worker's speed carries a fixed offset for its whole life: the same shared library loaded at
a different address (ASLR) changes code and data alignment. Reusing one pair turns that
offset into a bias no number of passes removes. `bench/gate/run.py` therefore starts a fresh
pair, warms it and runs one pass per SPRT step, so each pass draws a new layout and the
offset becomes pass-to-pass variance that the test accounts for. Because this variance does
not shrink with longer measurements, shorter passes reach a decision for less time.

## Timing: random environment padding per worker (2026-12-09)

The first hosted calibration (dispatch runs 48390538365–48390646603, before this fix) read
byte-identical A/A builds below 1 on all ten STC runners: M 0.9951–0.9993, mean 0.99717.
The two sides differ only in their venv paths (`base-env` and `candidate-env`, five bytes
apart), and that is enough: argv and the environment sit at the top of the process stack, so
their size sets the stack's alignment for the life of the process (the effect described by
Mytkowicz et al., "Producing Wrong Data Without Doing Anything Obviously Wrong!", 2009).

A local swap test with the same two directory names and the same wheel in both:

| Base env → candidate env | Passes | M [95%] |
| --- | ---: | --- |
| base-env → candidate-env | 30 | 0.9992 [0.9975, 1.0010] |
| candidate-env → base-env | 30 | 1.0016 [1.0002, 1.0031] |
| base-env → candidate-env, padded | 40 | 1.0000 [0.9986, 1.0015] |
| candidate-env → base-env, padded | 40 | 1.0006 [0.9988, 1.0023] |

The offset follows the path, not the role. `bench/gate/workers.py` now gives every worker a
`SYMBFITRS_GATE_PAD` variable of random length (0–4095 bytes), which draws the stack
alignment afresh for each process, as ASLR already does for the code address. The pass SD is
unchanged (0.0047–0.0056). The calibration was repeated with the fix.

## Hosted A/A calibration (2026-12-09)

Dispatch runs 48393587067–48393687723 (head 0f23e20, padded workers, 35 jobs, all on
GitHub-hosted `ubuntu-latest`). A/A compares ec687b8 with itself. The controls add a
busy-wait of 1%, 2% or 5% of each fit's own time to `Model.fit` (throwaway branch
`claude/gate-v2-controls`, not for merging). Each pass is the mean of log r over the stage's
timed cases. "Run SD" is the SD of the per-run means; i.i.d. passes would give
pass SD / √passes.

| Stage | Set | Runs × passes | M [95%] | Pass SD | Run SD (i.i.d.) | Runs below 1 |
| --- | --- | --- | --- | ---: | --- | ---: |
| STC | A/A | 10 × 30 | 0.99854 [0.99797, 0.99910] | 0.00503 | 0.00167 (0.00089) | 8 |
| STC | +1% | 3 × 30 | 0.98090 [0.97806, 0.98375] | 0.01404 | | 3 |
| STC | +2% | 3 × 30 | 0.97077 [0.96973, 0.97182] | 0.00521 | | 3 |
| STC | +5% | 3 × 30 | 0.94514 [0.94418, 0.94610] | 0.00491 | | 3 |
| LTC | A/A | 10 × 12 | 1.00015 [0.99932, 1.00099] | 0.00466 | 0.00124 (0.00135) | 6 |
| LTC | +1% | 2 × 12 | 0.98616 [0.98443, 0.98790] | 0.00440 | | 2 |
| LTC | +2% | 2 × 12 | 0.97498 [0.97283, 0.97713] | 0.00551 | | 2 |
| LTC | +5% | 2 × 12 | 0.94749 [0.94534, 0.94965] | 0.00568 | | 2 |

Pass times: STC about 2.5 s, LTC about 28 s, after about 2 minutes of build and setup.

Findings:

- **The controls are detected.** Each control reads slower than its nominal size, by about
  0.5–1.4 points. The extra slowdown is the busy-wait's own fixed cost per call (a clock read
  and a loop), so this is a property of the control rather than the gate.
- **LTC adds coverage, not precision.** LTC passes have the same SD as STC passes, though each
  is 11 times longer. Per-process layout dominates the variance (see above), and that does
  not shrink with longer measurement.
- **STC A/A has a residual bias of −0.15%.** Eight of ten runners read below 1, and the spread
  of the run means is about twice the i.i.d. value, so runners differ. LTC on the same
  commits shows no bias. A local reproduction with padding showed none either
  (1.0000 and 1.0006). The cause is not identified. It is small next to δ = 1%: at
  μ = −0.15% the non-regression test passes with probability ≈ 0.97.
- **The +1% STC control's SD of 0.014** comes from one pass of +0.106 (a single 10% outlier on
  one runner). The tests' Gaussian model does not cover a tail like this. One such pass
  in 30 moves the STC LLR by less than its bounds.

### Pass probabilities

These come from resampling A/A passes within a runner and shifting them by μ. They use
1,000 simulated SPRTs per cell, α = β = 0.05 and min 4 passes, with the floors and caps shown.
Script: `scratchpad/table.py` (not committed); the data are the dispatch artifacts.

STC: σ floor 0.005, cap 30 passes.

| Test | μ: −1% | −0.5% | −0.25% | 0 | +0.25% | +0.5% | +1% | Capped (max) | Mean passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| non-reg δ 0.5% | 0.00 | 0.09 | 0.41 | 0.94 | 0.99 | 1.00 | 1.00 | 0.066 | 4.0–12.6 |
| non-reg δ 1% | 0.02 | 0.47 | 0.91 | 0.99 | 1.00 | 1.00 | 1.00 | 0.001 | 4.0–6.7 |
| non-reg δ 2% | 0.50 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.000 | 4.0–4.7 |
| gainer g 0.5% | 0.00 | 0.00 | 0.00 | 0.10 | 0.41 | 0.93 | 1.00 | 0.062 | 4.0–12.4 |
| gainer g 1% | 0.00 | 0.00 | 0.00 | 0.02 | 0.13 | 0.48 | 0.99 | 0.001 | 4.0–6.7 |
| gainer g 2% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.50 | 0.000 | 4.0–4.8 |

LTC: σ floor 0.0047, cap 16 passes.

| Test | μ: −1% | −0.5% | −0.25% | 0 | +0.25% | +0.5% | +1% | Capped (max) | Mean passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| non-reg δ 0.5% | 0.00 | 0.05 | 0.30 | 0.89 | 1.00 | 1.00 | 1.00 | 0.271 | 4.0–10.5 |
| non-reg δ 1% | 0.01 | 0.43 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.038 | 4.0–6.5 |
| non-reg δ 2% | 0.48 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.001 | 4.0–4.7 |
| gainer g 0.5% | 0.00 | 0.00 | 0.00 | 0.06 | 0.30 | 0.90 | 1.00 | 0.267 | 4.0–10.3 |
| gainer g 1% | 0.00 | 0.00 | 0.00 | 0.01 | 0.11 | 0.44 | 1.00 | 0.032 | 4.0–6.4 |
| gainer g 2% | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.47 | 0.002 | 4.0–4.8 |

### Provisional values (pending the owner)

*Superseded (owner, 2026-12-10):* the floors are now 0.006 (STC) and 0.0048 (LTC), the A/A
pass SD re-measured with the per-case order rule. The other values stand. See
DECISIONS_0_3_0.md §6.5 and GATE_V2_VALIDATION.md, fourth round, for the pass
probabilities at the final values.

`bench/gate/policy.toml` uses δ = 1%, g = 1%, σ floor 0.005 (STC) and 0.0047 (LTC, the
measured pass SD), and caps of 30 (STC) and 16 (LTC) passes. At these values:

- a true 1% regression or gain is decided correctly with probability ≥ 0.98;
- an unchanged build passes non-regression with probability ≥ 0.99;
- a test needs 4–7 passes on average: about 20 s of timing for STC and 3 minutes for LTC;
- a capped (inconclusive) test happens with probability ≤ 0.1% (STC) and ≤ 3.8% (LTC).

δ = 0.5% would cap too often (27% on LTC), and 2% would let a 1% regression pass half the time.
The pre-release check runs `passes` = 14 fixed LTC passes, which gives a 95% interval of about
±0.25% on M (1.96 × 0.0047 / √14).
