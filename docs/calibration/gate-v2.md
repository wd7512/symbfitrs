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
