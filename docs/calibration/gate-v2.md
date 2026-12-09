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
