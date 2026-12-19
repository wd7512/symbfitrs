# R5: capped-RAM runs

**Question.** What is the real RAM ceiling? Hypothesis (from the backlog): under a 256 MiB cap
symbfitrs solves p ≤ 500 dense problems, while L-BFGS solves p = 1,000.

**Run.** `python -m bench.competitive.experiments.r5_ram_cap --out DIR [--quick]`

- `DIR/caps.csv`: family, p, n, solver, cap_mib, outcome (`oom`, `ran`, `error`, `timeout`,
  `unsupported`), ttt_strict, rss_mib, mechanism.
- `DIR/cases.csv`: the standard experiment columns, uncapped fresh-process fits at p = 4, 16, 64.
- `DIR/meta.json`: mechanism, budgets and the smallest budget each (family, p, solver) survived.

**Method.** Each fit is R1's fresh-process child (`r1_dense --child`), with R1's 60 s cap.
Families tanh_sin and rational, n = 4p, p ∈ {100, 250, 500, 1,000, 2,000}, seed 0, all six
R1 solvers. Budgets come from `ram_budgets_mib` (128 MiB to 8 GiB). For each
(family, p, solver), budgets are walked upward and the walk stops at the first fit that is
not killed, so a larger budget is never run once a smaller one survived.

**Cap mechanism**, first that works: `sudo -n systemd-run --scope -p MemoryMax= -p
MemorySwapMax=0` (GitHub-hosted runners), a cgroup v1 child of the current memory cgroup,
then `prlimit --as`. `prlimit` limits address space, not RSS, so rows carrying
`prlimit-as` are not RAM ceilings.

**Caveats.**

- `oom` means the capped child left no result. Under a cap that is almost always a memory
  kill; peak RSS near the cap confirms it. A solver that crashes for another reason at every
  budget would also read `oom`, so check `rss_mib`.
- `ran` with an empty ttt_strict means the fit fitted in memory but did not reach the
  strict target within 60 s.
- At p ≤ 64 peak RSS is interpreter and imports, not the problem, so one family stands for
  every small row of the memory map.

**Smoke (this container, cgroup v1).** tanh_sin p = 2,000, n = 8,000, symbfitrs: killed at
128, 256 and 512 MiB (peak 145, 274, 529 MiB); ran at 1,024 MiB (peak 1,017 MiB). Small p:
symbfitrs 36 MiB, Ceres 40 MiB, SciPy 71–72 MiB.
