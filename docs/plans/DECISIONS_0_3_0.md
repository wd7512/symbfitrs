# v0.3.0 Decisions

v0.3.0 replaces the paired-tier gate (Tier 1 / 2 / 3, `DECISIONS_0_2_0.md` §9–§14) with a
Stockfish-style gate built for agent-driven improvement, and ships the deferred features
(multi-start, trace and `max_steps`, Gaussian priors) through it. The build order, evidence
and specifications are in [`PLAN_0_3_0.md`](PLAN_0_3_0.md). This file records only what the
owner decided.

## 1. Why the gate changes

**Date:** 2026-12-09. Decided by the owner in a question-by-question review after 0.2.1's
Tier 3 report failed.

- Run [48352740922] (0.2.1 `ec687b8` vs v0.2.0 `977f3b5`): wall, rust and batch medians
  1.0017, 1.0009, 1.0107; 95% lower bounds 0.9997, 0.9996, 0.9745 against §13's required
  1.00. Solved 3,961 → 3,960: two lost and one gained case, all three `deadline` in both builds.
- With that run's noise, §13's rule passes a speed-neutral release 5% of the time per metric;
  wall and rust need a true 0.5% gain to pass reliably, batch_ms ~10% to pass three times in
  four. It tests "proven faster", not "no slower".
- The chain is incoherent: per-PR floors allow 1.5–2.1% slowdowns while the release demands a
  proven gain, so honest non-regressing work cannot produce a passable release.
- Per-case zero tolerance on deadline-bound cases blocks on timing flips, the same flaw §12
  fixed for drift.

## 2. Ethos

Quality first, speed second, code quality third. The gate is scaffolding so that an external
contributor can submit an AI-made improvement that merges almost automatically, and AI agents
can iterate for hours or days on one goal: speed, and also accuracy.

## 3. Decisions

1. **Panel.** A fixed, versioned panel of problems that must always solve. The owner widens it
   over time. Agents overfitting a type of equation is acceptable: users of that type benefit.
2. **Deterministic quality.** "Solved" must not depend on runner speed. Losing any panel case
   blocks.
3. **Pairing.** Base and candidate interleave per case, ABBA, after a global warm-up, so CPU
   effects locally or on the hosted runner fall on both equally.
4. **Sequential decision.** SPRT with α = β = 5% and a cap. A decided test is final; no reruns.
5. **Speed score M.** Geometric mean of the per-case base/candidate time ratios.
6. **Acceptance.** No panel case lost, and either (a) the solved count S rises and M passes
   non-regression ("slightly slower is acceptable for a real gain"), or (b) S is unchanged and
   M passes the test for the PR's mode.
7. **Bounds per mode** (Stockfish's split): `speed` gets gainer bounds; `simplify` and
   `feature` get non-regression; `accuracy` uses rule 6(a). Margins come from hosted A/A
   calibration, not hand-picked values.
8. **Two stages** (Stockfish's STC → LTC): a small stratified panel subset on push, the full
   panel on the PR.
9. **Bench signature.** A deterministic hash of solver trajectories, carried as
   `Bench: <hash>` in commit messages. Unchanged hash = non-functional change. A ledger of
   failed hashes prevents resubmitting the same code.
10. **No stricter α for bots.** A false pass in speed mode merges a neutral change, not a
    slower one; accumulation is caught by the pre-release run. Two stages plus the ledger.
11. **Auto-merge with guardrails.** A passing PR merges automatically unless it touches the
    gate, workflows, policy, benchmark data or dependencies, or exceeds a per-file line
    budget; those wait for the owner.
12. **Code size is not priced.** Per-file line budgets only route a PR to the owner.
    Refinement comes later through `simplify` PRs.
13. **Pre-release (dev → main).** A large paired run against the last release. It is
    evidence for the owner, but a measured slowdown blocks in practice.
14. **Staging and validation.** Built on `dev-3-0` (as `dev-2-0` was for 0.2.0). The new gate
    is validated cold: replay known historical changes with known answers, then merge #151
    and #152 through it and see how it responds.
15. **Version.** This is 0.3.0. The unreleased 0.2.1 content on `dev` (`ec687b8`) ships inside
    0.3.0; 0.2.1 is not released separately. §13 of `DECISIONS_0_2_0.md` stays in force on
    `dev` until `dev-3-0` lands.

## 4. Open questions for the owner

Recorded in `PLAN_0_3_0.md` §9, each with a recommendation. The implementing session asks the
owner before deciding any of them. Answers are recorded in §5 as they arrive.

## 5. Answers to the open questions

**Date:** 2026-12-09, asked directly by the implementing session.

1. **Panel membership (§9 Q1).** The recommendation: Tier 3 cases that v0.2.0 solves
   comfortably (finishing within 25% of the case's time budget in every one of several runs),
   stratified so every family is represented, sized for about 1–2 minutes per ABBA pass on a
   hosted runner.
2. **batch_ms (§9 Q4).** Report-only: not in M and not tested on PRs. The pre-release run
   reports batch throughput as evidence.
3. **The full 7,162-case workload (§9 Q6).** A pre-release report. A raw net loss of solved
   cases never blocks, but a failing one-sided sign test on gained versus lost cases blocks
   the release unless the owner records an exception here. The sign test is one-sided at
   α = 0.05, the level of the other tests (owner, 2026-12-09). It is also reported for each
   problem family, but only the overall test blocks.

Still open: Q2 (δ_acc), Q3 (undecided non-regression at N_max), Q5 (tests in auto-merge),
Q7 (anchor workflow), Q8 (bench hash rounding).

## 6. Later decisions

**Date:** 2026-12-09, owner.

1. **The legacy gate is removed.** `bench/gate.py` (the pre-tier gate), its `bench/cli.py`
   subcommand, `tests/integration/test_gate.py` and `docs/baseline/gate.md` were deleted in
   their own PR (#163), so that `bench/gate/` could hold gate v2 under that name. The
   roadmap records that gate success matched the pre-tier gate's baseline.
2. **Timing is skipped only for a byte-identical build.** The bench hash judges behaviour
   change only. Timing is skipped when `runtime_sha256` (the compiled extension and the
   Python package) matches the base, not when the bench hash does. `Gate: speed` needs a
   changed build, not a changed hash. Cause: cold re-run row 2 (#154, a speed-up that keeps
   every fit's path) was classed as non-functional and could not use speed mode
   (`GATE_V2_VALIDATION.md`).
3. **The `Bench:` line is informational until decided.** The hash depends on the runner's
   CPU, so CI does not fail a mismatch. The owner decides between an exact line under a
   CPU-independent setting and an informational line recorded in the ledger with the runner
   CPU, once the validation is reported. *Superseded by 6.4.2.*

### 6.4 After the second validation (GATE_V2_VALIDATION.md, second half)

**Date:** 2026-12-09, owner.

1. **The thresholds are final.** The planted slowdowns and speed-ups agreed with the
   simulations, so the calibrated values stand: δ = g = 1%, σ floors 0.005 (STC) and
   0.0047 (LTC), caps 30 and 16 passes, 14 pre-release passes; α = β = 0.05 and 4 minimum
   passes unchanged. A speed-up below 1% is not rejected: it merges through feature mode
   if it is not slower. Halving g would need about four times the passes.
2. **The `Bench:` line is removed.** It compared the author's machine with a CI runner, and
   the hash depends on the machine (the fits themselves differ, even on stored case data).
   Nothing in the gate uses it: base and candidate are always compared on the same runner.
   CI still computes the hash and records it in the ledger.
3. **Quality runs use generic CPU code paths.** The quality run and its case data use
   `PORTABLE_ENV` (glibc's libm without AVX2/FMA/AVX-512 variants, numpy at its x86-64-v2
   baseline, OpenBLAS on Nehalem kernels), on the PR gate and in the pre-release panel run.
   All 16 hosted jobs gave one bench hash and one S with it. Timing stays native, on natively
   generated case data, the setup that was calibrated.
   Runners stay GitHub's free standard `ubuntu-latest` (the repository is public).
4. **Speed mode is decided over three runners.** A speed-up's size depends on the CPU (#154:
   +0.85% to +1.4% by model). Speed mode's STC stage is a non-regression screen; its LTC
   stage runs on 3 hosted runners, each timing base and candidate on itself for 8 passes,
   and passes when the pooled mean log-ratio exceeds z(0.95) standard errors, with a
   between-runner SD of 0.25% (measured: #154 on 14 runners). M is reported per runner.
5. **Fresh copies of both builds per timing pass: tried, dropped.** The owner approved
   copying both builds' packages afresh for every pass, to remove the 0.05–0.1% per-job
   offset between two builds of identical code, subject to an A/A check. The check failed:
   with fresh copies the A/A mean did not improve and the job-to-job SD rose (0.0037
   against 0.0025 without, 16 jobs each). Timing imports each build from its venv, as
   before.
   The bias had another cause: each case's ABBA/BAAB order came from a shuffle shared by
   every job, so a case could get ABBA in 22 of 30 passes, and the first and last of its
   four timings read about 0.5% slower than the middle two. Each case now alternates the
   two orders between passes; two A/A batches then agree within 0.05% and show no per-job
   offset (GATE_V2_VALIDATION.md, third round).
6. **Tests in auto-merge stay strict** (PLAN §9 Q5). Changing or deleting an existing test
   routes to the owner, so that a test cannot be bent to enforce unwanted behaviour.
7. **No weekly anchor** (PLAN §9 Q7). The pre-release check (dev against the last release,
   14 LTC passes plus the full workload) is the one large test. It already compares two
   wheels built the same way; the 3-point wheel-versus-source gap seen in validation only
   arises when the two are mixed.
8. **Accuracy mode uses δ_acc = 2δ = 2%** (PLAN §9 Q2). It buys solves with time: a 1%
   slowdown passes about 70% of the time, a 3% slowdown never.

[48352740922]: https://github.com/wd7512/symbfitrs/actions/runs/48352740922

### 6.5 Threshold sign-off after the fourth round (GATE_V2_VALIDATION.md, fourth round)

**Date:** 2026-12-10, owner.

1. **The thresholds are signed off and final:** δ = g = 1%, δ_acc = 2%, caps 30 (STC) and
   16 (LTC) passes, speed mode on 3 runners × 8 passes with a between-runner SD of 0.25%,
   14 pre-release passes; α = β = 0.05 and 4 minimum passes unchanged. The σ floors rise
   to the A/A pass SD measured with the per-case order rule: **STC 0.006** (was 0.005;
   measured 0.00602) and **LTC 0.0048** (was 0.0047; measured 0.00484). This supersedes the
   floors in 6.4.1. Changing any of these values needs a new calibration and the owner's
   approval.
   Known property: on one runner, LTC non-regression passes a true −1% change 6% of the
   time (between-runner offsets; 0.2% without them). A merge needs STC and LTC to pass on
   separate runners, about 0.1% together.
2. **#151 and #152 are closed; their branches are kept.** #151 (multi-start and the
   accepted-step trace), reworked to decide tracing and the step limit per fit, still
   failed STC non-regression on an EPYC 9V74 (M 0.9906) while reading 0.9994 on an Intel
   Xeon. #151 and 0.2.1 were never released (the latest release is v0.2.0), so there is no
   exception and no new rule. Issue #172 tracks the per-fit cost; the work can return
   through the normal gate. #152 (Gaussian priors) was based on #151 and closes with it.
3. **Optional features should cost nothing when switched off; decide per fit, not per
   step.** CONTRIBUTING.md records this as advice, not a gate rule.

### 6.6 Pooled judging and one line (supersedes 6.4 and 6.5 for the PR gate)

**Date:** 2026-12-22, owner: "our product can only get faster".

1. Each decision pools 4 runners with fixed passes, and 4 more when close. The sequential
   test on one runner is gone.
2. Every change that does not claim a speed-up needs pooled M >= 0.998. The accuracy
   allowance (δ_acc) is gone. Speed mode's gain test now pools 4 runners.
3. A PR that changes nothing in the build skips the speed test.

### 6.8 A broader LTC: more kinds of problem, a line for each group

**Date:** 2026-12-28, owner: "make the gate change really broad", STC short and LTC longer (about
2 and 8 minutes a runner at most), and no group losing 1%. Merging it is the approval.

1. 104 cases of the gate's own (`bench/gate/areas.py`), 13 to an area: large dense (to 1,000
   parameters), sparse, separable and structured (to 320), up to 120,000 observations, queues
   of fits, bounded fits and fits with no start. Nothing above 1,000 parameters is timed: one
   such fit takes several seconds.
2. M and its line (0.998) are the panel's alone, as before: the same cases, passes and
   machines. The area cases are timed in the LTC beside them. The STC is unchanged.
3. In LTC each area, and each panel family with 13 cases, also needs pooled M >= 0.99.
4. A speed-up may show in one area instead of overall (M >= 1.01, level 0.05 / areas), if
   overall M still passes 0.998. Without this, a faster large model cannot pass as a speed-up.
5. Each commit's wheel is built once, in its own job, and the cases are written once by a job
   that never runs the PR's code. Every runner checks all three against those jobs' hashes.
6. The LTC's quality runner also reports each build's peak memory on 8 scenarios
   (`bench/gate/memory.py`). It blocks nothing until the owner sets a limit.

### 6.9 Stricter rules

**Date:** 2026-12-22. Waits for the owner: merging it is the approval.

1. A failed build stays failed, also after a panel change, and a failed non-regression test
   stays failed in every mode.
2. A PR with 3 failed builds does not merge automatically.
3. Nor does one that changes a `mod tests` in `src/`.

An approval click for gate changes was proposed and left out (owner, 2026-12-28). Gate changes
still go to the owner: the gate never merges them itself.

### 6.10 A case for every solver bug

**Date:** 2026-12-23, owner: each bug's equation goes into the suites, failing first. Waits for
the owner: merging it is the approval.

Seven noise-free cases for issues 327 to 330 (`bench/gate/bugs.py`), judged on quality only.
They are outside `PANEL_SHA256`, so no failed build is reopened. Crashes and status labels
are covered by ordinary tests.

### 6.11 `Gate: fix`: a correctness fix may cost up to 1% until 0.5.0

**Removed 2026-12-28:** it ended with 0.5.0.

**Date:** 2026-12-24, owner: "0.5.0 can accept slowdowns, then 0.5.XXX will be lots of speed
improvements". The terms below are proposed; merging them is the approval.

1. The PR must make a `bug/` case count as solved that dev leaves unsolved, and lose no solved
   case of any kind. So the case is merged first, by itself (`bench/gate/bugs.py`).
2. A bug about the status has a `stuck` case (an honest "stalled" counts) and a `converges`
   guard. Any fit dev solves and calls "converged" must still say so. Outside `fix` mode a
   `stuck` gain does not count for `Gate: accuracy`.
3. The line is pooled M >= 0.99 against v0.4.1, not against dev, so fixes cannot add up past
   1%. Every other mode stays at 0.998 against dev.
4. It ends when dev's version reaches 0.5.0.
5. A build that already failed in any mode cannot use it.

Not caught: an unrelated slowdown inside the same 1%. Review has to.

### 6.12 `Gate: memory`

**Date:** 2026-12-28, owner: "I want another pr type which is memory", then "Follow the
accuracy/speed gate formats". Waits for the owner: merging it is the approval.

1. The claim, on the 12 memory scenarios of the LTC (`bench/gate/memory.py`): their mean at
   least 1% down, or one of them at least 10% down with the mean up no more than 0.5%.
2. No scenario up more than 5%, and no queue on several threads or million-point fit more than
   10% slower: the speed gate times neither large queues nor fits that large, and both could
   trade time for memory. Every memory fit must also end as well as the base's (converged
   where it did, loss at most a millionth higher): fitting less would save memory.
3. Everything else is as for `Gate: speed`'s guards: no case lost, S not lower, the overall
   and group lines. It merges automatically on the same terms as speed and accuracy.
4. Under other modes memory is reported and blocks nothing.

The lines come from noise on identical builds: over nine hosted runs the mean moved at most
0.45% and one scenario at most 4.4%; over 12 local runs a queue's time moved at most 6.7%.
Memory is measured on one runner, as the median of 5 workers, not pooled. The harness reads
it from outside the build's process. The build could still tamper (reset the reading, or move
work to another process), but that needs file or process access, which sends a PR to the
owner; speed's timings are read inside that process.

Four scenarios are one fit of a million points each, on models people fit to instrument and
image data (two exponentials, a 2D Gaussian, a sinusoid, a logistic with no linear term),
because the other eight hold too little data for a saving on a large fit to show. Over 8 local
runs of identical builds their memory moved at most 0.3% and their time at most 4.4%. They
were designed after the first change they would pass existed. Not measured: fits between 120,000
points and a million, or above, so a slower low-memory path there would go unseen.

Known gap, chosen by the owner knowing it (2026-12-28): runners have 4 CPUs, so a change that
caps the threads of `fit_many` saves memory here, costs throughput on larger machines, and no
check sees it.

### 6.13 One-off fits, timed with their compile

**Date:** 2026-12-28. Until now every timed fit used a model compiled beforehand, so no run
saw compile time.

1. A new area, `one_off`: 13 formulas people fit, 2 to 27 parameters (`areas.FORMULAS`). A case
   marked `compile` is compiled and fitted inside the timed call. Other cases are timed as
   before, and their data is unchanged.
2. It has the lines of every area: M >= 0.99 in the LTC, and a speed-up may show there
   (M >= 1.01). Over 40 runs of identical local builds it read 0.989 to 1.010, and
   0.995 to 1.005 pooled in fours.

### 6.14 32 to 63 parameters

**Date:** 2026-12-29. Hardly any timed fit had 32 to 63 parameters, so a change there could not
be judged either way.

1. A new area, `mid_size`: 16 fits of shapes the suite already uses at other sizes (broad and
   narrow peaks, peaks sharing a width, spectral lines, tanh plus sine, rational, one hidden
   layer, a peak on a baseline, steps), 96 to 1,500 points, several at about 3 points per
   parameter. The list was chosen from the size range, not from any pending change.
2. It has the lines of every area: M >= 0.99 in the LTC, and a speed-up may show there
   (M >= 1.01). Over 16 runs of identical local builds it read 0.993 to 1.010 (SD 0.004 per
   run); 10 passes took 14 s.

### 6.15 One-off fits of long formulas

**Date:** 2026-12-29. The compile timed in §6.13 stopped at 27 parameters, and compiling grows
faster than the formula.

1. `one_off` gains two cases: 33 and 100 peaks on a level (100 and 301 parameters), each
   compiled and fitted inside the timed call. The list was chosen from the size range.

### 6.16 What the sparse solve's first look costs

**Date:** 2026-12-30. From 350 parameters the sparse solve reads every fit before the dense one,
and no timed case showed what that costs a dense model.

1. `large_dense` gains three cases: sums of `a*exp(sin(b*x))` with 360, 400 and 500 parameters.
   Frequencies are known and the data are periodic, so a fit ends in three evaluations.

### 6.17 Noisy fits scored on parameters

**Date:** 2026-12-30. The early stop of 0.5.3 ended noisy fits a step short, up to 3e-5 relative
off the optimum, and no case saw it: the noisy cases allow 1e-4 (issue 414).

1. Seven `bug/414-` cases: noise-audit samples, scored against their least-squares optimum to
   1.5e-6 relative. 0.5.2 solves all seven, to 5e-7 or better; 0.5.4 solves none, off by 2.7e-6
   or more. Cauchy noise is left out, as in the gated noise cases.
2. Like the other bug cases they are judged on quality only and stay outside `PANEL_SHA256`.

### 6.18 One-off exception for PR 420

**Date:** 2026-12-30, owner. PR 420 returns noisy fits to their optimum (issue 414). Its long gate
failed on one line: the `stringer2019` family read 0.9879 (M 1.0017 over 8 runners, quality
passed), a real 1.2% on 22 double-Gaussian fits whose cause is not established.

1. For that build only, the family's line is 0.985 instead of 0.99.
2. Its one recorded failure (ledger entry of 2026-12-30T12:45:47Z) does not stop one more run. A
   failure of that run stands.
3. Nothing else changes, and nothing carries to another build. The entry goes once PR 420 merges.
