# Gate v2 cold re-run (PLAN_0_3_0.md §8)

**Status: stopped at row 2, then validation (2026-12-09).** Row 2 disagreed with its expected
result. The owner then chose a fix (timing skipped only for a byte-identical build) and asked
for the validation in the second half of this file before rows 3–9. Rows 3–9 have not been run.

Runner CPUs: runs before #166's second revision did not record the runner. Their bench hash
identifies the runner class (03dcd5ac0b39 means AVX-512, b4da2b513e67 means no AVX-512; see
"Bench line" below). These are shown as *AVX-512* or *no AVX-512* in the tables.

Setup:

- Hosted `ubuntu-latest` runners (image ubuntu-26.04), dispatched from `ci.yml` on branch
  `claude/gate-v2-wiring` at adbca70 (PR #166).
- Provisional thresholds from `bench/gate/policy.toml`: δ = g = 1%; σ floor 0.005 (STC) and
  0.0047 (LTC); caps of 30 (STC) and 16 (LTC); α = β = 0.05; at least 4 passes.
- No threshold was changed during the re-run.

## Results

M is the candidate's speed relative to the base (above 1 is faster), with a normal 95%
interval. S counts solved cases over panel + frontier.

| Row | Run | Stage, mode | Expected | Actual | Passes | LLR | M [95%] | Quality (hash; S; lost/gained) |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| 1 | 48397093944 | STC, feature | Same hash → skipped | **PASS**, timing skipped | — | — | — | 03dcd5ac0b39 → same; 146 → 146; 0/0 |
| 1 | 48397110068 | STC, feature + Perf (no AVX-512) | Non-regression passes | **PASS** | 4 | +9.51 | 1.0021 [0.9967, 1.0075] | b4da2b513e67 → same; 146 → 146; 0/0 |
| 1 | 48397124015 | LTC, feature + Perf (no AVX-512) | Non-regression passes | **PASS** | 4 | +4.67 | 0.9975 [0.9955, 0.9996] | b4da2b513e67 → same; 1323 → 1323; 0/0 |
| 2 | 48397137804 | STC, **speed** | Functional; quality holds; speed-up passes speed mode if ≥ g | **FAIL**: "speed mode needs a functional change; the bench hash is unchanged" | — | — | — | 03dcd5ac0b39 → same; 146 → 146; 0/0 |
| 2 | 48397150608 | STC, feature (#154's declared mode) | — | **PASS**, timing skipped | — | — | — | 03dcd5ac0b39 → same; 146 → 146; 0/0 |
| 2 | 48397165920 | LTC, feature + Perf (diagnostic, AVX-512) | — | **PASS** (non-regression) | 4 | +26.87 | 1.0098 [1.0093, 1.0103] | 03dcd5ac0b39 → same; 1320 → 1320; 0/0 |

Row 2 is `08f4b50` (= `52b989f^1`) → `52b989f`, #154's LM gradient reuse.

## Why row 2 disagrees (deterministic)

#154 reuses the gradient without changing any trajectory. Every fit on the STC panel and
frontier has the same status, nfev, steps and loss before and after. So the bench hash is
unchanged, and the gate classes the change as non-functional. Speed mode requires a
changed hash (PLAN §6.6: "speed: the hash must change"), so it fails before any timing.
Locally, the signature is 27d88c3ade64 for every commit from v0.2.0 through #151, so
none of the 0.2.1 performance work changed a trajectory.

The speed-up itself is real and measured. The forced LTC timing gives M = 1.0098
[1.0093, 1.0103], a 0.98% speed-up with no change in quality. That is just under g = 1%.

The gate is behaving as specified. It is the specification that doesn't match the plan's
expectation. A trajectory-preserving optimisation is the best kind of speed change, yet it
can't use speed mode, and in feature mode its timing is skipped unless `Perf: yes` is given.
Possible fixes, for the owner to choose:

1. Skip timing only when `runtime_sha256` is byte-identical (the compiled extension and
   Python package are unchanged), not when the bench hash is. Speed mode would then need
   an unchanged *quality* outcome plus a gainer pass, and not a changed hash.
2. Keep the hash rule, but let speed mode accept an unchanged hash and run the gainer test.
3. Leave the rule, and document that trajectory-preserving speed-ups go in feature mode
   with `Perf: yes`, as a non-regression test only.

Recommendation: (1). It closes the loophole where any non-trajectory change skips
timing, and a real speed change, which always changes the compiled code, always gets timed.

## Surprises

1. **The bench hash depends on the platform, so the `Bench:` line can't be checked.**
   - The same build (same `runtime_sha256`) gives different hashes on different hosts:
     - 27d88c3ade64 locally (glibc 2.39, Ubuntu 24.04, Xeon with AVX-512);
     - 03dcd5ac0b39 on some hosted runners;
     - b4da2b513e67 on others.
   - Across the 35 calibration jobs, both hosted values appear for each build.
   - Locally, `GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX512F` changes the hash of the
     same build from 27d88c3ade64 to 4ae3828f3229. glibc's libm picks FMA/AVX2 code paths by
     CPU, and they differ in the last bit; the solver amplifies that into different
     trajectories.
   - So the hash is a function of build × glibc × CPU features. Within one runner, base and
     candidate always agree, so the gate's own comparisons (the hash-skip rule, lost and
     gained cases) are sound.
   - The `Bench:` line in a commit message, though, can't be produced by the author.
     #166's STC gate passed, but its Bench-line step failed: "head commit adbca709c224 must
     end its message with 'Bench: 03dcd5ac0b39' (has 27d88c3ade64)". This was reported and
     not rerun.
   - Options for the owner: make the Bench line informational (record the CI value in the
     ledger instead), or define it on one pinned platform. Pinning the platform isn't
     possible with hosted runners, which mix CPU types.
2. **S depends on the platform too.** ec687b8 solves 1323 LTC cases on a b4da2b513e67
   runner, and 08f4b50, with the same records as ec687b8 everywhere it has been compared,
   solves 1320 on a 03dcd5ac0b39 runner. The gate only compares base and candidate on one
   runner, so this is harmless to decisions. But absolute S values aren't comparable
   between runs, and the ledger should not compare S across entries.
3. **Pass variance differs a lot between hosted runners.** Row 2's LTC passes took 16 s,
   against 28 s in calibration, with a pass SD of 0.00054. Calibration's was 0.0047, so this
   is nine times lower. That runner was evidently a faster machine with much less
   layout-dependent variance. The σ floor (0.0047) then dominates the variance estimate, so
   the test is conservative on such runners: still correct, just not tighter.
4. **Ledger branch created.** #166's run created the orphan branch `gate-ledger` with one
   entry: #166, STC, pass.

## Not run

Rows 3–9, as instructed: they wait for the owner's decision on row 2 and on the
Bench line.

---

# Validation (2026-12-09, owner's second round)

All runs are on GitHub-hosted `ubuntu-latest` (image ubuntu-26.04). They were dispatched from
`ci.yml` on `claude/gate-v2-wiring` (4bfd67c and later; identical timing code), and the
bench-line experiments from the throwaway branch `claude/gate-v2-experiments`. Thresholds
are the provisional ones above, unchanged. The CPU and AVX-512 support of every runner
are from `/proc/cpuinfo`, recorded in each summary since 4bfd67c. The run lists and
analysis scripts are in the session scratchpad, not committed.

## Row 2 under the new rule (timing skipped only for a byte-identical build)

Runs 48406331069 and 48406348366: #154, `08f4b50` → `52b989f`, mode speed, real SPRT.

| Stage | Runner | Result | Test | Passes | LLR | M [95%] | Quality |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| STC | AMD EPYC 9V74, AVX-512 | **PASS** | gainer | 9 | +3.09 | 1.0059 [1.0028, 1.0089] | S 146 → 146, 0 lost / 0 gained |
| LTC | AMD EPYC 9V74, no AVX-512 | **FAIL** | gainer | 5 | −3.26 | 1.0035 [1.0018, 1.0052] | S 1323 → 1323, 0/0 |

Through feature mode with `Perf: yes` (runs 48411829248 and 48411855347, AMD EPYC 7763, no
AVX-512), #154 passes both stages:

| Stage | Result | Passes | LLR | M [95%] |
| --- | --- | ---: | ---: | --- |
| STC | **PASS** | 4 | +11.44 | 1.0046 [0.9989, 1.0103] |
| LTC | **PASS** | 4 | +25.44 | 1.0090 [1.0055, 1.0125] |

### Does a speed-up depend on the hardware? Yes.

#154 was timed with 30 fixed STC passes and 16 fixed LTC passes on 14 runners each (runs
48411804471 and 48411776468). The table shows each runner's mean speed-up M − 1.

| Stage | All runners | AMD (job means) | Intel (job means) | Job-mean SD | Expected from pass noise |
| --- | --- | --- | --- | ---: | ---: |
| STC | +1.09% (14) | +1.06% ± 0.14 (12) | +1.25% ± 0.18 (2) | 0.0024 | 0.0011 |
| LTC | +0.92% (14) | +0.82% ± 0.13 (11) | +1.28% ± 0.45 (3) | 0.0031 | 0.0015 |

- **Per runner:**
  - STC: EPYC 7763 +1.39%, +1.42%, +1.49%; EPYC 9V74 +0.78% to +1.16%; EPYC 9V45 +0.84% to
    +1.10%; Xeon 6975P +1.15%; Xeon 8573C +1.34%.
  - LTC: EPYC 9V74 +0.48% to +0.96%; Xeon 8370C +1.71%.
- **The spread is twice the noise.** Job means vary twice as much as the pass noise allows, but
  the A/A jobs in the same batch do not (0.0014 / 0.0011). So a real code change has a
  CPU-dependent effect, with an SD of about 0.2–0.3% between runners on top of the noise.
- **#154's two earlier readings were two draws from that spread:** 1.0098 on an AVX-512 runner
  and 1.0035 on an EPYC 9V74 without AVX-512.
- **The planted controls show the same pattern, partly as an artifact.** A planted +1% reads:
  - Xeon 6975P, 6973P and 8573C: +1.3% to +1.7%;
  - EPYC 9V74 and 9V45: +0.75% to +1.0%;
  - EPYC 7763: +0.2% to +0.9%.

  On the Intel runners every level reads about 0.6–0.7 points higher, in both directions,
  which fits a fixed cost per call of the control's `rdtsc` reads on those VMs. The control
  is not perfectly proportional, but it does not affect the gate itself.

**Proposal for speed mode.** The claim "this is ≥ g faster" should hold for the runner fleet,
not for whichever runner the PR happened to get. GitHub does not let a job choose the CPU, so
"require the gain on both runner types" cannot be enforced reliably. Instead:

1. **Speed mode's LTC gain test runs on 3 runners in parallel.** Their passes are pooled into
   one SPRT whose variance includes the between-runner component: σ² = σ²_pass + n·σ²_runner,
   with σ_runner ≈ 0.0025 from the #154 runs above. Each runner's M is reported with its CPU.
2. **The PR summary shows per-CPU-type M**, so the owner can see when a change helps only some
   hardware.
3. **Non-regression stays on one runner.** For "not slower than 1%", the 0.25% CPU spread is
   already inside the δ margin (planted −1% fails on every CPU type above). Speed mode is
   where a 0.5% CPU spread flips the decision.
4. **#154 goes through feature mode with `Perf: yes`**, as the owner said. It passes there
   (above).

Cost: two extra LTC runners for each speed-mode PR only.

## Timing bias: identical code measured 0.15–0.25% slower

Configurations, all ec687b8 against itself. STC uses 30 fixed passes, LTC 16. M is the mean
over jobs, with a 95% interval using jobs as the unit; above 1 means the candidate side read
faster.

| Configuration | Jobs | All runners M [95%] | Per CPU type (job means) |
| --- | ---: | --- | --- |
| (b) STC, two builds, alternating order (the gate) | 20 | 1.00055 [0.99994, 1.00117] | 7763 1.0000 (6); 9V74 +AVX-512 1.0009 (6); 9V74 1.0006 (2); 6975P 1.0000 (4); 8370C 1.0021 (2) |
| (a) STC, one binary on both sides | 16 | 1.00005 [0.99948, 1.00061] | 7763 1.0010 (3); 9V45 0.9999 (3); 9V74 +AVX-512 1.0001 (6); 9V74 0.9995 (1); Intel 0.9992–0.9998 (3) |
| (c) STC, every case ABBA | 16 | 1.00265 [1.00181, 1.00349] | all types 1.0005–1.0058 |
| (c) STC, every case BAAB | 16 | 0.99829 [0.99774, 0.99884] | all types 0.9978–0.9988 |
| (d) STC, 5 warm-ups instead of 1 | 16 | 0.99883 [0.99794, 0.99973] | 7763 1.0002 (3); 9V74 +AVX-512 0.9983 (4); 6975P 0.9976 (5) |
| STC, candidate worker spawned first | 12 | 1.00019 [0.99949, 1.00089] | 0.9993–1.0012 |
| (b) LTC, two builds (the gate) | 16 | 1.00084 [1.00029, 1.00139] | 7763 1.0008 (5); 9V45 1.0009 (3); 9V74 +AVX-512 1.0010 (4); 6975P 0.9994 (2); 6973P 1.0020 (1); 8370C 1.0024 (1) |
| (a) LTC, one binary | 10 | 1.00014 [0.99961, 1.00067] | 0.9996–1.0011 |

What this shows:

- **Order effect.** Within one case, measurements 2 and 3 (the middle pair) read about 0.22%
  faster than measurements 1 and 4. ABBA therefore flatters B and BAAB flatters A. The gate
  alternates ABBA and BAAB case by case, which cancels it: (1.00265 + 0.99829)/2 = 1.00047,
  the same as (b). With 147 STC cases (an odd number) the leftover is 0.22%/147, which is
  negligible. This effect is real, but it is not the bias.
- **Two builds versus one binary.**
  - With one binary, M is centred on 1.0000 and job means vary no more than pass noise
    predicts.
  - With two builds, job means vary slightly more: the excess per-job offset has an SD of
    about 0.08% (STC). In the earlier calibration batch it was 0.14%, the "run SD twice
    i.i.d." of the calibration doc.
  - The two venvs hold byte-identical extension modules (same `runtime_sha256`) in different
    files. So each job draws a different physical placement of the two copies, fixed for the
    whole job, much like the stack alignment fixed earlier with padding.
  - That gives each job a small random offset, not a persistent bias.
- **Warm-up.** Five warm-ups instead of one read slightly low (−0.12%, interval just excluding
  1) in one batch of 16. This is not significant enough to act on.
- **Spawn order** has no effect.
- **The −0.15% from the first calibration batch is not reproduced.** It did not recur in 64
  later STC A/A jobs (configurations a, b, warm-up and spawn) or in 26 LTC jobs, on the same
  code. Row 1's single LTC job (0.9975) is about 3 job-SDs below this batch's LTC mean (1.0008).
- **No CPU type shows a consistent offset.** Xeon 8370C reads +0.2% in both stages, but on
  only 1–2 jobs each.

**Cause, as far as it can be identified.** Identical builds in separate files carry a
job-level placement offset, with an SD of about 0.1% and no fixed sign. The −0.15% batch was
most likely a run of same-sign draws from it, together with the pool of runner types on the
day (the first batch did not record CPUs). It is not absorbed into the thresholds.

**Proposed fix, untested.** Before each pass, copy both builds' extension modules to fresh
files, so the placement is drawn per pass, not per job, as was done for ASLR and the stack.
This turns the job offset into pass variance that the SPRT already accounts for. It is cheap
(two file copies per pass) and is the same remedy that worked twice already. I recommend
testing it with an A/A batch before the thresholds are made final.

## Thresholds against real runs

Each planted point ran 20 STC jobs of 30 fixed passes, or 12 LTC jobs of 16 fixed passes.
The SPRT was then replayed pass by pass on each job's sequence with the gate's own
`sprt.state`, exactly as the gate would stop.

- **Cross-check:** 20 real sequential runs at ±1% matched the replay (below).
- **Planted change:**
  - throwaway commits on `claude/gate-v2-controls-rdtsc`: ec687b8 plus a `rdtsc` spin of
    the Rust `Model.fit` time;
  - slowdowns are on the candidate, speed-ups are the slowed build as base;
  - 86% of the nominal spin reaches M, so the nominal values were scaled to target the
    planted M.
- **Prediction:** the simulated pass rate is what the provisional table predicted, from
  calibration A/A passes resampled within a runner. It is evaluated at the measured M of
  the point, and at the nominal M.

| Stage | Planted | Jobs | Measured M [95%] | Test | Observed pass rate [95%] | Simulated at measured M | Simulated at nominal | Mean passes | Capped |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| STC | +0.0% | 20 | 1.0006 [0.9999, 1.0012] | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | 1.00 | 0.99 | 4.2 | 0 |
| STC | +0.0% | 20 | 1.0006 [0.9999, 1.0012] | gainer g 1% | 1/20 = 0.05 [0.01, 0.24] | 0.03 | 0.02 | 5.0 | 0 |
| STC | -0.5% | 20 | 0.9949 [0.9934, 0.9964] | non-reg δ 1% | 14/20 = 0.70 [0.48, 0.85] | 0.47 | 0.47 | 6.0 | 0 |
| STC | -0.5% | 20 | 0.9949 [0.9934, 0.9964] | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 4.1 | 0 |
| STC | -1.0% | 20 | 0.9910 [0.9891, 0.9929] | non-reg δ 1% | 2/20 = 0.10 [0.03, 0.30] | 0.04 | 0.02 | 6.3 | 1 |
| STC | -1.0% | 20 | 0.9910 [0.9891, 0.9929] | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 5.3 | 1 |
| STC | -1.0% | 20 | 0.9910 [0.9891, 0.9929] | non-reg δ 2% (Q2) | 13/20 = 0.65 [0.43, 0.82] | 0.68 | 0.49 | 5.5 | 0 |
| STC | -2.0% | 20 | 0.9790 [0.9771, 0.9808] | non-reg δ 1% | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 4.0 | 0 |
| STC | -2.0% | 20 | 0.9790 [0.9771, 0.9808] | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 4.0 | 0 |
| STC | -3.0% | 20 | 0.9700 [0.9687, 0.9714] | non-reg δ 1% | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 4.0 | 0 |
| STC | -3.0% | 20 | 0.9700 [0.9687, 0.9714] | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 4.0 | 0 |
| STC | -3.0% | 20 | 0.9700 [0.9687, 0.9714] | non-reg δ 2% (Q2) | 0/20 = 0.00 [0.00, 0.16] | 0.00 | 0.00 | 4.0 | 0 |
| STC | +0.5% | 20 | 1.0057 [1.0039, 1.0074] | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | 1.00 | 1.00 | 4.1 | 0 |
| STC | +0.5% | 20 | 1.0057 [1.0039, 1.0074] | gainer g 1% | 10/20 = 0.50 [0.30, 0.70] | 0.61 | 0.47 | 6.6 | 0 |
| STC | +1.0% | 20 | 1.0090 [1.0075, 1.0104] | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | 1.00 | 1.00 | 4.0 | 0 |
| STC | +1.0% | 20 | 1.0090 [1.0075, 1.0104] | gainer g 1% | 20/20 = 1.00 [0.84, 1.00] | 0.98 | 0.99 | 4.5 | 0 |
| STC | +2.0% | 20 | 1.0196 [1.0180, 1.0213] | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | 1.00 | 1.00 | 4.0 | 0 |
| STC | +2.0% | 20 | 1.0196 [1.0180, 1.0213] | gainer g 1% | 20/20 = 1.00 [0.84, 1.00] | 1.00 | 1.00 | 4.0 | 0 |
| LTC | +0.0% | 16 | 1.0008 [1.0003, 1.0014] | non-reg δ 1% | 16/16 = 1.00 [0.81, 1.00] | 1.00 | 1.00 | 4.1 | 0 |
| LTC | +0.0% | 16 | 1.0008 [1.0003, 1.0014] | gainer g 1% | 0/16 = 0.00 [0.00, 0.19] | 0.02 | 0.01 | 4.4 | 0 |
| LTC | -0.5% | 12 | 0.9953 [0.9927, 0.9979] | non-reg δ 1% | 7/12 = 0.58 [0.32, 0.81] | 0.50 | 0.43 | 4.6 | 0 |
| LTC | -0.5% | 12 | 0.9953 [0.9927, 0.9979] | gainer g 1% | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.1 | 0 |
| LTC | -1.0% | 12 | 0.9914 [0.9894, 0.9933] | non-reg δ 1% | 2/12 = 0.17 [0.05, 0.45] | 0.04 | 0.01 | 4.7 | 0 |
| LTC | -1.0% | 12 | 0.9914 [0.9894, 0.9933] | gainer g 1% | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.0 | 0 |
| LTC | -1.0% | 12 | 0.9914 [0.9894, 0.9933] | non-reg δ 2% (Q2) | 9/12 = 0.75 [0.47, 0.91] | 0.73 | 0.46 | 4.1 | 0 |
| LTC | -2.0% | 12 | 0.9806 [0.9783, 0.9829] | non-reg δ 1% | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.0 | 0 |
| LTC | -2.0% | 12 | 0.9806 [0.9783, 0.9829] | gainer g 1% | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.0 | 0 |
| LTC | -3.0% | 12 | 0.9734 [0.9725, 0.9744] | non-reg δ 1% | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.0 | 0 |
| LTC | -3.0% | 12 | 0.9734 [0.9725, 0.9744] | gainer g 1% | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.0 | 0 |
| LTC | -3.0% | 12 | 0.9734 [0.9725, 0.9744] | non-reg δ 2% (Q2) | 0/12 = 0.00 [0.00, 0.24] | 0.00 | 0.00 | 4.0 | 0 |
| LTC | +0.5% | 12 | 1.0065 [1.0047, 1.0084] | non-reg δ 1% | 12/12 = 1.00 [0.76, 1.00] | 1.00 | 1.00 | 4.0 | 0 |
| LTC | +0.5% | 12 | 1.0065 [1.0047, 1.0084] | gainer g 1% | 8/12 = 0.67 [0.39, 0.86] | 0.77 | 0.43 | 5.4 | 1 |
| LTC | +1.0% | 12 | 1.0121 [1.0095, 1.0148] | non-reg δ 1% | 12/12 = 1.00 [0.76, 1.00] | 1.00 | 1.00 | 4.0 | 0 |
| LTC | +1.0% | 12 | 1.0121 [1.0095, 1.0148] | gainer g 1% | 12/12 = 1.00 [0.76, 1.00] | 1.00 | 1.00 | 4.2 | 0 |
| LTC | +2.0% | 12 | 1.0206 [1.0180, 1.0233] | non-reg δ 1% | 12/12 = 1.00 [0.76, 1.00] | 1.00 | 1.00 | 4.0 | 0 |
| LTC | +2.0% | 12 | 1.0206 [1.0180, 1.0233] | gainer g 1% | 12/12 = 1.00 [0.76, 1.00] | 1.00 | 1.00 | 4.0 | 0 |

Planted controls by CPU type (M − 1, mean of jobs, job count in brackets):

| Config | 6973P +avx512 | 6975P +avx512 | 7763 | 8370C +avx512 | 8573C +avx512 | 9V45 +avx512 | 9V74 | 9V74 +avx512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aa-default |  | +0.00% (4) | +0.00% (6) | +0.21% (2) |  |  | +0.06% (2) | +0.09% (6) |
| stc-slow05 | -1.13% (1) | -1.01% (2) | -0.26% (6) | -0.65% (2) | -1.04% (1) | -0.42% (2) | -0.20% (1) | -0.41% (5) |
| stc-slow1 |  | -1.55% (3) | -0.79% (5) |  | -1.46% (2) | -0.61% (4) | -0.49% (3) | -0.85% (3) |
| stc-slow2 | -2.70% (2) | -2.36% (2) | -1.76% (5) |  | -2.72% (3) | -1.98% (3) |  | -1.82% (5) |
| stc-slow3 |  | -3.41% (5) | -2.75% (4) |  | -3.34% (1) | -2.73% (2) | -2.96% (2) | -2.86% (6) |
| stc-fast05 | +1.31% (1) | +1.12% (3) | +0.29% (7) | +0.80% (1) | +1.28% (1) | +0.32% (4) |  | +0.43% (3) |
| stc-fast1 |  | +1.64% (2) | +0.79% (6) | +1.34% (1) |  | +0.75% (3) | +0.20% (1) | +0.87% (7) |
| stc-fast2 |  | +2.87% (2) | +1.67% (4) |  |  | +1.85% (4) | +1.84% (2) | +1.97% (8) |
| row2-stc-fixed |  | +1.15% (1) | +1.43% (3) |  | +1.34% (1) | +0.97% (4) | +0.87% (2) | +0.95% (3) |
| ltc-aa-default | +0.20% (1) | -0.06% (2) | +0.08% (5) | +0.24% (1) |  | +0.09% (3) |  | +0.10% (4) |
| ltc-slow05 | -1.13% (1) | -1.37% (1) | -0.11% (5) | -0.73% (1) | -0.86% (1) | -0.42% (2) |  | -0.20% (1) |
| ltc-slow1 |  | -1.70% (1) | -0.48% (2) | -0.91% (2) | -1.29% (1) | -0.82% (2) |  | -0.74% (4) |
| ltc-slow2 |  | -2.52% (1) | -1.65% (4) |  | -2.56% (2) | -1.75% (4) |  | -2.00% (1) |
| ltc-slow3 |  |  | -2.57% (6) |  |  | -2.75% (1) | -2.75% (1) | -2.74% (4) |
| ltc-fast05 |  | +1.03% (1) | +0.46% (4) |  | +1.37% (1) | +0.33% (1) |  | +0.66% (5) |
| ltc-fast1 | +2.04% (1) |  | +1.06% (3) |  | +1.90% (2) | +0.87% (2) |  | +0.95% (4) |
| ltc-fast2 | +3.38% (1) |  | +1.81% (5) |  | +2.49% (1) | +1.95% (2) | +1.88% (1) | +2.03% (2) |
| row2-ltc-fixed |  | +1.19% (1) | +0.91% (5) | +1.71% (1) | +0.93% (1) | +0.85% (2) |  | +0.69% (4) |

Reading the table:

- **Pass rates agree with the prediction within sampling error at almost every point**, when
  evaluated at the measured M. Examples: −1% STC δ 1% observes 0.10 against 0.04 predicted;
  +0.5% STC gainer 0.50 against 0.61; +1% gainer 1.00 against 0.98.
- **The two exceptions are both "too lenient" near the decision boundary:**
  - −0.5% STC non-regression observes 0.70 [0.48, 0.85] against 0.47 predicted;
  - −1% LTC observes 0.17 [0.05, 0.45] against 0.04.

  Both come from the CPU-dependent size of the planted change. Every passing job is one
  whose own measured slowdown was 0.55% or less, mostly AMD runners, where the planted change
  reads smaller. Every job that measured a larger slowdown failed. At −0.5% STC, the 14 passes
  are exactly the jobs with M ≥ 0.9947. At −1% LTC, the 2 passes are the two EPYC 7763 jobs,
  which measured 0.9951 and 0.9954.
- **Real sequential runs** (runs 48407747037 and 48407764195, 10 jobs each):
  - planted −1%, non-regression: 9 of 10 fail. The one pass measured 0.9976 on a 9V74.
  - planted +1%, gainer: 9 of 10 pass. The one fail measured 1.0022 on an EPYC 7763.
  - All decided in 4–9 passes.
- **Passes used:** 4.0–6.6 on average at every point. No point averaged more than 7.

## Q2: δ_acc = 2δ for accuracy mode (replayed with δ = 2%)

| Point | STC pass rate | LTC pass rate |
| --- | --- | --- |
| A/A | 20/20 | 16/16 |
| planted −1% | 13/20 = 0.65 (predicted 0.68 at measured M) | 9/12 = 0.75 (0.73) |
| planted −3% | 0/20 | 0/12 |

With 2δ, a PR that raises S may cost up to about 1% in speed and usually still passes. A 3%
cost always fails.

**Recommendation:** adopt 2δ as planned. It is the explicit trade the plan describes, more
solved problems for at most about 1–2% speed, and the data show the boundary sits where
intended.

## Q3: how often runs hit the pass cap

Across every replay above (STC cap 30, LTC cap 16):

| Test | STC capped | LTC capped |
| --- | --- | --- |
| non-regression δ 1% | 1 / 160 | 0 / 100 |
| gainer g 1% | 1 / 160 | 1 / 100 |
| non-regression δ 2% | 0 / 60 | 0 / 40 |

The real sequential runs never capped (0/24, including row 2 and #154 in feature mode). Capping happens only at points
on the decision boundary (−1% STC, +0.5% LTC gainer), about 0.4% of all runs.

**Recommendation:** keep the plan's answer. A capped non-regression test reports
"inconclusive" and goes to the owner. It will be rare.

## Q5: a loosened assertion must be routed to the owner

Throwaway PR #168 changed `assert d.identifiable and d.rank == 1` to `rank >= 1` in
`tests/unit/test_diagnose.py`.

- STC and LTC passed: the build is byte-identical, so timing was skipped.
- The auto-merge job ran the rules from the base branch and labelled the PR `needs-owner`
  with: "tests/unit/test_diagnose.py: changes an existing test (modified)".
- The PR was closed unmerged.

**It works, and it is stricter than §9 Q5's recommendation:** any edit to an existing test
routes to the owner, not only a deletion or loosening.

**Recommendation:** keep the strict rule. Telling a loosened assertion from a tightened one
mechanically is unreliable. Agents can still add new test files or new test functions, which
auto-merge.

## Q7: anchor run, dev-3-0 against 0.2.0

LTC, 16 fixed passes (runs 48407790056 and 48407814015). Candidate is dev-3-0 at d33a904.

| Base | Runner | S | Lost / gained | M [95%] |
| --- | --- | --- | --- | --- |
| `pypi:0.2.0` (the published wheel) | EPYC 9V74, AVX-512 | 1320 → 1320 | 0 / 0 | **1.0552** [1.0513, 1.0592] |
| `977f3b5` (v0.2.0 tag, built from source like the candidate) | EPYC 9V74, no AVX-512 | 1323 → 1323 | 0 / 0 | **1.0227** [1.0209, 1.0244] |

- **Quality.** dev-3-0 neither loses nor gains a panel or frontier case against 0.2.0.
- **Speed.** dev-3-0 is 2.3% faster than 0.2.0 built the same way. Against the published wheel
  it reads 5.5% faster. About 3 points of that come from how the wheel was built (maturin
  release wheel versus the gate's source build), not from code. The local smoke test showed
  the same confound earlier (M 1.019).

**Recommendation for the anchor (§9 Q7):** the weekly anchor times `dev` against the last
release tag built from source with the same toolchain. That is the code comparison. The
PyPI-wheel comparison is reported alongside as the user-facing number. The anchor should run
on 3 runners, as for speed mode, because a release-to-release speed-up also varies by CPU.

## Bench line

Every hash below is for ec687b8 against itself, LTC quality run (which also hashes the STC
subset).

| Setting | Runners | Hashes | S |
| --- | --- | --- | --- |
| Native (no setting) | 8 jobs: EPYC 7763, 9V45, 9V74; Xeon 6973P, 6975P | 03dcd5ac0b39 on all 5 AVX-512 runners; b4da2b513e67 on all 3 without | 1320 / 1323 |
| Owner's test: `GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX512F` on the quality fits | 16 jobs, 5 CPU types | **same split as native** | 1320 / 1323 |
| + case data generated under the same setting, numpy at its x86-64-v2 baseline | 16 jobs, 6 CPU types | one hash, 2367a6e6e413 | 1323 |
| + `OPENBLAS_CORETYPE=Nehalem` | 16 jobs, 5 CPU types (AMD/Intel, with/without AVX-512) | **one hash, becdc50c6f6b; identical case data** | 1321 on all |
| Same final setting, this session's VM (Xeon, AVX-512, Ubuntu 24.04) | local | b58dd0780184 | 1322 |
| Same, in an `ubuntu:26.04` container with the hosted toolchain (rustc 1.100.1, CPython 3.12.16) on the same VM | local | b58dd0780184 | 1322 |
| **Stored data**: the hosted-generated case data (checksummed artifact), fitted on this VM | local, and the hosted-toolchain container | 35d51ad68c67 (both) | 1322 |

What this shows:

1. **`GLIBC_TUNABLES` alone does not help.** The hash depends on the case data, which is
   generated in the gate's parent process with numpy. numpy picks its own SIMD level
   (AVX-512 or not) and its own BLAS kernel (OpenBLAS picks by CPU). Both change the data in
   the last bit, and the solver amplifies that.
2. **The full setting makes every hosted runner agree.** That is glibc's libm on its generic
   paths, numpy at its baseline and OpenBLAS pinned, applied to data generation and quality
   fits (timing stays native). All 16 runners agree on the data, the hash and S, across AMD
   and Intel, with and without AVX-512. S becomes 1321 everywhere, where it was 1320 or 1323
   depending on the runner.
3. **A different machine still differs, even with identical stored data and the identical
   toolchain.** The OS and toolchain are ruled out: the container matches the VM, not hosted.
   The fits themselves differ on this VM. The solver has CPU-dispatched code no environment
   variable controls: `matrixmultiply` selects avx2/fma/avx-512 kernels at runtime. That is
   the likely cause, but not pinned down.

   So a Docker command for macOS users cannot promise the CI value. Docker on Apple silicon
   runs x86 code under emulation with yet another CPU feature set.

**Proposal (the owner's fallback): an informational Bench line.**

- CI computes the hash under the full portable setting. It is stable across all hosted runner
  types seen (5 CPU models with the final setting,
  AMD and Intel, with and without AVX-512), and CI records it in the ledger with the runner CPU.
- The PR summary shows it, and the `Bench:` commit line becomes optional and unchecked.
- Nothing in the gate depends on the hash any more: timing skips use `runtime_sha256` and
  the ledger keys on the build.

**Separate recommendation: adopt the portable setting for every quality run, not just the
hash.** Today a PR's solved count S, and in principle which panel cases count as lost, depend
on which CPU type the PR drew: S was 1320 or 1323 for the same build. Under the portable
setting all hosted runners agree. It costs nothing measurable, because quality runs are not
timed. This is a gate behaviour change, so it waits for the owner. The code is ready:
`--experiment portable` with the OpenBLAS pin is on `claude/gate-v2-experiments`.

## Recommended final values

| Setting | Provisional | Recommended | Basis |
| --- | --- | --- | --- |
| δ (non-regression) | 1% | **1%** | planted −1% passes only 2/20 STC and 2/12 LTC (on runners where it measured −0.5% or less); A/A passes 36/36 |
| g (gainer) | 1% | **1%** | planted +1% passes 32/32; A/A passes 1/36 (designed 5%) |
| δ_acc (accuracy mode, Q2) | not set | **2% (2δ)** | −1% passes about 70%, −3% never |
| σ floor STC / LTC | 0.005 / 0.0047 | **0.005 / 0.0047** | this batch's A/A pass SD: STC 0.0064, LTC 0.0047; the floor binds only below these |
| Max passes STC / LTC | 30 / 16 | **30 / 16** | capped 3/620 replays; mean passes 4–7 |
| Pre-release passes | 14 | **14** | LTC pass SD 0.0047 unchanged |
| min passes, α, β | 4, 0.05, 0.05 | unchanged | |

Before the owner signs off, I recommend two changes that the values do not depend on:

1. **Fresh copies of both builds per pass** (bias section). Validate with one A/A batch.
2. **Speed mode on 3 runners with a between-runner variance term** (hardware section), and
   the portable setting for quality runs (Bench section).

## Surprises in this round

- **Speed-ups vary by CPU by about 0.2–0.3% between runners**, more than the timing noise.
  This is the largest unmodelled effect, and it decides borderline speed-mode PRs such as
  #154.
- **numpy's BLAS kernel is a hidden source of nondeterminism in the case data.** The data are
  "fixed" seeds and files, yet differ by CPU through OpenBLAS kernel choice.
- **This session's VM computes different fits from every hosted runner on identical inputs**
  and an identical toolchain. Bit-exact results across arbitrary machines are not achievable
  without removing runtime CPU dispatch from the solver's dependencies.
- **The planted `rdtsc` control costs more on the Intel hosted VMs**, so the same planted
  change reads about 0.6 points larger there. Controls for future calibration should be
  checked per CPU type.
- **The validation batch occupied the account's 20 concurrent hosted jobs for about two
  hours**, which delayed PR CI (#166 waited behind it). Future batches should be smaller, or
  run when no PRs are open.

---

# Third round: decisions applied, A/A recheck, rows 3–9 (2026-12-10)

**Status: rows 3–9 ran; row 7 disagreed with its expected result (reported below, nothing
tuned).** The owner's decisions after the second round went in with #169 (merge 86bfe02),
together with two changes the A/A recheck forced. Every run here used hosted `ubuntu-latest`
runners and the final thresholds. Each timing result names the runner's CPU.

## What #169 changed

- Thresholds final; accuracy mode at δ_acc = 2%.
- The `Bench:` commit line removed.
- The quality run and its case data on generic CPU paths (`PORTABLE_ENV`), so S is the same
  on every runner. **Timing on natively generated case data** (see below).
- Speed mode: STC is a non-regression screen; LTC runs on 3 runners, 8 passes each, and the
  `pool` job decides (between-runner SD 0.25%).
- **Each case alternates ABBA and BAAB between passes** (see below).
- Every pass records its per-case log ratios in the summary.
- **Fresh copies per pass: tried and dropped** (see below).

## A/A recheck: the order effect behind every bias seen so far

Identical code (two builds of `ec687b8`, byte-identical), STC, 30 fixed passes, 16 jobs per
batch. M with a 95% interval over jobs.

| Batch | Timing data | Order rule | Fresh copies | M [95%] | Job SD (pass noise) |
| --- | --- | --- | --- | --- | ---: |
| 48434372338 | portable | by shuffled position | off | 0.99642 [0.99541, 0.99742] | 0.0021 (0.0012) |
| 48434359116 | portable | by shuffled position | on | 0.99522 [0.99419, 0.99624] | 0.0021 (0.0013) |
| 48437196515 | native | by shuffled position | off | 0.99883 [0.99760, 1.00005] | 0.0025 |
| 48437211140 | native | by shuffled position | on | 1.00138 [0.99955, 1.00322] | 0.0037 |
| 48438374904 | native | by shuffled position | off | 0.99988 [0.99909, 1.00067] | 0.0016 |
| 48438387112 | portable | by shuffled position | off | 0.99961 [0.99869, 1.00053] | 0.0019 |
| **48439481556** | native | **alternating per case** | off | **1.00055 [0.99996, 1.00115]** | **0.0012 (0.0011)** |
| **48439493715** | native | **alternating per case** | off | **1.00010 [0.99942, 1.00079]** | **0.0014 (0.0012)** |
| 48439505364 | portable | alternating per case | off | 1.00107 [1.00006, 1.00208] | 0.0021 (0.0011) |
| **48441129448** (LTC, 12 jobs × 16) | native | **alternating per case** | off | **1.00006 [0.99921, 1.00092]** | 0.0015 |

**Cause (deterministic).**
- Within a case's four timings, the first and last read about 0.5% slower than the middle
  two. Over all cases of 48438374904, cases measured A, B, B, A average +0.25% and cases
  measured B, A, A, B average −0.29%.
- ABBA/BAAB cancels that only if every case gets both orders equally often. The gate chose
  the order by the case's position in a shuffle seeded by the pass index, and that shuffle
  is the same in every job. Over 30 passes a case got ABBA anywhere from 8 to 22 times
  (mean imbalance 4.4).
- So every job carried the same leftover order effect. Its size varies with how large the
  effect is on that batch's machines, so batches of identical code read anywhere from
  −0.48% to +0.14%, while each batch's own interval was narrow.

**Fix.** Case `i` in pass `k` uses ABBA when `i + k` is even. Any two passes measure every
case once in each order, and each pass uses each order for half the cases. Two batches with
identical settings now agree within 0.05%, and the job SD equals the pass noise: the
per-job offset is gone.

**What this explains in the earlier rounds.**
- The "two separate builds" offset (job SD about 0.08% above noise), the 0.15–0.25% bias in
  the owner's question and its failure to reproduce, and the ABBA-only versus BAAB-only
  batches (+0.27% and −0.17%) were all this order effect. "Two builds versus one" was not
  the cause: same-binary batches happened to land near zero.
- Fresh copies per pass (the round-two proposal) address a cause that was not there. With
  the old order rule they changed nothing measurable (0.99522 and 0.99642 on portable data;
  1.00138 and 0.99883 on native) and raised the job SD in one batch (0.0037 against 0.0025).
  Dropped.
- Portable versus native timing data made no difference once the order was fixed (1.00107
  against 1.00055 and 1.00010). Timing stays on native data anyway, the setup that was
  calibrated.
- The threshold validation (round two) ran with the old rule, so each planted point may
  carry a batch-level offset of up to about ±0.5%. That matters only near the thresholds;
  the 2% and 3% points and the A/A points are unaffected in their verdicts.

**Cost of the fix.** A single pass is now noisier: pass SD about 0.0060 on STC (was 0.0050),
because consecutive passes carry opposite leftovers that used to be hidden in the job mean.
The SPRT estimates σ from the passes, so its error rates hold, but tests take somewhat more
passes. All rows below still decided in 4 passes.

## Speed mode on three runners: #154

Run 48434393050, LTC, speed mode, `08f4b50` → `52b989f`: **PASS**. Pooled M 1.0081
[1.0046, 1.0117], pass above 1.0030, power at a 1% speed-up 1.00.

| Runner | Passes | M | Pass SD |
| --- | ---: | ---: | ---: |
| AMD EPYC 7763 (no AVX-512) | 8 | 1.0095 | 0.0063 |
| AMD EPYC 7763 (no AVX-512) | 8 | 1.0079 | 0.0047 |
| AMD EPYC 9V74 (AVX-512) | 8 | 1.0069 | 0.0047 |

This is the result the plan expected for row 2: a real 0.7–1% speed-up, now accepted in
speed mode however the runners fall. (This run used the old order rule; the LTC A/A above
shows the fix removes the offset.)

## Rows 3–9 (PLAN §8)

Dispatched from `dev-3-0` at 86bfe02, feature mode, STC and LTC each on its own runner. In
CI, LTC runs only after STC passes; both are shown here.

| Row | Change | Expected | STC | LTC | S (STC; LTC) | Agrees? |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | #143 Tracker slimming, `6c8c20c` → `0dca999` | non-regression passes | **PASS**, 4 passes, M 1.0179 [1.0156, 1.0202] · Xeon 8573C, AVX-512 | **PASS**, 4, M 1.0144 [1.0138, 1.0149] · EPYC 9V74, AVX-512 | 147 → 147; 1321 → 1321 | yes |
| 4 | v0.2.0 → 0.2.1, `977f3b5` → `ec687b8` | passes feature / non-regression | **PASS**, 5, M 1.0342 [1.0133, 1.0554] · Xeon 8573C, AVX-512 | **PASS**, 4, M 1.0319 [1.0227, 1.0412] · Xeon 6975P, AVX-512 | 147 → 147; 1321 → 1321 | yes |
| 5 | planted 1% (`04db3b5`) | must fail | **FAIL**, 4, M 0.9928 [0.9905, 0.9952] · EPYC 7763 | **FAIL**, 4, M 0.9764 [0.9667, 0.9862] · Xeon 6975P, AVX-512 | unchanged | yes |
| 5 | planted 2% (`f948f58`) | must fail | **FAIL**, 4, M 0.9747 · Xeon 6975P, AVX-512 | **FAIL**, 4, M 0.9761 · Xeon 8573C, AVX-512 | unchanged | yes |
| 5 | planted 5% (`f332e64`) | must fail | **FAIL**, 4, M 0.9595 · EPYC 7763 | **FAIL**, 4, M 0.9583 · EPYC 7763 | unchanged | yes |
| 6 | #151 before the allocation fix, `c9842f6` → `1a9c39a` | record whether δ catches it | **FAIL**, 4, M 0.9916 [0.9858, 0.9975] · EPYC 9V45, AVX-512 | **FAIL**, 4, M 0.9851 [0.9839, 0.9862] · EPYC 9V45, AVX-512 | unchanged | caught |
| 7 | #151 after the fix, `c9842f6` → `e2960b2` | non-regression passes | **FAIL**, 4, M 0.9872 [0.9842, 0.9901] · EPYC 9V74, AVX-512 | **FAIL**, 4, M 0.9812 [0.9775, 0.9848] · Xeon 6975P, AVX-512 | unchanged | **no** |
| 8 | rename a local variable (`3e690d7`, throwaway) | same hash → skipped | **PASS**, timing skipped: build byte-identical | **PASS**, skipped | 147 → 147; 1321 → 1321 | yes |
| 9 | v0.1.3 → v0.2.0, `c0edad2` → `977f3b5` | report | **PASS**, 4, M 1.1501 [1.1468, 1.1534] · EPYC 9V74, AVX-512 | **PASS**, 4, M 1.1454 [1.1400, 1.1509] · EPYC 9V74, AVX-512 | 146 → 147 (+1); 1317 → 1321 (+4), 0 lost | — |

Run ids: rows 3–9 are 48440879772 to 48441117163 in pairs (STC then LTC), in table order.

### Row 7 disagrees: #151 is about 1.3–1.9% slower after its fix (deterministic)

The expectation assumed the `starts` allocation was #151's only cost. It was not.
Measured locally (Xeon, AVX-512, STC, 16 passes each, the gate's own engine):

| Pair | What it isolates | M [95%] |
| --- | --- | --- |
| `c9842f6` → `e2960b2` | row 7 (reproduces the hosted result) | 0.9869 [0.9855, 0.9883] |
| `c9842f6` → `1a9c39a` | row 6 | 0.9870 [0.9852, 0.9888] |
| `977f3b5` → `4918bc9` | the accepted-step trace and `max_steps` alone | 0.9895 [0.9869, 0.9921] |
| `4918bc9` → `bfcf4b2` | multi-start with its single-start fast path | 0.9916 [0.9888, 0.9945] |

- `4918bc9` puts new work in the solver's hot loop for every fit, traced or not: a
  `max_steps` comparison each iteration, an `accepted()` call (a branch on the trace) at
  every accepted step, a trace check in every `record`, and three more fields in `Tracker`
  (a `Vec`, an `Option<Vec>` and a `usize`) built and dropped per fit. About 1.0%.
- Multi-start (`14ad23d`, `bfcf4b2`) adds start bookkeeping in the Python wrapper's fit path:
  about another 0.8%.
- The allocation fix (`cb25ae6`, `e2960b2`) has no effect measurable at this resolution:
  `1a9c39a` and `e2960b2` both read 0.987 against `c9842f6`. The +33 ns/fit measured for
  the allocation is about 0.1% of an STC fit, below what 16 passes resolve.

So the gate's verdict is right: #151 as merged costs 1.3–1.9% on these panels, and gate v2
would have rejected it in feature mode. 0.2.1 as a whole still passes (row 4, +3.2%) because
other 0.2.1 changes more than paid for it. Whether to accept such a cost for a feature is an
owner decision (DECISIONS_0_3_0.md §3.13: a measured slowdown is a blocker unless the owner
records an exception), not a threshold question.

*Correction (owner, 2026-12-10):* #151 and 0.2.1 were never released. #151 is an open PR
against `dev`, 0.2.1 did not ship, and the latest release is v0.2.0. Row 4 measures the
unreleased 0.2.1 branch state (`ec687b8`), not a release. There is no exception and no new
rule: #151 was reworked and resubmitted through the gate (below), and CONTRIBUTING.md gains
"optional features should cost nothing when switched off; decide per fit, not per step" as
advice only.

## What the replay taught

1. **The gate's verdicts are right; two of the plan's expectations were not.** Row 2's
   expectation met a rule gap (fixed in round two). Row 7's expectation assumed the
   allocation was #151's only cost. Both mismatches came from the expectation, and the gate
   found real effects.
2. **Features that touch the hot loop have a measurable price, and the old Tier gate could
   not see it.** #151 passed Tier 2 and failed Tier 1 only on one noisy pair. Gate v2
   measures it in 4 passes on both stages. Optional features in the solver loop (tracing,
   step limits) should cost nothing when off, for example through a generic parameter as
   the solver already does for bounds (`const BOUNDED: bool`).
3. **Every A/A bias so far was one deterministic order effect.** It looked like several
   different effects (two builds, ABBA versus BAAB, a 0.15% bias that did not reproduce)
   because each batch reused the same shuffles. A/A batches must be repeated, not only
   enlarged: a narrow interval inside one batch said nothing about the next.
4. **Tests that write their own controls need checking per CPU.** The planted `rdtsc`
   slowdown reads −0.7% on an EPYC 7763 and −2.4% on a Xeon 6975P for the same "1%".
5. **A rename produces a byte-identical build** (row 8), so the byte-identical skip rule
   catches refactors that the compiler erases, without a hash.
6. **Speed mode now accepts #154** on three runners, as the plan expected.
7. **Gate time per PR:** STC about 2 minutes, LTC about 4–5 minutes, speed-mode LTC about 6
   minutes plus 1 minute to pool. Large batches (16–32 jobs) queue against the account's 20
   concurrent hosted jobs.

## For the owner

- **Row 7 / #151.** The gate rejects #151's hot-loop cost. *(Superseded: option (b) below
  rested on a mistake, since #151 was never released. The owner's decision is in "#151
  reworked" below.)* Options: (a) accept that as correct and make "zero cost when off" a
  rule for optional solver features; (b) record an exception for #151 as already released.
  Either way no threshold changes.
- **Pass SD after the order fix** is about 0.0060 on STC, above the 0.005 floor. The
  thresholds stay as signed off; tests take somewhat more passes. No action needed unless
  test length becomes a problem.
- **The round-two threshold validation ran with the old order rule.** The near-threshold
  points (±0.5%, ±1%) may carry a batch-level offset of up to about ±0.5%. If you want them
  re-measured under the fixed rule, that is one batch per point (about 20 hosted jobs each);
  the verdicts at 0%, 2% and 3% stand.

## Fourth round: thresholds re-measured with the order fix

The owner asked (2026-12-10) for the ±0.5% and ±1% points on STC and LTC to be re-measured
with the per-case order rule (`timing.py`, #169), plus one A/A batch to re-check the σ
floors, with every result tagged by runner CPU and AVX-512 support. **No threshold has
changed. The values below are a recommendation that awaits sign-off.**

Ten batches were dispatched from `dev-3-0` at 86bfe02 in feature mode, recording every pass
to the cap: STC with 20 jobs × 30 passes, LTC with 16 (A/A) or 12 jobs × 16 passes. The
tests are replayed offline on the recorded passes. The planted controls are the `rdtsc` spins
`8b32193` (nominal 0.5%) and `04db3b5` (1%). Slow points time `ec687b8` → control; fast
points time control → `ec687b8`. Run ids are 48515006377 (STC A/A) to 48515184115 (LTC
fast 1%), in the order listed in the table.

### Measured M and pass SD by runner

<details>
<summary>Per runner CPU (Jobs as units for the interval; S is unchanged everywhere)</summary>

| Stage | Point | Runner (CPU, AVX-512) | Jobs | Passes | M [95%, jobs as units] | Within-job pass SD | Job-mean SD | S base/cand |
|---|---|---|---:|---:|---|---:|---:|---|
| STC | aa | EPYC 7763 (no AVX-512) | 7 | 210 | 0.9993 [0.9984, 1.0002] | 0.00599 | 0.00119 | (147, 147) |
| STC | aa | EPYC 9V45, AVX-512 | 4 | 120 | 0.9978 [0.9973, 0.9982] | 0.00516 | 0.00045 | (147, 147) |
| STC | aa | EPYC 9V74 80-Core, AVX-512 | 3 | 90 | 0.9990 [0.9968, 1.0012] | 0.00519 | 0.00196 | (147, 147) |
| STC | aa | EPYC 9V74 (no AVX-512) | 1 | 30 | 0.9994 | 0.00494 | nan | (147, 147) |
| STC | aa | Xeon Platinum 8573C, AVX-512 | 2 | 60 | 0.9979 [0.9959, 1.0000] | 0.00673 | 0.00145 | (147, 147) |
| STC | aa | Xeon 6973P-C, AVX-512 | 1 | 30 | 0.9993 | 0.00577 | nan | (147, 147) |
| STC | aa | Xeon 6975P-C, AVX-512 | 1 | 30 | 1.0020 | 0.00644 | nan | (147, 147) |
| STC | aa | Xeon Platinum 8370C, AVX-512 | 1 | 30 | 0.9998 | 0.00982 | nan | (147, 147) |
| STC | aa | all | 20 | 600 | 0.9990 [0.9984, 0.9996] | 0.00602 | 0.00140 | (147, 147) |
| STC | slow05 | EPYC 7763 (no AVX-512) | 5 | 150 | 0.9968 [0.9961, 0.9976] | 0.00521 | 0.00083 | (147, 147) |
| STC | slow05 | EPYC 9V45, AVX-512 | 5 | 150 | 0.9960 [0.9946, 0.9973] | 0.00420 | 0.00156 | (147, 147) |
| STC | slow05 | EPYC 9V74 80-Core, AVX-512 | 7 | 210 | 0.9970 [0.9958, 0.9982] | 0.00474 | 0.00165 | (147, 147) |
| STC | slow05 | Xeon 6975P-C, AVX-512 | 3 | 90 | 0.9888 [0.9874, 0.9902] | 0.00769 | 0.00125 | (147, 147) |
| STC | slow05 | all | 20 | 600 | 0.9955 [0.9941, 0.9969] | 0.00529 | 0.00320 | (147, 147) |
| STC | slow1 | EPYC 7763 (no AVX-512) | 5 | 150 | 0.9911 [0.9893, 0.9928] | 0.00790 | 0.00201 | (147, 147) |
| STC | slow1 | EPYC 9V45, AVX-512 | 7 | 210 | 0.9916 [0.9910, 0.9922] | 0.00527 | 0.00078 | (147, 147) |
| STC | slow1 | EPYC 9V74 80-Core, AVX-512 | 4 | 120 | 0.9928 [0.9918, 0.9939] | 0.00430 | 0.00108 | (147, 147) |
| STC | slow1 | EPYC 9V74 (no AVX-512) | 1 | 30 | 0.9904 | 0.00353 | nan | (147, 147) |
| STC | slow1 | Xeon 6975P-C, AVX-512 | 3 | 90 | 0.9851 [0.9842, 0.9859] | 0.00582 | 0.00075 | (147, 147) |
| STC | slow1 | all | 20 | 600 | 0.9907 [0.9895, 0.9919] | 0.00589 | 0.00278 | (147, 147) |
| STC | fast05 | EPYC 7763 (no AVX-512) | 5 | 150 | 1.0033 [1.0024, 1.0042] | 0.00534 | 0.00102 | (147, 147) |
| STC | fast05 | EPYC 9V45, AVX-512 | 4 | 120 | 1.0025 [1.0005, 1.0045] | 0.00469 | 0.00207 | (147, 147) |
| STC | fast05 | EPYC 9V74 80-Core, AVX-512 | 4 | 120 | 1.0040 [1.0038, 1.0042] | 0.00478 | 0.00021 | (147, 147) |
| STC | fast05 | EPYC 9V74 (no AVX-512) | 1 | 30 | 1.0046 | 0.00477 | nan | (147, 147) |
| STC | fast05 | Xeon Platinum 8573C, AVX-512 | 2 | 60 | 1.0088 [1.0069, 1.0107] | 0.00757 | 0.00136 | (147, 147) |
| STC | fast05 | Xeon 6973P-C, AVX-512 | 1 | 30 | 1.0113 | 0.00760 | nan | (147, 147) |
| STC | fast05 | Xeon 6975P-C, AVX-512 | 3 | 90 | 1.0108 [1.0088, 1.0127] | 0.00961 | 0.00170 | (147, 147) |
| STC | fast05 | all | 20 | 600 | 1.0054 [1.0039, 1.0070] | 0.00630 | 0.00350 | (147, 147) |
| STC | fast1 | EPYC 7763 (no AVX-512) | 5 | 150 | 1.0072 [1.0062, 1.0082] | 0.00633 | 0.00110 | (147, 147) |
| STC | fast1 | EPYC 9V45, AVX-512 | 3 | 90 | 1.0080 [1.0069, 1.0090] | 0.00438 | 0.00095 | (147, 147) |
| STC | fast1 | EPYC 9V74 80-Core, AVX-512 | 6 | 180 | 1.0091 [1.0084, 1.0098] | 0.00502 | 0.00088 | (147, 147) |
| STC | fast1 | EPYC 9V74 (no AVX-512) | 2 | 60 | 1.0072 [1.0057, 1.0087] | 0.00549 | 0.00107 | (147, 147) |
| STC | fast1 | Xeon Platinum 8573C, AVX-512 | 1 | 30 | 1.0166 | 0.01850 | nan | (147, 147) |
| STC | fast1 | Xeon 6975P-C, AVX-512 | 2 | 60 | 1.0141 [1.0096, 1.0185] | 0.00974 | 0.00317 | (147, 147) |
| STC | fast1 | Xeon Platinum 8370C, AVX-512 | 1 | 30 | 1.0130 | 0.00670 | nan | (147, 147) |
| STC | fast1 | all | 20 | 600 | 1.0093 [1.0080, 1.0106] | 0.00723 | 0.00296 | (147, 147) |
| LTC | aa | EPYC 7763 (no AVX-512) | 6 | 96 | 1.0028 [1.0006, 1.0050] | 0.00419 | 0.00271 | (1321, 1321) |
| LTC | aa | EPYC 9V45, AVX-512 | 5 | 80 | 1.0000 [0.9998, 1.0003] | 0.00279 | 0.00027 | (1321, 1321) |
| LTC | aa | EPYC 9V74 80-Core, AVX-512 | 2 | 32 | 0.9992 [0.9991, 0.9992] | 0.00410 | 0.00003 | (1321, 1321) |
| LTC | aa | Xeon Platinum 8573C, AVX-512 | 1 | 16 | 1.0017 | 0.00696 | nan | (1321, 1321) |
| LTC | aa | Xeon 6973P-C, AVX-512 | 1 | 16 | 1.0037 | 0.01154 | nan | (1321, 1321) |
| LTC | aa | Xeon 6975P-C, AVX-512 | 1 | 16 | 0.9986 | 0.00383 | nan | (1321, 1321) |
| LTC | aa | all | 16 | 256 | 1.0012 [1.0001, 1.0023] | 0.00484 | 0.00231 | (1321, 1321) |
| LTC | slow05 | EPYC 7763 (no AVX-512) | 4 | 64 | 0.9989 [0.9970, 1.0007] | 0.00439 | 0.00191 | (1321, 1321) |
| LTC | slow05 | EPYC 9V45, AVX-512 | 1 | 16 | 0.9952 | 0.00254 | nan | (1321, 1321) |
| LTC | slow05 | EPYC 9V74 80-Core, AVX-512 | 3 | 48 | 0.9975 [0.9956, 0.9995] | 0.00353 | 0.00177 | (1321, 1321) |
| LTC | slow05 | Xeon Platinum 8573C, AVX-512 | 2 | 32 | 0.9886 [0.9865, 0.9907] | 0.00756 | 0.00156 | (1321, 1321) |
| LTC | slow05 | Xeon 6973P-C, AVX-512 | 1 | 16 | 0.9892 | 0.00486 | nan | (1321, 1321) |
| LTC | slow05 | Xeon 6975P-C, AVX-512 | 1 | 16 | 0.9865 | 0.00433 | nan | (1321, 1321) |
| LTC | slow05 | all | 12 | 192 | 0.9947 [0.9918, 0.9976] | 0.00481 | 0.00513 | (1321, 1321) |
| LTC | slow1 | EPYC 7763 (no AVX-512) | 5 | 80 | 0.9945 [0.9933, 0.9956] | 0.00512 | 0.00131 | (1321, 1321) |
| LTC | slow1 | EPYC 9V45, AVX-512 | 2 | 32 | 0.9924 [0.9896, 0.9953] | 0.00593 | 0.00205 | (1321, 1321) |
| LTC | slow1 | EPYC 9V74 80-Core, AVX-512 | 4 | 64 | 0.9912 [0.9904, 0.9920] | 0.00359 | 0.00084 | (1321, 1321) |
| LTC | slow1 | Xeon 6973P-C, AVX-512 | 1 | 16 | 0.9820 | 0.00673 | nan | (1321, 1321) |
| LTC | slow1 | all | 12 | 192 | 0.9920 [0.9899, 0.9941] | 0.00499 | 0.00368 | (1321, 1321) |
| LTC | fast05 | EPYC 7763 (no AVX-512) | 3 | 48 | 1.0015 [0.9991, 1.0038] | 0.00543 | 0.00208 | (1321, 1321) |
| LTC | fast05 | EPYC 9V45, AVX-512 | 1 | 16 | 1.0070 | 0.00872 | nan | (1321, 1321) |
| LTC | fast05 | EPYC 9V74 80-Core, AVX-512 | 5 | 80 | 1.0049 [1.0032, 1.0065] | 0.00413 | 0.00190 | (1321, 1321) |
| LTC | fast05 | EPYC 9V74 (no AVX-512) | 1 | 16 | 1.0047 | 0.00414 | nan | (1321, 1321) |
| LTC | fast05 | Xeon 6975P-C, AVX-512 | 2 | 32 | 1.0099 [1.0046, 1.0152] | 0.00866 | 0.00379 | (1321, 1321) |
| LTC | fast05 | all | 12 | 192 | 1.0050 [1.0031, 1.0069] | 0.00589 | 0.00337 | (1321, 1321) |
| LTC | fast1 | EPYC 7763 (no AVX-512) | 2 | 32 | 1.0092 [1.0092, 1.0093] | 0.00413 | 0.00000 | (1321, 1321) |
| LTC | fast1 | EPYC 9V45, AVX-512 | 2 | 32 | 1.0086 [1.0080, 1.0093] | 0.00257 | 0.00047 | (1321, 1321) |
| LTC | fast1 | EPYC 9V74 80-Core, AVX-512 | 6 | 96 | 1.0092 [1.0080, 1.0105] | 0.00390 | 0.00152 | (1321, 1321) |
| LTC | fast1 | Xeon Platinum 8573C, AVX-512 | 1 | 16 | 1.0168 | 0.01096 | nan | (1321, 1321) |
| LTC | fast1 | Xeon 6973P-C, AVX-512 | 1 | 16 | 1.0184 | 0.00566 | nan | (1321, 1321) |
| LTC | fast1 | all | 12 | 192 | 1.0105 [1.0086, 1.0125] | 0.00492 | 0.00344 | (1321, 1321) |
</details>

The rows marked **all** in that table are the summary:

- **Planted controls read larger on Intel, so they are not one size.** The nominal 0.5%
  control reads −0.3% on the EPYC models and −1.1% on the Xeon 6975P (STC). The nominal 1%
  control reads −0.55% on the EPYC 7763 (LTC) and −1.8% on the Xeon 6973P. The control is a
  CPU-cycle spin, so its share of a fit depends on how fast the rest of the fit runs on that
  CPU. This is the same finding as round three's lesson 4.
- **A/A offsets are small and of opposite sign.** STC reads 0.9990 [0.9984, 0.9996] and LTC
  reads 1.0012 [1.0001, 1.0023], so the old order effect (−0.48% to +0.14%) is gone. What
  remains is a per-runner-model offset of 0.1–0.3%: the EPYC 9V45 reads −0.22% on STC, and
  the EPYC 7763 reads +0.28% on LTC across 6 jobs. Its cause is not isolated. It is a tenth
  of δ, and it is the between-runner term that `sigma_runner` already models. The LTC A/A
  job-mean SD of 0.0023 against 0.0012 from pass noise implies about 0.0020 between runners.
- **Pass SD.** The A/A within-job SD is STC 0.00602 (job median 0.0057) and LTC 0.00484 (job
  median 0.0038). Against the floors of 0.005 and 0.0047, STC sits above its floor.

### Replay on the recorded passes

| Stage | Point | Jobs | Measured M | Test | Observed P(pass) [95%] | By vendor (pass/jobs) | Mean passes | Capped | Sim P(pass) at measured M | at nominal |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|
| STC | aa | 20 | 0.9990 | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | AMD 15/15; Intel 5/5 | 5.0 | 0 | 0.96 | 0.99 |
| STC | aa | 20 | 0.9990 | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | AMD 0/15; Intel 0/5 | 5.2 | 0 | 0.01 | 0.02 |
| STC | slow05 | 20 | 0.9955 | non-reg δ 1% | 16/20 = 0.80 [0.58, 0.92] | AMD 16/17; Intel 0/3 | 5.3 | 0 | 0.58 | 0.49 |
| STC | slow05 | 20 | 0.9955 | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | AMD 0/17; Intel 0/3 | 4.0 | 0 | 0.00 | 0.00 |
| STC | slow1 | 20 | 0.9907 | non-reg δ 1% | 2/20 = 0.10 [0.03, 0.30] | AMD 2/17; Intel 0/3 | 4.8 | 0 | 0.03 | 0.02 |
| STC | slow1 | 20 | 0.9907 | gainer g 1% | 0/20 = 0.00 [0.00, 0.16] | AMD 0/17; Intel 0/3 | 4.0 | 0 | 0.00 | 0.00 |
| STC | fast05 | 20 | 1.0054 | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | AMD 14/14; Intel 6/6 | 4.0 | 0 | 1.00 | 1.00 |
| STC | fast05 | 20 | 1.0054 | gainer g 1% | 11/20 = 0.55 [0.34, 0.74] | AMD 5/14; Intel 6/6 | 7.4 | 0 | 0.58 | 0.50 |
| STC | fast1 | 20 | 1.0093 | non-reg δ 1% | 20/20 = 1.00 [0.84, 1.00] | AMD 16/16; Intel 4/4 | 4.0 | 0 | 1.00 | 1.00 |
| STC | fast1 | 20 | 1.0093 | gainer g 1% | 19/20 = 0.95 [0.76, 0.99] | AMD 15/16; Intel 4/4 | 4.5 | 0 | 0.97 | 0.99 |
| LTC | aa | 16 | 1.0012 | non-reg δ 1% | 16/16 = 1.00 [0.81, 1.00] | AMD 13/13; Intel 3/3 | 4.3 | 0 | 1.00 | 0.99 |
| LTC | aa | 16 | 1.0012 | gainer g 1% | 1/16 = 0.06 [0.01, 0.28] | AMD 1/13; Intel 0/3 | 4.8 | 0 | 0.08 | 0.06 |
| LTC | slow05 | 12 | 0.9947 | non-reg δ 1% | 8/12 = 0.67 [0.39, 0.86] | AMD 8/8; Intel 0/4 | 5.4 | 0 | 0.33 | 0.39 |
| LTC | slow05 | 12 | 0.9947 | gainer g 1% | 0/12 = 0.00 [0.00, 0.24] | AMD 0/8; Intel 0/4 | 4.0 | 0 | 0.00 | 0.00 |
| LTC | slow1 | 12 | 0.9920 | non-reg δ 1% | 4/12 = 0.33 [0.14, 0.61] | AMD 4/11; Intel 0/1 | 5.2 | 0 | 0.09 | 0.06 |
| LTC | slow1 | 12 | 0.9920 | gainer g 1% | 0/12 = 0.00 [0.00, 0.24] | AMD 0/11; Intel 0/1 | 4.0 | 0 | 0.00 | 0.00 |
| LTC | fast05 | 12 | 1.0050 | non-reg δ 1% | 12/12 = 1.00 [0.76, 1.00] | AMD 10/10; Intel 2/2 | 4.4 | 0 | 1.00 | 1.00 |
| LTC | fast05 | 12 | 1.0050 | gainer g 1% | 6/12 = 0.50 [0.25, 0.75] | AMD 4/10; Intel 2/2 | 5.6 | 0 | 0.39 | 0.39 |
| LTC | fast1 | 12 | 1.0105 | non-reg δ 1% | 12/12 = 1.00 [0.76, 1.00] | AMD 10/10; Intel 2/2 | 4.1 | 0 | 1.00 | 1.00 |
| LTC | fast1 | 12 | 1.0105 | gainer g 1% | 12/12 = 1.00 [0.76, 1.00] | AMD 10/10; Intel 2/2 | 4.2 | 0 | 0.99 | 0.99 |
"Sim at nominal" bootstraps the A/A batch at the stated M: for each simulated job, a
random A/A job's within-job residuals plus a random A/A job offset. It is the test's
operating characteristic on these runners, free of the controls' CPU dependence.

Observed and simulated rates agree wherever the control reads at its nominal size. Where
they differ, the vendor split explains it:

- STC slow 0.5%: 16/17 AMD jobs pass, reading −0.3%, and 0/3 Intel jobs pass, reading −1.1%.
- LTC slow 0.5%: 8/8 AMD pass, 0/4 Intel.
- LTC slow 1%: all 4 passes are EPYC 7763 jobs, where the control reads −0.55%.

In each case the control's size differs by vendor. The test's rate at a given true M does
not.

### Pass probability at the nominal points (bootstrap, 6000 trials)

| Stage | Floor | Cap | Test | P(pass) at −1% | −0.5% | 0 | +0.5% | +1% | Capped (worst) | Mean passes at 0 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| STC | 0.005 | 30 | non-reg | 0.018 | 0.493 | 0.990 | 1.000 | 1.000 | 0.005 | 4.8 |
| STC | 0.005 | 30 | gainer | 0.000 | 0.000 | 0.018 | 0.494 | 0.988 | 0.004 | 4.8 |
| STC | 0.006 | 30 | non-reg | 0.016 | 0.488 | 0.992 | 1.000 | 1.000 | 0.009 | 5.0 |
| STC | 0.006 | 30 | gainer | 0.000 | 0.000 | 0.017 | 0.493 | 0.991 | 0.010 | 5.0 |
| LTC | 0.0047 | 16 | non-reg | 0.060 | 0.391 | 0.988 | 0.999 | 1.000 | 0.049 | 4.4 |
| LTC | 0.0047 | 16 | gainer | 0.000 | 0.001 | 0.062 | 0.390 | 0.987 | 0.049 | 4.5 |
| LTC | 0.005 | 16 | non-reg | 0.061 | 0.388 | 0.989 | 0.999 | 1.000 | 0.057 | 4.5 |
| LTC | 0.005 | 16 | gainer | 0.000 | 0.000 | 0.060 | 0.391 | 0.988 | 0.057 | 4.5 |

The floor barely matters: sample SD is above both candidate floors after a few passes.
Capped tests occur only near −0.5% (and +0.5% for the gainer), the indifference point; a capped
non-regression test is *inconclusive* and goes to the owner. At −1%, capped is 0.5%.

**LTC non-regression passes a true −1% at 6.0%, above the designed 5%.** Without the
job offsets (residuals only) the rate is 0.2%. So the excess comes entirely from the
per-runner offsets that one runner's SPRT cannot see. A merge needs both STC and LTC to pass,
on separate runners. The rate at which a −1% change gets through both is therefore about
0.018 × 0.060 ≈ 0.1%. This is a known property, not a reason to change δ.

### Speed mode: pooled gainer, 3 runners × 8 passes

All 3-job combinations of the recorded LTC jobs, first 8 passes each, through
`pool.combine`'s rule:

| Point | Jobs | Combinations | P(pass) | Sim P(pass) at measured M (A/A-bootstrap runners) |
|---|---:|---:|---:|---:|
| aa | 16 | 560 | 0.02 | 0.07 |
| slow05 | 12 | 220 | 0.00 | 0.00 |
| slow1 | 12 | 220 | 0.00 | 0.00 |
| fast05 | 12 | 220 | 0.73 | 0.80 |
| fast1 | 12 | 220 | 1.00 | 1.00 |
Bootstrap at the nominal points (6000 trials) for two values of `sigma_runner`:

| sigma_runner | P(pass) at 0 | +0.5% | +1% |
|---:|---:|---:|---:|
| 0.0025 | 0.018 | 0.900 | 0.999 |
| 0.003 | 0.015 | 0.845 | 0.999 |

With the policy value 0.0025, the false pass rate at no change is 1.8% (≤ α = 5%) and power
at +1% is 0.999. At the measured between-runner SD (0.0020), 0.0025 stays conservative.

### Recommendation for sign-off

| Value | Now | Recommended | Evidence |
| --- | --- | --- | --- |
| δ | 1% | **1%** | non-reg: P(pass) 0.99 at no change, 0.02 (STC) / 0.06 (LTC) at −1%, about 0.001 for both stages |
| g | 1% | **1%** | gainer: P(pass) 0.02 (STC) / 0.06 (LTC) at no change, 0.99 at +1%. Speed mode pooled: 0.018 and 0.999 |
| δ_accuracy | 2% | **2%** | not re-measured (round two); the order fix only removes a bias |
| STC σ floor | 0.005 | **0.006** | the floor rule (floor = measured A/A pass SD, rounded): 0.00602. Effect on every probability ≤ 0.005 |
| LTC σ floor | 0.0047 | **0.0048** | same rule: 0.00484. No measurable effect |
| min passes | 4 | **4** | mean passes 4.0–5.4 at the decision points |
| STC cap | 30 | **30** | capped ≤ 1% (worst case, at ±0.5%) |
| LTC cap | 16 | **16** | capped ≤ 5.7% (worst case, at ±0.5%, where inconclusive is the right answer); 0.5% at ±1% |
| speed runners × passes | 3 × 8 | **3 × 8** | see above |
| `sigma_runner` | 0.0025 | **0.0025** | measured about 0.0020 |
| pre-release passes | 14 | **14** | ±0.25% at pass SD 0.0048 |

The only changes are the two floors. They follow the rule the floors were set by, and they
change no probability measurably, so keeping 0.005 and 0.0047 is equally defensible.

## #151 reworked (owner, 2026-12-10)

#151 was retargeted to `dev-3-0` and reworked:

- **Rust.** The trace and `max_steps` move out of the per-step loop when they are off. They
  now live in one `Option<Box<Observer>>` in `Tracker`. `solve` picks
  `run::<F, BOUNDED, OBSERVED>` once per fit, so an unobserved fit runs the dev-3-0 loop
  plus one `steps` increment.
- **Python.** Multi-start bookkeeping is slimmed: a single start takes a direct path, and
  the extra result tuple is `None` when no feature is used.

Head `6ceb555`, Gate: feature.

Local measurement with the gate's engine against the `dev-3-0` build, on an Intel Xeon @
2.30 GHz with AVX-512:

| Build | Stage, passes | M [95%] |
| --- | --- | --- |
| #151 as merged on its branch | STC | 0.9851 |
| rework v3 | LTC, 8 | 1.0012 [0.9994, 1.0029] |
| rework v4 (`6ceb555`) | STC, 40 | 0.9994 [0.9972, 1.0015] |

S was unchanged in every run.

**Hosted gate** (run 48521101712, base `ec687b8`, EPYC 9V74 with AVX-512): **FAIL**. STC
non-regression failed after 5 passes, LLR −4.06, M 0.9906 [0.9842, 0.9971]; S was 147 → 147.
LTC did not run. Under the rules, this is reported and not re-run.

What the data says about the cause:

- The per-case log ratios of the hosted run do not correlate with the local run's
  (r = −0.08 over 147 cases), so no single case explains the gap.
- The hosted losses are largest on short fits: `synthetic/linear` reads 0.971 and
  `scale/exp_mixture_p2` 0.965. That pattern fits a fixed per-fit cost that is larger on
  the EPYC 9V74 than on the local Xeon.
- This is a hypothesis. Confirming it needs a measurement on a 9V74, which would be a
  re-run, so it was not done.

The owner decides whether to close #151 and #152.
