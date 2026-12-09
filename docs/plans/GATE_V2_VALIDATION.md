# Gate v2 cold re-run (PLAN_0_3_0.md §8)

**Status: stopped at row 2.** Row 2 disagrees with its expected result. As instructed, the
re-run stopped there and is reported to the owner. Rows 3–9 have not been run.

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
| 1 | 48397110068 | STC, feature + Perf | Non-regression passes | **PASS** | 4 | +9.51 | 1.0021 [0.9967, 1.0075] | b4da2b513e67 → same; 146 → 146; 0/0 |
| 1 | 48397124015 | LTC, feature + Perf | Non-regression passes | **PASS** | 4 | +4.67 | 0.9975 [0.9955, 0.9996] | b4da2b513e67 → same; 1323 → 1323; 0/0 |
| 2 | 48397137804 | STC, **speed** | Functional; quality holds; speed-up passes speed mode if ≥ g | **FAIL**: "speed mode needs a functional change; the bench hash is unchanged" | — | — | — | 03dcd5ac0b39 → same; 146 → 146; 0/0 |
| 2 | 48397150608 | STC, feature (#154's declared mode) | — | **PASS**, timing skipped | — | — | — | 03dcd5ac0b39 → same; 146 → 146; 0/0 |
| 2 | 48397165920 | LTC, feature + Perf (diagnostic) | — | **PASS** (non-regression) | 4 | +26.87 | 1.0098 [1.0093, 1.0103] | 03dcd5ac0b39 → same; 1320 → 1320; 0/0 |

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
