# Kimi-dev persistent backlog

Updated: 2026-12-03 (session start)

## Active
- [ ] Review open PRs #40-#44; merge only changes that survive correctness review.
- [x] Establish clean Kimi-dev baseline: Rust tests (31), Python tests (182 passed/15 skipped), lint. Quick performance numbers pending.
- [ ] Profile before optimising; prioritise hot-path runtime and allocation/cache behaviour.

## Next candidates
- [x] PR #41: merged reliability-first loss-floor/SVD subset (d74216c / merge 6c9b5a3); hard 5 ms restart cap excluded. Quick-micro 2.64x, MGH success unchanged.
- [x] PR #42: merged hardened malformed-job isolation into Kimi-dev (5baf8d0 + merge 8454cba; formatting 5c75aff). Merged suite 189 passed/15 skipped.
- [x] PRs #43/#44: merged stable prior/final posterior implementation (53bb18d / merge 5793964); merged Python suite 201 passed/15 skipped.
- [x] Runtime E1: merged VarPro coefficient/refinement scratch (38e33b8 / merge b72ad7b). Exact bit/trajectory parity; median total gain small (~0.2–0.4%) but allocations removed and small cases improve.
- [x] Runtime E2: clock consolidation measured 1.0021x (noise); rejected unmerged rather than adding Tracker complexity.
- [x] Runtime E3: LM per-damping scratch measured 0.9907x and small-case slowdowns; rejected unmerged.
- [x] Lazy VarPro basis investigation: U is already lazy; exp16 accepts ~92% of trials, so deferral saves little. V-only/U-from-RV changes numerics and need a new SVD certificate; no implementation justified now.
- [ ] Runtime E4: reuse Gaussian-prior residual scratch and benchmark EB short curves.
- [x] Build E5: merged empty default Cargo features + nalgebra without macros (77e98c3 / merge 36eb364). Slim dependency tree 20→15 crates; all 43 Rust tests pass with and without bench.
- [x] Compile-time E6a: merged reusable Id-indexed differentiation memo (4fd956c/d310c7f), **2.138x** compile speedup with identical structure. Dependency pruning remains a possible follow-up.
- [ ] Build: compare thin-LTO/codegen-4 release against fat-LTO/codegen-1 for clean build time and release runtime; reject any meaningful runtime loss.
- [ ] Documentation: `wrap` is documented as (−π, π] but follows NumPy's [-π, π] at the negative cut; align doc/contract without an unmeasured modulo rewrite.
- [x] Special functions: fixed catastrophic `expwerfc` square-cancellation bug with FMA compensation and high-precision/adversarial tests (e6c4a00; merged b274237).
- [x] Queue correctness: fixed claim/cancel PID race (2961f5b/212722d); worker PID is never signalled as the child process group.
- [ ] Generate further adversarial numerical and batch API tests.
- [ ] Simplify duplicated solver/factorisation paths only with equivalence coverage.
- [ ] Clippy cleanup: two `chunks_exact(4)` suggestions in dot; preserve NaN-catching `!(d > 0.0)` with a targeted explanation/allow unless an equivalent codegen-safe form benchmarks cleanly.

## Later / blocked
- Full six-suite benchmark depends on optional downloaded datasets; use quick/native benches meanwhile.
