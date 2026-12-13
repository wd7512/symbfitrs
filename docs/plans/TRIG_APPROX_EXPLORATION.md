# Trigonometric approximations for faster fitting — exploration report

Branch: `explore/trig-approx` (local worktree `trig-pade-explore`, off `origin/dev`).
Status: exploration only. Nothing here is proposed for merge as-is; the default
build is bit-identical to `dev` (all 39 Rust tests pass, including the tape
bit-identity tests).

## TL;DR

Replacing libm `sin`/`cos` with Bhaskara, Padé, Taylor, or fused/polynomial
kernels does **not** produce a reliable end-to-end fit speedup on this machine
(Apple M5 Pro, generic aarch64 rustc target):

- Per-evaluation wins of ~20% (branchless Taylor/Padé kernels in tape-shaped
  loops) are washed out by step-count changes: a 1–5 ulp model perturbation
  changes LM trajectories, and on few-step VarPro fits ±1 step costs more than
  the evaluation saving (p=50 far: 7→13 steps, 1.77→2.84 ms; p=99: 1→5 steps,
  4.43→8.22 ms).
- On the argument order real fits actually produce (x columns mostly
  monotonic ⇒ sin arguments monotonic within a column), platform libm is
  already fast — quadrant branches predict perfectly and small-argument fast
  paths engage (~1.7 ns/elem in-tape vs ~5 ns/elem on shuffled arguments).
- Coarse approximations (Bhaskara, max err 1.6e-3; Taylor-5, ~1e-10) only win
  under a two-phase "approximate → exact polish" scheme, and only in a minority
  of cases (Bhaskara chain: 2.3× on one many-step case, 15% on chirp; 5–11×
  *slower* on VarPro mixtures, where the distorted model takes many more
  steps, sometimes to absurd parameters ~1e10).
- `sin(x) = x` for x≪1 is a non-starter here: <0.01 arguments are 0.1–1.6% of
  evaluations in every instrumented fit, and the branch itself costs more than
  it saves on unordered data (9.4 ns/elem measured).

The one robust, transferable finding is a *prerequisite*, not a speedup: a
per-element libm fallback branch inside the approximation **scalarises the
tape loop** (3.0 vs 1.5 ns/elem). Any future kernel must be branchless with a
separate fixup pass for |x| > 1e6 lanes (validated: 1.7 ns/elem).

Whether the picture differs on the x86-64 gate runners (generic SSE2 target,
glibc scalar libm, no FMA contraction in generic Rust) is genuinely unknown
from local evidence — see "Platform caveats". A `Gate: speed` PR is the only
way to measure that, and this report's recommendation is not to spend one on
the unconditional replacement; the conditional (per-fit, coarse-phase) design
sketched at the end is the only variant with a plausible mechanism left.

## Where sin/cos actually execute

- `src/tape.rs:296-298` — tape tags 7/8/9 call `f64::sin/cos/tan` in the
  generic `unary` slice loop. This is the only dynamic evaluation site.
- `src/expr.rs:198-207` — symbolic differentiation: d(sin)=cos, d(cos)=−sin,
  d(tan)=1/cos². So a model containing sin needs **both** sin and cos in its
  Jacobian tape, as separate register passes.
- `src/tape.rs:371-387` (`Bound::new`) — parameter-independent registers are
  evaluated once at bind time. Static trig (e.g. `cos(k·π·x)` designs,
  NIST ENSO's fixed harmonics) never reaches the per-iteration path; only
  trig of parameter-dependent arguments is a candidate.
- `src/expr.rs:23-45` — constant folding at compile time uses libm; negligible
  volume, left exact in the prototype.
- Routes (`src/fit.rs`): VarPro (separable) evaluates the `sep` tape (sin
  basis) per residual and `fj_nonlin` (cos derivative) per Jacobian, plus an
  SVD/QR of Φ per residual. Full LM evaluates `f` per trial and `fj` per
  iteration, plus one Jacobian factorisation per iteration.

## Candidates and accuracy

All candidates share a Cody–Waite π/2 reduction
(k = round-to-nearest via the 2⁵² magic constant, r = x − k·HI − k·LO with
glibc's HI/LO; decimal-verified HI+LO = π/2 to 4e-21 — note the commonly
copied LO2 term must *not* be subtracted with these constants, doing so costs
k·6.1e-17, measured). Errors below are max |err| vs `f64::sin` over random
grids (200k pts/range, `bench/trigexplore/micro-v2.txt`):

| candidate | [0,π/4] | [0,2π] | [0,100] | [0,1e6] |
|---|---|---|---|---|
| libm crate `sin` | 1.1e-16 | 1.1e-16 | 1.1e-16 | 1.1e-16 |
| Bhaskara I (+π reduction) | 1.6e-3 | 1.6e-3 | 1.6e-3 | 1.6e-3 |
| Taylor sin deg 11 (K=5) | 6.9e-12 | 1.1e-10 | 1.1e-10 | 1.1e-10 |
| Taylor sin deg 13 (K=6) | 2.0e-14 | 3.9e-13 | 3.9e-13 | 3.9e-13 |
| Taylor sin deg 15 (K=7) + cos deg 16 | 1.1e-16 | 1.1e-15 | 1.1e-15 | 1.1e-15 |
| Padé sin/x [3/2] (hw) | 3.6e-12 | 3.6e-12 | 3.6e-12 | 3.6e-12 |
| Padé sin/x [4/3], cos [4/4] | 2.2e-16 | 2.2e-16 | 2.2e-16 | 2.2e-16 |
| Estrin deg 15/16 | 2.2e-16 | 1.1e-15 | 1.2e-15 | 1.2e-15 |
| sin(x)=x for \|x\|<0.01 | 1.7e-7 | — | — | — |

Padé coefficients were derived by exact rational arithmetic from the Taylor
series (generator in the exploration history; values in
`bench/trigexplore/micro/src/main.rs`). Key structural facts:

- **Derivative consistency is available for free with Taylor**: cos truncated
  at the matching degree *is* the exact derivative of the sin truncation, so
  LM sees a consistent (residual, Jacobian) pair for the perturbed model.
  Padé pairs (sin [4/3] + cos [4/4]) are not exact derivatives of each other,
  but the inconsistency is O(1e-16) — harmless. Bhaskara admits an exact
  derivative pair too: with w = u(π−u), D = 5π²−4w on the π-reduced argument,
  cos ≈ (−1)^k · 16(π−2u)·5π²/D² (unit-tested against central differences in
  `src/trig.rs`).
- Full-precision Taylor (K=7 sin / K=8 cos) is flat at ~5 ulp out to |x|=1e6
  with the corrected constants. Beyond ~1e6 the reduction degrades;
  production code needs the fixup pass (below), not a per-element branch.

## Micro-benchmarks (Apple M5 Pro, generic aarch64, release)

Two loop shapes matter: the scalar accumulation loop (`acc += f(x)`, what a
naive loop compiles to) and the tape-shaped slice map (`out[i] = f(xs[i])`).
They differ by 2–3× for branchless kernels because only the map form
vectorises (NEON, 2×f64).

ns/elem, sin (best of 7×8 passes over 2¹⁸ pts; full tables in `micro-v2.txt`):

| form | args | f64::sin | libm crate | Bhaskara | Taylor7 branchless | Padé[4/3] branchless |
|---|---|---|---|---|---|---|
| scalar | random [0,2π] | 5.5 | 8.1 | 1.5 | 3.3 | 3.3 |
| scalar | random [0,π/4] | 1.4 | 2.1 | 1.5 | 3.3 | 3.3 |
| slice map | random [0,2π] | 5.0 | — | 0.65 | 1.5 | 1.5 |
| slice map | sorted [0,4π] | 1.7 | — | — | 1.5 | — |

Findings:

1. **Argument order dominates libm cost.** Shuffled arguments: 5.0 ns/elem.
   Monotonic arguments (what fits produce): 1.7 ns/elem — quadrant branches
   predict and Apple's small-argument fast paths engage. Branchy quadrant
   reconstruction shows the same effect in reverse (6.9 ns shuffled vs
   1.7–2.3 sorted): always ship branchless reconstruction.
2. **Fused sincos ≈ separate passes when vectorised.** Taylor6 pair fused
   1.59 ns/pair vs two separate passes 1.28 ns/pair (separate wins slightly —
   one output stream per pass). Unfused tape passes are not the bottleneck;
   a sincos tape instruction is not worth the layout surgery (and `src/tape.rs`
   has 3 production lines of budget headroom: 377/380).
3. **Padé ≈ Taylor at full precision** (1.50 vs 1.46 ns/elem map) — the vector
   division is not the bottleneck at 2-wide NEON. Padé[3/2] (3.6e-12) is
   interesting only for a hypothetical cheap mode: same cost class as
   Taylor K=5 (1.1e-10) at 30× the accuracy.
4. **Estrin loses to Horner** here (1.84 vs 1.59 fused pair): constant
   divisions in the Estrin form and higher instruction count; Horner chains
   overlap fine out-of-order.
5. **The fallback-branch trap** (`bench/trigexplore/alias.txt`): tape-shaped
   same-buffer loop, branchless kernel: 1.45 ns/elem. Adding
   `if |x|>1e6 { x.sin() } else { kernel }` per element: **3.01 ns/elem** —
   the loop scalarises. Branchless kernel + separate fixup scan: 1.70.
   This also explains why the first in-crate prototype was slower everywhere
   (3.44 ns/elem in-tape) until the branch was removed (1.89).
6. **Small-argument shortcuts**: `sin(x)=x` if |x|<0.01 runs 0.63 ns/elem when
   always taken vs libm 1.16, but 9.4 ns/elem on mixed arguments
   (misprediction carousel). Measured argument histograms (below) show <1.6%
   of fit evaluations are even in that bucket. Not worth it.

## Prototype in this branch

- `src/trig.rs` — policy kernels: exact (default), `trig-approx`
  (Taylor 7/8 branchless), `trig-cheap` (Taylor 5/5, derivative-consistent,
  ~1e-10), `trig-bhaskara` (Bhaskara pair, ~1.6e-3). Features are mutually
  exclusive by precedence in `pair()`; `trig-stats` feature enables the
  argument-magnitude counters in `trig::stats_snapshot()`.
- `src/tape.rs:296-297` — tags 7/8 dispatch to `trig::sin_eval/cos_eval`;
  default build calls `f64::sin/cos` directly (no pair computation, no
  counters — verified bit-identical by the existing tape tests).
- `tan` stays exact in all modes (its Jacobian tape uses cos, so cheap modes
  get an O(ε) Jacobian inconsistency through tan — acceptable for coarse
  phases, noted for production).
- Harnesses: `bench/trigexplore/micro` (micro-benchmarks + error survey +
  aliasing/fallback isolation), `bench/trigexplore/fitbench` (fit-level A/B:
  `fit-bench` cases + `tapebench` raw-tape timings; env hooks
  `FITBENCH_OUT`/`FITBENCH_IN`/`FITBENCH_BUDGET_MS` chain two-phase fits
  across builds). Raw outputs: `bench/trigexplore/*.txt`.

## In-tape timings (branchless builds, best of 9×200 evals)

ns/elem (per observation; sinmix rows have 25 trig ops per observation):

| tape | exact | approx (T7/8) | cheap (T5) | Bhaskara |
|---|---|---|---|---|
| `sin(a*x)`, m=5000 | 1.86 | 1.89 | 1.49 | 0.90 |
| damped osc `f`, m=5000 | 4.89 | 4.01 | 4.43 | 2.62 |
| damped osc `fj`, m=5000 | 5.99 | 6.12 | 5.31 | 3.91 |
| sinmix p=50 `sep`, m=200 | 56.8 | 45.9 | 33.3 | 20.0 |
| sinmix p=50 `fj`, m=200 | 123.1 | 102.5 | 76.4 | 45.0 |

Per-evaluation, the approximations do win (up to ~3× for Bhaskara on
trig-only tapes, ~20% for full-precision Taylor on mixed tapes). The damped
`f` tape shows the dilution: `exp` is untouched by any trig policy.

## Argument magnitudes in real fits

From `trig-stats` counters over full fits (`fit-approx.txt` run with stats):

| case | <0.01 | 0.01–π/4 | π/4–π | π–4π | 4π–100 | >100 |
|---|---|---|---|---|---|---|
| sinmix p=10 near | 1.6% | 14.7% | 38.1% | 45.7% | 0% | 0% |
| sinmix p=50 near | 0.5% | 15.5% | 37.4% | 46.6% | 0% | 0% |
| sinmix p=99 near | 0.4% | 17.9% | 35.2% | 43.5% | 2.9% | 0% |
| damped osc | 0.1% | 3.8% | 11.4% | 45.6% | 39.1% | 0% |
| chirp | 0.1% | 4.5% | 8.5% | 11.3% | 44.7% | 30.9% (≤1e4) |

Arguments live overwhelmingly in [π/4, 4π] — a few periods, monotonic within
each column (x sorted, one frequency per term). This is libm's friendly
regime and the polynomial kernels' fast regime simultaneously; neither side
has a structural edge locally. Large-argument divergence (|x|>1e6) never
occurred in these fits, but a production kernel still needs the fixup pass
for adversarial starts.

## Fit-level A/B (median wall, converged unless noted)

`bench/trigexplore/fit-*.txt`. Identical problems, starts, budgets (120 s).

| case | exact | approx T7/8 | cheap T5 | Bhaskara |
|---|---|---|---|---|
| sinmix p=10 near (5361 steps) | 24.9 ms | 24.7 (5361) | 4.15 (642)† | 0.33 (34)† |
| sinmix p=10 far (12871 steps) | 59.6 | 58.9 (12870) | 5.89 (1349)† | 0.51 (90)† |
| sinmix p=50 near | 1.36 (5 st) | 1.62 (6) | 3.56 (14)† | 9.11 (52)† |
| sinmix p=50 far | 1.77 (7) | 2.84 (13) | 4.29 (19)† | 16.6 (133)† |
| sinmix p=99 near | 4.43 (1) | 8.22 (5) | 12.1 (7)† | 8.55 (4)† |
| expmix p=50 (control) | 1.08 | 1.08 | 1.08 | 1.09 |
| damped osc m=5000 | 0.52 | 0.53 | 0.49† | 0.49† |
| chirp m=5000 (local min) | 5.05 (76) | 4.76 (76) | 4.25 (76) | 3.38 (74) |
| a·sin(bx)cos(cx)+dx | 0.59 | 0.63 | 0.54† | 0.49† |

† stopped at the *approximate model's* loss floor (cheap ~1e-17…1e-23,
Bhaskara ~1e-5…1e-9), not the true optimum — single-phase times for
cheap/Bhaskara are **not** comparable to exact. Full-precision approx reaches
the true floor (~1e-30) in all cases.

Two-phase totals (coarse phase + exact polish from its parameters, chained
across builds; polish measured on the exact build):

| case | exact direct | Bhaskara→exact | cheap→exact |
|---|---|---|---|
| sinmix p=10 near | 24.9 | **10.8** (0.33+10.5) | 28.0 (4.15+23.9) |
| sinmix p=10 far | 59.6 | 62.2 (0.51+61.7) | 61.8 (5.89+54.7) |
| sinmix p=50 near | 1.36 | 10.2 (9.11+1.07) | 4.71 (3.56+1.15) |
| sinmix p=50 far | 1.77 | 18.8 (16.6+2.14) | 5.94 (4.29+1.65) |
| sinmix p=99 near | 4.43 | 21.6 (8.55+13.1) | 24.0 (12.1+11.9) |
| damped osc | 0.52 | 0.76 (0.49+0.27) | 0.62 (0.49+0.14) |
| chirp | 5.05 | **4.29** (3.38+0.91) | 4.35 (4.25+0.09) |
| sin·cos | 0.59 | 0.83 (0.49+0.34) | 0.67 (0.54+0.13) |

Reading: the coarse phases sometimes move the iterate into a better basin
geometry (p=10 near polish: 2251 steps vs 5361 direct), but on VarPro
mixtures the distorted model takes far more steps itself (52–133 vs 5–7) and
can land on grid-aliasing parameters (|Δθ| up to 1e10), making the chain
5–11× slower overall. Cheap (1e-10) loses everywhere: its phase stops at its
own floor leaving the same valley crawl for the polish.

## Time-share ceilings

Even a free trig evaluation caps the gain (tape time × trig share of tape):

- Damped osc (Full, few steps): tapes ≈ 82% of fit wall; sin ≈ 39% of `f`
  tape, sin+cos ≈ 62% of `fj` tape ⇒ trig ≈ 40% of fit. A 20% trig saving
  ⇒ ~8% fit saving (measured: parity).
- Sinmix p=50 (VarPro): tapes ≈ 24% of fit (rest: Φ factorisations,
  projections, LM algebra); trig ceiling ≈ 20%, realistic ≤4% (measured:
  slower, due to steps).

## Platform and gate caveats (why local ≠ gate)

- Local: Apple M5 Pro, rustc generic aarch64 (NEON + FMA available;
  `mul_add` emits FMA). The gate builds generic x86-64 (SSE2 baseline, **no
  FMA contraction** — `mul_add` becomes mul+add pairs) and times on hosted
  Xeons with native glibc libm dispatch for the *baseline* quality run
  disabled via `GLIBC_TUNABLES=-AVX2,-FMA,-AVX512F` (`bench/gate/run.py`
  `PORTABLE_ENV`); timing runs native. A branchless polynomial that vectorises
  to 2×f64 SSE2 at ~2× the op count could plausibly beat scalar glibc sin
  there even though it ties here. **Not measured** — only a gate run can say.
- The gate's quality panel requires no lost case; a 5-ulp perturbation
  changes step counts (observed: 1→5 steps on p=99) but all local fits still
  converged to ~1e-30. "Comfortably solved" panel cases presumably tolerate
  this; frontier cases are the risk.
- Gate architecture rules constrain any production version: no `unsafe`
  (plain computation only), per-fit (not per-step) policy choice — the
  CONTRIBUTING.md lesson from #151 — `src/trig.rs` needs a `BUDGETS` entry
  in `tests/unit/test_architecture.py` (195 production lines; editing tests
  is a needs-owner lane), `src/tape.rs` has 3 lines of headroom, and Cargo
  feature additions / test changes route to the owner regardless.

## If pursued: the only design with a mechanism left

1. **Per-fit policy, compile-time selected** (const-generic like
   `BOUNDED` in `solvers/core.rs`), decided once per fit from cheap
   model/budget features — never a per-element or per-step check.
2. **Branchless kernel + fixup scan**: tape `Sin`/`Cos` instructions get a
   dedicated kernel (not generic `unary(f)`): vectorisable branchless
   polynomial for all lanes, then a scan pass recomputing |x|>1e6/non-finite
   lanes with libm into their slots. (Micro-validated: 1.70 vs 3.01 ns/elem.)
3. **Derivative-consistent pairs**: Taylor truncations (cos = d(sin)/dr
   exactly) for both cheap and full modes; Padé[3/2] is the accuracy upgrade
   if a cheap mode is ever wanted.
4. **Coarse+polish driver mode** (the only place Bhaskara/cheap could pay):
   approx fit to its floor, then exact LM from there, sharing one deadline.
   Local evidence says this loses on VarPro mixtures and wins only on
   many-step Full fits — gate it to that route if it is ever built, and
   measure on the panel before believing it.
5. Keep `tan` exact; document the O(ε) Jacobian inconsistency in cheap modes.

## Recommendation

Do not ship an unconditional trig replacement, and do not spend gate runs on
it: locally the full-precision variant is a wash with step-count downside,
and the coarse variants need a two-phase driver whose local wins are
outnumbered by 5–11× losses. The exploration artifacts to keep are the
negative results (fallback-branch scalarisation, sorted-argument libm fast
paths, step-count sensitivity) — they retroactively justify the current
design (plain libm calls in `tape.rs`) and warn off two tempting
"optimisations" (per-element fallback branches; unfused-vs-fused sincos
surgery).

If the owner ever wants an x86 answer, the cheapest decisive experiment is a
`Gate: speed` PR carrying only items 1–2 above (full-precision branchless
kernel + fixup, default-on), accepting the needs-owner lanes for the
`BUDGETS` entry and Cargo feature. Expected value is low; the panel's
few-step VarPro cases are exactly where local evidence predicts step-count
noise will dominate.

## Round 2: exp / pow / erf / tanh kernels, LUTs, mixed-precision factorisation

Same method as round 1 (micro benchmarks in `bench/trigexplore/micro/src/bin/fastmath.rs`,
feature-gated in-crate kernels in `src/fastmath.rs`, fit-level A/B in
`bench/trigexplore/fitbench`). Raw outputs: `bench/trigexplore/fastmath.txt`,
`fit-{fastexp,fastpow,fasterf,fasttanh,fastall,mixedprec}.txt`,
`tapebench-{fastexp,fastpow,fasterf,fasttanh}.txt`, chain dumps `mp-out.txt`.

### Micro results (M5 Pro, generic aarch64)

| kernel | accuracy | scalar (random) | map (sorted) | vs libm |
|---|---|---|---|---|
| exp deg-12 (Cody–Waite ln2) | rel 3.2e-16 | 1.41 vs 3.97 | 1.23 vs 1.40 | 2.8× random, ~1.1× sorted |
| exp deg-7 (cheap class) | rel 7e-9 | 0.98 | 0.84 | 1.7× sorted |
| pow = exp(y·log2 x), log2 via atanh-9 | rel 2.3e-15 | 2.91 vs 6.73 | 3.30 vs 6.74 | ~2.2× both forms |
| erf v3 (Estrin series [0,2] + Chebyshev-fit erfcx [2,6] + Padé[8/8] erfcx >6) | abs 8.9e-16 | 9.93 vs 9.12 | 5.66 vs 6.15 | parity |
| erf series alone (Estrin, [−2,2]) | abs 8.9e-16 | 2.19 | 2.03 | 3–4× on-domain |
| erf Abramowitz–Stegun | abs 1.4e-7 | 1.91 | 1.88 | ~3× (cheap class) |
| tanh via exp12 | abs 2.2e-16 | 1.67 vs 4.53 | 1.62 vs 2.15 | 1.3–2.7× |
| tanh Padé[3/3] | abs 1.1e-8 on [−2,2] | 0.59 | 0.46 | cheap class |

Implementation traps found the hard way (all measured):
- `pow = exp(y·log2 x)` without the ln2 factor (rel err 20 — caught by the
  accuracy survey before any timing was trusted).
- Runtime factorial coefficient loops in the erf series: 157 ns/elem.
  Coefficients must be const-folded tables (macro-generated literal arrays).
- Clenshaw evaluation of the erfcx Chebyshev fit is a latency chain and
  loses to monomial-basis Horner at identical accuracy (5.2e-15).
- The 80-term erfcx continued fraction (as in `src/special.rs`) costs
  ~40 ns/elem when reached; the Chebyshev/Padé erfcx replacements avoid it.

### LUT + linear interpolation (the "hash table" idea)

Measured head-to-head against polynomials at matched accuracy
(`fastmath.txt` LUT section): LUTs lose almost everywhere on this machine —
exp LUT needs a 128 KB table for rel 2.2e-10 and still runs 1.60 ns/elem vs
the degree-7 polynomial's 0.79 at rel 7e-9; tanh LUT (32 KB, 5.7e-7) loses to
Padé[3/3]; sin LUT (64 KB, 7e-8) loses to Taylor. Gather loads starve the
vector units that polynomial Horner saturates. The single exception is
cheap-erf: an 8192-entry LUT (64 KB, abs 1.2e-7, 0.96 ns/elem) beats the
A&S polynomial (1.85 ns/elem) ~2× at the same accuracy — but carries a
64 KB cache footprint that x86 gate L1s (32–48 KB) will evict. Not
implemented in-crate.

### In-tape per-op timings (m=5000, sorted x; `tapebench-*.txt`)

| single-op tape | exact | kernel | Δ |
|---|---|---|---|
| `exp(a*x)` | 1.65 | 1.84 (`fast-exp`) | none (sorted-arg libm) |
| `pow(x,b)` | 4.13 | 4.07 (`fast-pow`) | none — see below |
| `erf(a*x)` | 5.26 | 4.09 (`fast-erf`) | −22% |
| `tanh(a*x)` | 2.34 | 1.77 (`fast-tanh`) | −24% |

The pow surprise: the kernel's 2.2× micro win does **not** transfer
in-tape. With a constant scalar exponent (the tape's broadcast shape),
system `powf` runs at 4.1 ns/elem vs 6.7 in the micro loop where the
exponent varies per element — and the kernel pays its log2 bit-extraction
and branchless-select overhead regardless. Dynamic-exponent pow (both
operands vectors) is where the kernel would win; the bench suites'
`pow(x, θ)` with scalar θ is the common shape.

### Fit-level A/B

`fastall` (exp+pow+erf+tanh kernels, full precision): parity or slightly
slower everywhere — expmix 1.26 vs 1.05 ms, pow-model 0.179 vs 0.164,
erf-model 0.254 vs 0.248, tanh-model 0.440 vs 0.404 (all few-step fits;
factorisation and fixed overheads dominate, and step counts move at the
1-ulp level). Losses all reach the true floor (~1e-27…1e-31).

Mixed-precision factorisation (`src/linalg.rs`, `mixedprec` feature: f32
Gram/Cholesky normal path + f32 QR/SVD fallback in `LmFactor`, rank
tolerance raised to f32 ε; VarPro Φ solves stay f64; LM acceptance always
on exact residuals). Single-phase it behaves as another coarse phase with
an ~1e-16 loss floor:

| case | exact | mixedprec | mixedprec→exact chain |
|---|---|---|---|
| sinmix p=10 near | 23.4 ms (5361 st, 6e-31) | 1.54 ms (109 st, 2.2e-17) | **1.56 ms** (polish 0 steps) |
| sinmix p=10 far | 56.6 ms (12871 st) | 2.14 ms (229 st, 2.7e-16) | **2.17 ms** |
| sinmix p=50 near | 1.31 ms (5 st) | 1.45 ms (3 st, 3e-30) | 2.83 ms |
| sinmix p=99 near | 4.35 ms (1 st) | 15.4 ms (8 st) | 18.4 ms |
| chirp | 4.89 ms | 6.37 ms | 6.46 ms |
| damped / pow / erf / tanh / sin·cos | — | parity ±15% | loses |

Two honest readings: (1) where the exact solver crawls for thousands of
steps polishing past 1e-20, *any* ~1e-16-accurate phase finishes 15–26×
sooner — but that is the over-polishing phenomenon from round 1, not an
f32 speed effect (steps drop 5361→109 because the f32 floor triggers
convergence); whether the chain "wins" depends entirely on whether the
suite's strict target accepts ~1e-16. (2) Where fits are already few-step,
mixed precision adds steps (p=99: 1→8) and loses. The existing unit test
`damping_matches_the_regularized_solution` fails under the feature by
design (asserts the f64 Normal variant and 1e-12 steps) and would need
cfg-gating in a production version. The prototype also puts
`src/linalg.rs` at 441/320 production lines (budget in
`tests/unit/test_architecture.py`) — productionising needs a budget raise
(needs-owner lane), as do `BUDGETS` entries for `src/trig.rs` (195 lines)
and `src/fastmath.rs` (227 lines).

### Round-2 verdict

Same conclusion as round 1, better calibrated: **erf and tanh kernels
genuinely win per-evaluation (−22%/−24% in-tape) but fits are too
few-step/factorisation-bound to notice; pow's micro win is an artefact of
varying exponents; exp ties.** Mixed precision is a coarse phase, valuable
only paired with a stopping rule that accepts its floor — which is the
"stop over-polishing" question, not a factorisation speedup. If one item
from this round were productionised, it would be `fast-tanh`/`fast-erf`
behind the round-1 design (per-fit policy, branchless kernels + fixup
scan), expecting low-single-digit panel-level gains at best.

## Round 3: eight parallel workstreams (subagents)

Four implementation prototypes (phased stopping, mixed-precision refinement,
erf/tanh fixup kernels, gate-target audit) and four micro/research probes
(segment-table hybrids, fast log, sortedness policy, tape-block fusion).
All defaults remain bit-identical (44 lib tests pass; feature builds fail
only the known by-design tests: 2 tape bit-identity under `fast-*`,
1 damping-variant assert under `mixedprec*`). Prototype line budgets now:
`tape.rs` 519/380, `linalg.rs` 505/320, `solvers/core.rs` 220/220 — all
productionisations need owner-lane budget raises.

### Gate-target audit (changes the calculus)

- Gate targets are **1e-16** for 824/1065 timed cases (gate synthetics
  `workload.py:85`; scale/shapes via slack formula `:192-202`) — six orders
  stricter than bench-report strict (1e-10). `solved()` also requires
  parameter error ≤1e-5/1e-4 and status ∈ {converged, stalled}
  (`quality.py:21-36`). Bench ≠ gate; bench-validated thresholds don't transfer.
- Panel op presence (timed LTC): exp ~44%, tanh ~17%, sin/cos ~14%,
  dynamic pow ~11%, **erf/erfc <0.5%**. Panel fits finish ≤6.25 ms by
  selection (82% <0.2 ms); the 5,361-step showcase is not a panel case.
- Precedent: PR #200 loosened ftol/xtol 1e-15→1e-12 with S unchanged —
  relative loosening is the validated lever; absolute floors are not.

### Phased stopping (`phase-stop` feature, `solvers/core.rs`)

Waste vs loss targets is real (p=10 near: 0.44 ms to 1e-16 of 24.5 ms
total) but **unattainable under the joint gate criterion**: the crawl buys
parameter accuracy in a flat valley (Δθ 1.13 @1e-16 → 0.31 @1e-18 → 0.03
@1e-20 → 3e-8 @1e-31); no absolute floor satisfies param_tol ≤1e-4 (even
1e-20 fails it). Relative loosening alone saved **0 steps** on crawls
(per-step progress ~0.1% ≫ ftol), only −12% on stationary chirp. Verdict:
don't productionise the floor; relative loosening beyond PR #200 is
param-safe but expected gain is below the 1% speed bar.

### Mixed-precision refinement (`mixedprec-refine`, `linalg.rs`)

One f64 iterative-refinement iteration per f32-factor step (both Normal32
and Svd32 paths; flagship cases are 76% Svd32). Numerically excellent —
step error 1e-7 → ~1e-13, unit-tested — but the p=10 floor is
**truncation**, not step inaccuracy: one singular value sits at
σ/σmax≈1.8e-7, below the f32 rank tol 7.6e-6 in every factorisation.
Re-admitting it (experiment) restores the exact 5,360-step crawl at exact
cost. As shipped: p=10 far loss 2.7e-16 **fails** the 1e-16 gate target;
parameters genuinely wrong (best-permutation error 1.14/3.09 vs tol 1e-5);
p=99 still +61% vs exact. Verdict: **productionise neither mixedprec
variant; keep exact.** (Supersedes the Round-2 "conditional" framing.)

### erf/tanh branchless kernels + fixup scan (`tape.rs` dispatchers)

`unary_selected`/`binary_selected` run the branchless kernel for all lanes,
then a second scan recomputes flagged lanes with libm (thresholds justified
per op in `src/fastmath.rs`; flagged lanes bit-exact, tested incl.
inf/NaN/−0/subnormal pow bases). Scan costs: exp +0.33, pow +1.03, erf
+0.35, tanh +0.43 ns/elem. In-tape vs exact: **erf −19% survives**; tanh
−9% alone but **+20% under `fastall`** (inner exp inherits the exp kernel —
a production `fast-tanh` must not compose that way); exp +24%, pow +28%
(sorted inputs). Fit-level parity everywhere. The dispatcher is
production-shaped and composes with a future per-Bound sortedness bit
(tag-encoded at decode) and a fused-Log1p pattern. Tape cost: +139 lines
over budget.

### Sortedness-aware policy (micro + panel audit)

Branchless kernels are order-insensitive; libm degrades from parity at
mono ≥0.99 to 3.0–3.3× when shuffled (anti-sorted = sorted, so b<0 is
safe). Detection: 512 sampled adjacent pairs (~190 ns at bind), threshold
mono<0.99 → kernel. Panel: ~84% monotonic columns; shuffled concentrates
in Stringer (2.4% panel, **40% of frontier**), shapes-xyz, stacked panels.
Verdict: worth building as *risk isolation* — keeps the monotonic majority
bit-exact libm (avoiding round-1 step-count noise where kernels buy
nothing) and captures the shuffled cliff where fits are hard. Failure mode
is performance-only if restricted to full-precision kernels. Pow excluded
(order-insensitive in tape shape).

### Segment-table hybrids (`bench/trigexplore/micro/src/bin/segment.rs`)

Small table + short polynomial loses to pure polynomials at matched
accuracy for exp (−10% full, worse cheap) and sin (−13…60%; angle-sum
structurally can't beat one Horner pair) — index+load latency, no NEON
f64 gather. Single exception: **cheap-erf segment Taylor S64/D4** (2.5 KB,
abs err 1.1e-7) beats A&S polynomial 1.5–1.8× (1.07 vs 1.9 ns/elem) —
extends round 2's cheap-erf LUT exception at 25× smaller footprint.
Coarse-phase accuracy class only.

### Fast log / log1p (`bench/trigexplore/micro/src/bin/fastlog.rs`)

Strongest kernel result so far. ln via split-HI/LO FMA atanh-9: ~4 ulp abs,
1.5× vs `f64::ln` sorted-map. **log1p range-reduced rr9** (atanh argument
formed from x directly): full accuracy incl. tiny-x (abs 4.4e-16 on
[−0.9,10]), **2.0× vs `ln_1p` sorted, 3.4× shuffled**. Direct-series log1p
needs 24 terms and domain-gates — reject. Caveats: exploiting rr9 needs a
fused Log1p tape pattern (`log(1+d·x)` is the common shape; Log-tag swap
alone still wins 1.5× via ln_split9); fixup flags mandatory (subnormal/
non-finite lanes otherwise return finite garbage, incl. NaN→finite —
measured). Fit-level dilution/step-noise caveats from rounds 1–2 apply;
panel log prevalence wasn't bucketed in the audit.

### Fused tape blocks (`bench/trigexplore/micro/src/bin/fusion.rs`)

Bandwidth hypothesis **rejected for trig tapes**: fusion gains are flat
from m=100 to m=500k while per-op tapes sustain only ~31 GB/s (compute-
floored). Shape A (damped fj-like) gains ~30% from fusion, of which ~75%
is sincos-sharing (per-op computes the pair twice); shape B (sinmix sep)
≤1.06× kernel (loses ≤4% at m≤500); shape C (20-op arithmetic chain) gains
3–5× at all sizes (pure traffic, synthetic worst case). The split_at_mut/
input() indirection itself costs **~0%** (clean-vs-tape single ops within
noise); small gaps are dispatch/loop-count overhead. Targeted survivors:
a **fused SinCos instruction** for same-argument pairs in fj tapes
(ceiling ~1.35× on A-type evals) and trivial-op block fusion only if real
panel tapes contain long transcendental-free chains.

### Updated ranking (gate-informed, final)

| # | Idea | Status |
|---|---|---|
| 1 | **spectral-init** (window [2,10], constant-aware v2, K=1 fast path) | **2× CONFIRMED**: panel p8 6.87×/10.90×, p10 12–19× (bin), frontier +23 rescues, S parity. Panel+frontier S 1099→1122 with struct-init |
| 2 | **lin-init + CGLS** (p≥16, structural gate, adaptive probes) | **2× CONFIRMED**: panel coupled_tanh p≥32 2.18×/2.09× (bin 2.9×), S parity, zero losses after hardening |
| 3 | **struct-init** (peaks/am/chirp/multi-peak, shared-width forms) | **S +34 shapes frontier**; multi-peak wall **3.98× at m=5000** (2× from m≈2000); XPS strict +36 (k≤3) / +50 (k≥4); loss pre-gate keeps panel S |
| 4 | erfcx-fast (Chebyshev/Padé) | BtB class 5.4× synthetic / 1.93× pooled real; ≤0.47% of panel |
| 5 | square-normal LmFactor | MGH 2.5–3.3× on 9 timed cases (gate-perfect iterations only); ~0.9% panel weight |
| 6 | order-policy (sortedness dispatch) | Risk isolation; 2.2× tape on shuffled sinmix but 1.04× fit (few-step class) |
| 7 | exp kernel, tanh kernel, log1p, fused SinCos, pow (vector exponent) | Kernel wins without fit-level 2×; keep as library of measured kernels |

Rejected with tight ceilings: mixed precision (both variants), phase floor, Bhaskara/cheap defaults, pow kernel in tape shape, LUTs (except cheap-erf), segment exp/sin, small-arg shortcuts, Estrin trig, Anderson, lagged Jacobian, dogleg, sketching, trivial-op fusion, parameter-SIMD, binding overhead (1.22×), grid recurrence, reparameterisation, multi-start, exact Hessian, algebraic simplification, closed-form Gram, fused blocks, stacking levers.

## Rounds 4-5: the 2x hunt (many mechanisms, two survivors)

Objective: find changes that produce ~2x on a subset of problems. Class-level
results (Apple M5 Pro, generic aarch64; all bins under bench/trigexplore/):

### Confirmed 2x (class-level)

| Mechanism | Class | Measured |
|---|---|---|
| **Spectral starts** (ESPRIT for sin, Prony for exp mixtures; `spectral-init`, `src/spectral.rs`, gated to p<=16 via `SPECTRAL_MAX_P`) | mixtures p<=16 | **compact synthetic suite: 10.19x total-wall, 6.65x time-to-strict-target, S +6 (294->300 implied), 0 losses; p=8 alone 12.56x total / 12.5x median (exp 22x, sin 7x, best case 84.5x)**; bin-level 20-47x on K=4/5 crawls; 4 sin-far p2 wrong-basin rescues |
| **Linearisation init** (`lin-init`, `src/lininit.rs`; black-box link inversion + affinity check + LS + loss guard) | coupled_tanh p>=32 (and sin/exp/sigmoid p32 at 1.7-1.9x) | **suite 2.12x total-wall, median 1.63x, S unchanged**; bin-level pooled 2.21x at both budgets, gate 30/30; known-D ceiling 3.05x |

### Class-level 2x but panel-invisible

- `erfcx-fast` (`src/special.rs`, Chebyshev/Pade instead of the 80-term CF): BackToBackExponential fit 5.4x with identical steps, but that subset is <=0.47% of the timed panel (panel-geomean effect <=0.8%, below the 1% bar).
- Multigrid ladder (bin): 2.2-3.9x on large-m few-step fits but only 38% of the proposed class, and the crawl win was seed luck (median 0.97x over 10 seeds).

### Negative with tight ceilings (all measured)

Grid recurrences (ceiling 1.6-1.8x before step noise), reparameterisation (1.00x; ordered-gap 0.26x), multi-start (S-raiser only), exact-Hessian Newton (crawl 0.013x), sketch trial screening (reject ratio below break-even), trivial-op fusion (~1.0x), row permutation for libm fast paths (segment 2x only in an unconfirmed regime; fit <=1.25x), intra-fit parallelism (gate pins 1 CPU), fast-log/log1p (in-tape <=0x), lagged Jacobian (best 1.31x), dogleg (loses the far case's gate), phase-stop (no floor satisfies param_tol), mixed precision + refinement (floor is singular-value truncation), Anderson acceleration (0 step reduction at gate-passing configs), algebraic simplification (0/595 suite expressions affected), closed-form Gram (3-6% share), parameter-SIMD (CSE already shares), binding overhead (1.22x, not 2x), segment-table hybrids (rejected except cheap-erf), stacking levers (saturation: lin-init alone dominates).

### Panel v3 validation (official timed panel, disposable worktree at origin/dev)

Full 1,066 timed cases, gate repeats and solved() criterion, features injected
into a scratch worktree only:

| feature | class | geomean | median | %>=2x | S lost/saved |
|---|---|---|---|---|---|
| spectral-init (p in [2,16], K=1 fast path) | p8 mixtures (16) | **6.87x** | **10.90x** | 87.5% | 0 / 0 |
| spectral-init | p2 mixtures (36) | 1.04x | 1.05x | 0% | 0 / 0 (4/4 frontier rescues) |
| lin-init + CGLS (p>=16) | coupled_tanh p>=32 (56) | **2.32x** | **2.28x** | 64.3% | 0 / 0 |
| lin-init (ungated, earlier) | 1066 | 0.705x | 0.645 | 2.1% | 0 / 0 |

Combined configuration (both features): p8 mixtures PASS (6.87x/10.90x),
coupled_tanh p>=32 PASS (2.32x/2.28x), no interaction, panel S parity, and
frontier S 0 -> 22 (combined panel+frontier S 1065 -> 1087). ALL-panel
geomean 1.074, total-wall 1.54x. p32 alone is geomean-only (2.01x/1.97x);
p64 and p99 pass individually. The p2 timed row is ~unit speed (its value
is the frontier rescues).

Final three-feature run (spectral + lin + struct-init, panel v3 at
42debab): p8 mixtures 2x PASS (5.10x/6.34x), coupled_tanh p>=32 2x PASS
(2.30x/2.22x), no group loses S, no group wall-regresses >5%. Frontier S
0 -> 57 (struct-init 34/36 shapes - am_carrier 9/9, chirp 7/7, lorentzian
8/8, pseudo_voigt 10/10 - plus spectral 23 mixture rescues), zero lost.
Panel+frontier S 1099 -> 1122. struct-init is automatic at compile time
under its feature, so it is active in both arms of that run; its effect is
the default arm's frontier row vs the earlier struct-less 0/201 baseline.

The spectral estimator is safe for weighted noise-free mixtures (weights
ignored at no accuracy cost) but not for phase-offset K=5 or noisy data; the
constant-aware estimator v2 fixes K=3 phase frequencies only. Details in the
"Rounds 4-5" section above and issue #237.

Additional results in the same window: the K=1 fast estimators (`esprit_k1`
zero-crossing bracket + golden section on a recurrence-based 1-D LS, 1.7 us;
`prony_k1` first-difference ratio, 0.3 us) flipped the p=2 row from 0.25x to
1.37x, so `SPECTRAL_MIN_P` is now 2 (class [2,16]: 12.26x total-wall, 6.11x
time-to-target, 80/80 strict, S 294->300 implied, 0 losses). The lin-init
probe was extended to multi-variable data (no false accepts; scaled
multivariate link-affine designs reach 2.46-7.53x, but as-authored panel
models are p<16 and not link-affine). Fused SinCos was rejected: real fj
tapes never pair (slot reuse), and its ceiling is 1.35x tape-level.

### Round 6: structural-init extensions and order policy (after the panel runs)

- **Multi-peak struct-init** (2-3 gaussian/lorentzian sums, distinct indices):
  0/66 -> 66/66 solved reps on synthetic 2/3-peak cases (overlap, mixed
  shapes, Stringer-like free form), and a genuine WALL 2x at large m: class
  total 0.25x at m=128, crossover ~m=1150, 1.64x at m=2000, **3.98x at
  m=5000** (all 6 cases win, 4/6 individually >=2x, up to 11.5x) - estimator
  cost is flat past m=512 (256-pt cap) while LM step cost grows with m.
- **Shared-width / linked-centre / wrapped / log-width / PV-sum detection**
  matches the real Stringer double_gaussian and XPS forms. XPS k<=3 strict
  target 25 -> 61/72 (net +36) at median wall 0.97x (0.22x at k=1: estimator
  dominates sub-ms fits). Stringer DG reaches the identical optimum 2x
  slower. A rescue mechanism, not a speedup.
- **Many-peak up to 8 terms**: XPS k in {4,6,8} strict 11 -> 61/72 with
  k<=3 bit-identical, but 1.18x total wall (LM crawls redundant-peak
  valleys) - rescue only.
- **Struct-init loss pre-gate** (`loss(p0) <= 0.01*var(y)` skips the
  estimator; reuses the guard's eval): panel shapes -8.4% vs ungated,
  frontier S intact, XPS rescues preserved. Oracle ceiling on the XPS class
  is 1.51x, so no 2x is possible there. A work-based gate was rejected
  (any W>=384 collapses the frontier rescues).
- **Order-policy** (per-Bound sampled monotonicity -> per-op kernel bit,
  reusing the fixup scan): sorted majority stays bit-exact (1.00x control),
  sinmix shuffled tapes reach 2.2x at tape level, but Stringer-like shuffled
  fits are few-step and L1-resident (their whole shuffled penalty is 1.23x),
  so fit-level is 1.04x. Negative for the 2x bar; value is risk isolation.
- **Growth models (Gompertz/logistic, incl. ecoli/soil nested forms)**: detected
  and estimated via weighted transform-LS; class-total only 1.14x with 0
  rescues (VarPro already handles the linear pair; base solves 32/32).
- **Voigt impedance**: exact-shape detection + tau pattern search, not wired
  to the driver (3-var); 3.36x slower end-to-end on free-RC (estimator 2.18 ms
  vs 0.126 ms fits), strict success unchanged. The suite's starts are already
  grid-seeded structural optima. Do not productionise.
- **Damped-sinusoid start (ExpDecayOsc/Muon)**: start 576x better at init but
  0.94x wall (LM still crawls 29 valley steps; estimator 0.76 ms of a 1.95 ms
  fit, ceiling 2.57x). am_carrier frontier rescue 0/9 -> 9/9 reconfirmed.
- **Cheap small-m Prony + kind routing** (`src/spectral.rs`): a single-stride
  Prony for m<=64 (estimator 8.2 -> 1.5 us) plus an O(m) shape check
  (sign changes after an ends-median baseline <=2 and direction changes <=1)
  that sends exp-like data to Prony before ESPRIT. NIST Lanczos1-3 at the
  driver level: 0.78x -> **2.70x total-wall / 2.69x median** (every case
  >=2.37x, gates unchanged); sin mixtures keep bit-identical starts.
- **ENSO profile-likelihood start**: profile the two free frequencies with
  the annual harmonic and amplitudes solved exactly (Schur complement,
  closed-form geometric-sum Gram blocks, 3-iteration Newton polish).
  Estimator 26 us; pooled wall 0.242 -> 0.084 ms = **2.88x**, gates
  unchanged (single problem, 2 records; oracle ceiling 6.08x).
- **High-K profile refinement**: coordinate golden search on the joint
  linear-LS profile from ESPRIT/Prony starts (leave-one-out orthonormal
  trials; 1.7-15 ms estimator) rescues **0/40** p32/p64 mixture frontier
  records - the same 0/40 as plain and ESPRIT-only starts. Any K-1 subset
  already fits y to ~1e-24 MSE, so the profile is flat to numerical noise:
  the ~5-6 effective resolvable directions cap every estimator of this form,
  not just ESPRIT. Identifiability, not start quality.
- **Panel v4 empirical suites with the full feature set** (impedance 50,
  ecoli 80, soil 160, XPS 252 cases; disposable worktree at the WIP panel
  branch): combo identical to default (1.00x, no strict rescues/losses).
  Lin-init fires nowhere (NoLink gates or p<16); struct-init adds 2 ecoli
  rescues with ~1.5x median overhead and nothing credible on XPS/soil at
  25 ms; spectral is inapplicable (no mixture layouts). PSTR skipped
  (fetched-only).
- **Dogleg with a 3*delta0 radius-growth cap**: near 27.9x and far 78.7x
  median, both gate-PASS (gate parity with exact LM; far time-to-target
  13.4 -> 0.77 ms). Std dogleg's second doubling to 4*delta0 steered far into
  a grid-alias basin. Shifted-seed robustness is only weakly positive
  (9/20 vs 8/20) - exact LM also alias-fails most shifted seeds - so this is
  a measured prototype win, not a production guarantee.
- **LM damping-schedule sweep**: the shipped schedule already is Nielsen's
  (rho-cubic accept, doubling reject growth). No variant reaches 2x on the
  crawl class (best 1.24x geomean, far 0.96x, few-step regressions to ~2x);
  best few-step variant 1.04x. Reject-side knobs are inert (rejections are
  ~0.1% of crawl evaluations); tau "wins" are seed luck with gate flips.
- **Other NIST structural starts** (Gauss1-3, Hahn1, ENSO-ESPRIT,
  Bennett5): negative - class-total 0.203x and gates 12/12 -> 8/12; the
  slowest NIST problems are already at their optimum or trap the
  linearisation.
- **Square-normal LM path for MGH** (Normal equations + pivot guard for
  square Jacobians, refine always on square): SVD factorisation is 12-18x
  more expensive; 2.5-3.3x fit speedup on the 9 timed cases whose gate
  passes every iteration (identical steps/losses), ~0.9% panel-weight
  effect. Powell-class cases stay SVD by design.

### Final-head confirmation (57865f2, after kind routing, cheap Prony, pre-gates)

p8 mixtures **13.06x geomean / 12.04x median** (exp_p8 46.5x/56.4x, sin_p8
3.67x/3.26x); coupled_tanh p>=32 **2.295x / 2.305x** (p32 2.05x, p64 2.21x,
p99 2.78x - each individually >=2x on both statistics); p2 mixtures 0.95x
(S-neutral, frontier rescues 4/4 intact); timed panel S 1066/1066 in both
arms; frontier S 34 -> 57 at the 500 ms quality budget with zero lost;
panel+frontier S 1100 -> 1123. No group wall regression >5%.

### Merged-head final verification (origin/dev merged at d118eea)

With dev's weighted-residual fix in the tree, the last injection artifact
disappears: timed panel S is **1066/1066 in both arms**. Final classes:
p8 mixtures **2x YES at 5.16x geomean / 6.56x median**; coupled_tanh p>=32
**2x YES at 2.25x / 2.26x** (p32 individually 2.05x/2.02x, p64 2.10x/2.08x,
p99 2.76x/2.53x); p2 mixtures 1.02x (no 2x, frontier rescues only).
Frontier at the 500 ms quality budget: default 34, combo 57, **zero lost**
(struct-init +34 shapes, spectral +23 mixtures) - panel+frontier S
1100 -> 1123. Branch `explore/trig-approx` is pushed and current with dev.

### Hand-off: concrete next steps

1. Owner-lane `BUDGETS` entries in `tests/unit/test_architecture.py` for
   `src/{spectral,lininit,structinit,fastmath,trig}.rs`, raises for
   `src/{tape,linalg,solvers/core,driver,expr,constants}.rs`, and the
   `src/python.rs` FitOptions literal fix for `python`+`spectral-init`/
   `lin-init` builds (the one known cross-feature break).
2. Expose `spectral_init`/`linear_init` through the Python `Model.fit` API
   (already prototyped on this branch: kwargs exist, feature-off raises
   ValueError).
3. Run the hosted `Gate: speed` (or accuracy) on a PR carrying the three
   features; only the gate can measure the x86-64 target. Expected M on
   panel v3 from local runs: ~1.07 overall, 2x+ on the mixture and
   coupled_tanh classes, frontier S +57.
4. If pursuing struct-init further: wire the 3-variable Voigt gate or other
   multi-column models, and revisit the XPS wall (rescues are S-positive but
   wall-negative without a better LM on redundant-peak valleys).
5. Rejected directions are documented above with ceilings; do not re-run
   them without a new mechanism (the list includes mixed precision,
   reparameterisation, multistart for speed, Hessians, sketching, fusion,
   LUTs, and every evaluation kernel).

### Lessons that transfer

1. Structural initialisation beats evaluation speed: it removes steps instead of making steps faster.
2. Any kernel with a per-element libm fallback branch scalarises the tape loop (1.5 -> 3.0 ns/elem); use branchless kernels + a fixup scan.
3. Sorted arguments are libm's best case; benchmark both sorted and shuffled.
4. Gate targets are 1e-16 loss + parameter tolerance (824/1065 timed cases): loss-only early stops are unsafe.
5. Cheap phases (f32, coarse kernels, lagging) fail on parameter accuracy in flat valleys, not on loss.

## Reproduction

```bash
# micro-benchmarks + error survey + aliasing isolation
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin trig-micro
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin alias
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin fastmath
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin segment
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin fastlog
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin sortedness
cargo run --release --offline --manifest-path bench/trigexplore/micro/Cargo.toml --bin fusion
cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin phasebench

# fit-level A/B (exact build; add --features approx|cheap|bhaskara|fastexp|fastpow|fasterf|fasttanh|fastall|mixedprec)
cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin fit-bench
cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin tapebench

# two-phase chain (bhaskara / mixedprec examples)
FITBENCH_OUT=/tmp/bh.txt cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --features bhaskara --bin fit-bench
FITBENCH_IN=/tmp/bh.txt FITBENCH_BUDGET_MS=3000 cargo run --release --offline --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin fit-bench

# prototype unit tests / default-build identity
cargo test --offline
cargo test --offline --features trig-approx trig::
cargo test --offline --features "fast-exp fast-pow fast-erf fast-tanh" fastmath::
```

Round 2 (exp/pow/erf/tanh kernels, LUTs, mixed-precision factorisation) is
appended below; it reaches the same conclusion with better calibration.

Raw outputs from the runs quoted here: `bench/trigexplore/micro-v2.txt`,
`alias.txt`, `fastmath.txt`, `fit-{exact,approx,cheap,bhaskara}.txt`,
`fit-{fastexp,fastpow,fasterf,fasttanh,fastall,mixedprec}.txt`,
`tapebench-{exact,approx,cheap,bhaskara}.txt`,
`tapebench-{fastexp,fastpow,fasterf,fasttanh,exact2}.txt`, plus chain
parameter dumps `bh-out.txt`, `cheap-out.txt`, `mp-out.txt`.
Machine: Apple M5 Pro (`sysctl
machdep.cpu.brand_string`), rustc 1.100.0, aarch64-apple-darwin, generic
target (no `-C target-cpu`).
