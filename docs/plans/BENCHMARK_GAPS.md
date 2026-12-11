# Benchmark gaps: missing equation types, scaling to p < 1000, and Ceres VarPro

**Date:** 2026-12-11 · **Status:** audit only — no suite or solver changes proposed here are
implemented. File/line references are to `origin/dev` at `681877e`.

Method: read every suite definition (`bench/suites/`, `bench/configs/`, `bench/gate/workload.py`),
counted problems/parameters/observations/variables/linear shares in the exported workloads
(`results/*_rust/problems.json`, `data/gate/*.json`), re-scanned the fetched FitBenchmarking and
SAGE-Fit data, and measured compile/fit scaling locally (below). "Missing" means absent or token-only
in the shipped benchmark (the six README suites plus the gate workload), not merely absent from the
library grammar — both are noted where they differ.

## 0. TL;DR — the biggest gaps, ranked

1. **Parameter count stops at 99 everywhere.** Every README suite and the gate panel cap at
   p = 99 (`bench/configs/synthetic_scale.toml`; `src/lib.rs:1` even documents "< 100 parameters").
   Nothing exercises p in (100, 1000), where per-iteration dense algebra — not tape evaluation —
   dominates and the 1–25 ms budgets stop meaning "optimizer quality" (at p ≥ 512 an exp-mixture
   fit completes **zero** LM steps inside 100 ms; §3).
2. **Library features with zero benchmark coverage: weights and bounds.** All exported suites are
   unweighted (0 weighted problems anywhere), although 59/69 FitBenchmarking problems carry an
   error column the config switches off (`use_errors = false`). No problem in any runner passes
   bounds, so the bounded-LM code path (`src/solvers/core.rs`, `run::<BOUNDED>`) is never measured
   against anything. Ties/constraints/multi-fit FitBenchmarking problems are silently skipped by
   the translator.
3. **Shape coverage is one-dimensional and overdetermined.** Almost everything is 1 genuine data
   variable, m ≫ p (max p/m: NIST 0.36, synthetic 0.25, Stringer 0.01; p = m only for small MGH).
   Genuine variables ≥ 3 appear only in the gate's toy multivariate case (p = 4); MGH's exported
   "variables" are m indicator columns, not data. p > m (interpolating/underdetermined),
   multi-curve joint fits, and vector-output problems have no suite at all.
4. **Equation vocabulary is narrow and shallow.** ~20 distinct NIST expressions for 27 problems,
   3 synthetic families, 10 Stringer equations (×300 cells = 55% of all README fits), 7 usable
   FitBenchmarking Mantid components. Common shapes with no representation: Lorentzian/Voigt/EMG
   peaks, splines/piecewise models, chirps, Bessel/other special functions, multivariate product
   laws (Feynman-style), deep compositions, ODE-trajectory fits. Several are also outside the
   expression grammar (`src/special.rs:6`).
5. **"Ceres VarPro" is not in this repo and barely exists upstream.** Stock Ceres has no true
   (Algorithm I) variable projection — only Ruhe–Wedin "inner iterations" (Algorithm II: full
   step first, then re-optimise the linear block). Alg II *does* apply to curve-fit sums when the
   amplitudes are grouped as a single parameter block, but it keeps full-size step algebra and
   switches itself off once its relative gain drops (§4b). The thing people mean by *Ceres VarPro*
   is Hong, Zach & Fitzgibbon's 2017 research patch (RW2/EPI inside a Ceres fork, built for bundle
   adjustment). It is unmaintained and not a practical baseline to vendor; §4 compares all variants.

## 1. What the benchmark actually contains

| Suite | Problems (fits) | Distinct equations | p | m | vars | Linear share | Starts / problem |
|---|---|---|---|---|---|---|---|
| NIST StRD (`bench/suites/nist.py`) | 27 × 2 | 20 expressions (Lanczos×3, Gauss×3, Chwirut×2, Hahn=Thurber, Misra1a=BoxBOD share strings) | 2–9 | 6–250 | 1 (Nelson: 2) | mixed 25/27 | 2 official |
| MGH (`bench/suites/mgh.py`) | 35 × ~3 | 35 residual systems, n ≤ 12 (Watson 6/9, Chebyquad 8, rest ≤ 11) | 2–12 | 2–65 (= p for 13) | 0 (residual-only) | none 17, mixed 16, all 2 | x0, 10·x0, 100·x0 |
| FitBenchmarking (`bench/suites/fitbenchmarking.py`) | 69 | 7 components + UserFunction; instances: LinearBackground 58, GausDecay 42, Gaussian 13, UserFunction 10, BackToBackExponential 5, ExpDecayOsc 3, FlatBackground 1 | 3–13 | 30–1025 | 1 | mixed 63/69 | 1 given |
| SAGE-Fit SPB (`bench/suites/sagefit.py`) | 20 × 10 cand. = 200 (125 exportable to Rust) | 20 ground-truth systems, all from a few population motifs (logistic/Allee factors, P^⅓, P·sin/exp) | 2–10 | 4000 | 2 (t, P) | mixed 124/125 exported | ones + 1 random |
| Synthetic scale (`bench/suites/synthetic.py`, `bench/models/families.py`) | 3 fam × 5 sizes × 67 curves × 2 = 2010 | **3 families**: exp-mixture, sin-mixture, coupled-tanh | 2–99 | max(64, 4p) = 64–396 | 1 | exp/sin mixed (k linear of 2k), tanh none | near (5% of box) + far (box draw) |
| Stringer 2019 (`bench/suites/stringer2019.py`) | 10 eq × 300 cells = 3000 | 10 orientation-tuning equations | 5–11 | 1712 | 1 (θ, periodic) | mixed, k = 3–4 | 1 estimated |
| Gate workload (`bench/gate/workload.py`) — not a README suite | 1536 synthetic + reproducers + mgh/nist/scale/fitbenchmarking/stringer cases (**not** sagefit — `_cases()` never loads it, `workload.py:218`) | gate-only synthetic: linear, exp, gaussian, rational, damped, sigmoid, power (p = 3–4, starts within ±13% of truth, m ≤ 2000) + 1 multivariate toy `a*x+b*y+c*tanh(k*z)` (vars = 3, p = 4) | ≤ 99 overall | ≤ 4000 | ≤ 3 genuine (MGH exported with m indicator "variables") | — | near-truth |

Counts from `results/*_rust/problems.json` (exported forms). Three structural facts fall out:

- **Fit count ≫ equation count.** 3000 Stringer fits are 10 equations; 2010 synthetic fits are
  3 families. The benchmark measures per-fit speed well and equation diversity weakly.
- **The Rust-exportable subset is biased.** 75/200 SAGE-Fit candidates are Python/finite-difference
  models with no symbolic form (`bench/models/python_function.py:91`) and are skipped by the Rust
  runner (`bench/fitter/export.py:101`); 1 MGH problem (helical valley, `atan2`) is skipped the same
  way. Python-side results for those measure the harness, not the shipped fitter.
- **The gate never sees SAGE-Fit.** `_cases()` loads mgh, nist_strd, synthetic_scale,
  fitbenchmarking and stringer2019_gratings only (`bench/gate/workload.py:218`), and neither
  `panel-v1.json` list contains an `spb/` id — a SAGE-Fit regression cannot block a PR.
- **FitBenchmarking loses 6/75 problems in translation** (`bench/suites/fitbenchmarking.py:130,150`):
  3× DynamicKuboToyabe, 2× BSpline, 1× ties/constraints. Two defined components
  (StretchExpMuon, GausOsc, `bench/suites/fitbenchmarking.py:60`) occur in **zero** usable problems.

## 2. Missing equation types (commonly found, absent or token-only)

### 2.1 Present but thin — do not mistake token presence for coverage

Exponentials and exp/sin *mixtures* (NIST Lanczos/Gauss, synthetic), Gaussians (FitB, Stringer,
Gauss1–3), simple rationals/Padé (Kirby2, Hahn1/Thurber orders ≤ 3), logistics (Rat42, Rat43's
generalised form, gate sigmoid), damped oscillation (gate synthetic; FitB ExpDecayOsc ×3),
power laws (DanWood, Bennett5), `atan2` (Roszman1, MGH helical), `abs` cusps (MGH gulf, Stringer
paper equation), `step`/`wrap` (Stringer only), `erf/erfc/expwerfc` (FitB BackToBackExponential ×5).
Each of these families has ≤ a handful of shapes; none is scaled, weighted, bounded, or started badly.

### 2.2 Absent families, grouped by why they matter

**Peak shapes (spectroscopy/chromatography/beam physics — the FitBenchmarking home turf).**
Lorentzian/Cauchy peaks `h/(1+((x−c)/w)²)` — absent entirely, and the standard hard case because
of algebraic tails; pseudo-Voigt (Gaussian+Lorentzian mix) and Pearson VII — absent; true Voigt
(convolution, needs Faddeeva `wofz`) — absent and *not expressible* in the grammar
(`src/special.rs:6` has `erf/erfc`, no complex erf); exponentially-modified Gaussian — expressible
via the existing `expwerfc` but no problem uses it; asymmetric peaks beyond Stringer's skew terms
(Fraser–Suzuki) — absent. FitB's translator supports Gaussian/BackToBackExponential only, so the
suite named for Mantid fitting contains none of Mantid's Lorentzian-family functions.

**Splines and piecewise models.** B-splines (the 2 skipped FitB problems), piecewise-linear
interpolation, segmented/spline regression with free knots — absent. `np.interp`-style SAGE-Fit
candidates exist but are exactly the non-exportable FD subset. Piecewise structure is also the
canonical large-p *linear* problem (100s–1000s of coefficients, local support) — see §3.

**Oscillation beyond fixed-frequency sums.** Chirps/FM `sin(a·x + b·x²)`, phase-polynomial
oscillators, amplitude-modulated carriers as *products* (not sums), Bessel-function oscillations
(diffraction, optics, acoustics), sinc/Airy patterns, phase-wrapped (fringe) observations —
all absent. Sin-mixture + ENSO cover only "sum of sinusoids with free frequencies" at p ≤ 99/9.
No Bessel/gamma/beta/sinc exists in the grammar, so several of these need new ops, not just new data.

**Dose–response / growth curves in general form.** Hill equation with free exponent
`a·xⁿ/(Kⁿ+xⁿ)` (Misra1d is n = 1 only), Gompertz, Richards with both asymptotes (Rat43 lacks the
lower asymptote), substrate-inhibition kinetics, Arrhenius/van't Hoff chains — absent or
single-special-case. Stretched exponential `exp(−(λx)^β)` is *defined* in the FitB translator
and used by **zero** problems.

**Multivariate/product laws.** SRBench's Feynman set (100+ equations, 2–10 variables, mostly
products of powers) and PMLB black-box sets are the standard "commonly found" symbolic-regression
shapes; here vars ≥ 3 is one gate toy with p = 4, and vars = 2 is Nelson + SAGE-Fit's (t, P).
Monomials `c·∏ xᵢ^aᵢ`, interaction models, and 1-hidden-layer ridge sums
`Σ aₖ·tanh(wₖ·x + bₖ)` over d ≥ 3 variables — absent. Coupled-tanh is the 1-D, fixed-basis shadow
of the last of these.

**Composition depth.** NIST/Stringer expressions are depth ~2–3 above additive terms. Deeply
nested compositions (`exp(−(a·x^b)^c)`, `tanh(sin(...))` chains, iterated sigmoids) and purely
multiplicative models (products of factors, log-space fits — Nelson's log-response is a bench
hack, `bench/suites/nist.py:125`) are absent. Depth is what makes symbolic differentiation,
VarPro detection (`src/expr.rs:659` greedy rule), and start sensitivity qualitatively different.

**Systems, implicit and trajectory problems.** Vector-output residuals exist only as MGH, and only
on the Python side: the Rust fitter compiles a single scalar expression (`src/expr.rs:626`), so
MGH reaches it through the indicator-column trick (`bench/fitter/export.py:94`) — every residual
evaluated on every row. Multi-state ODE *right-hand sides* (Strogatz-style, Lorenz/Rössler
identification) are covered only at 1-D scalar level by SAGE-Fit. ODE-*trajectory* fitting
(integrate, then compare — pharmacokinetics, compartment models) is absent from both benchmark
and library: expressions are algebraic, there is no simulator model type. Implicit models
(Colebrook-type, constraint-defined) appear only in MGH residual disguise.

**Non-smooth and periodic data.** `step/wrap/max/min` occur only inside Stringer (width selection,
angle wrapping). Unit-step/heaviside fits, hinge/piecewise-linear (ReLU sums — the ridge-net
cousin), wrapped-phase targets, and optimisation *at* the kink (abs/sign derivatives are 0/step
by construction, `src/expr.rs:231`) have no suite.

### 2.3 Missing regimes (independent of equation shape)

- **Weights:** zero weighted problems in every exported suite, despite
  `Problem.weights` end-to-end support and FitB error columns in 59/69 problems
  (`bench/configs/fitbenchmarking.toml` sets `use_errors = false`).
- **Bounds:** zero bounded problems; the gate `Case` has no bounds field at all
  (`bench/gate/workload.py:44`), and no bench runner passes `bounds=` to the Python API
  (`python/symbfitrs/__init__.py:128`). Positivity of widths/rates/amplitudes is *the* common
  real-world constraint, and bounding a linear parameter silently disables VarPro
  (`src/fit.rs:58`) — an unmeasured interaction.
- **Ties, fixed and shared parameters:** FitB ties skipped; `profile`/`diagnose` unbenchmarked;
  no shared-parameter multi-curve problem exists ( every curve is an independent fit).
- **p > m and p = m at scale:** never (max p/m 0.36 outside MGH); the interpolating regime with
  minimum-norm/rank-truncated behaviour is only touched by gate rank reproducers at p ≤ 12.
- **Noise:** synthetic suites are noise-free with reference loss exactly 0
  (`bench/suites/synthetic.py:98`); gate synthetic starts are within ±13% of truth. No SNR sweep,
  no heteroscedastic noise, no outliers — and no robust loss anywhere (the library has none;
  priors/empirical-Bayes were removed in 0.2.0, `CHANGELOG.md:58`).
- **Starts:** 1–2 per problem, mostly near a solution or official. No zero starts (singular for
  many shapes), no all-ones sweep except SAGE-Fit, no order-of-magnitude-off starts except
  MGH's 100·x0, no random-multistart distributions as SR engines actually call a fitter.
- **Data scale:** synthetic x ∈ [0,1] (gate: [0.05, 2]); m ≤ 4000 everywhere. No wide-range
  (log-spaced, decades) abscissae and no large-m streaming regime.

## 3. Scaling to p < 1000: what breaks, measured

The library has no hard p cap in code (the "< 100 parameters" line is documentation,
`src/lib.rs:1`); the harness does: `MAX_THETA_P = 128` drops reference parameters above it
(`bench/config.py:21`, `bench/fitter/export.py:128`). To see where a p→1000 suite would stress
things, I compiled and fitted the three existing family shapes at p = 128…999 with m = 4p
(near starts, truth·1.05+0.01; installed **0.2.0** wheel — note 0.3.0 changed LM internals after
0.2.0 (gradient reuse, no VarPro target copy; `CHANGELOG.md:22`), so absolute times may differ
slightly from current sources; Apple Silicon, indicative orders of magnitude only):

| family (route) | p | compile | fit to converge | notes |
|---|---|---|---|---|
| exp-mixture (VarPro, k=p/2 linear) | 128 | 3 ms | 15 ms, 3 steps | |
| | 256 | 8 ms | 124 ms, 5 steps | |
| | 512 | 32 ms | 1.50 s, 6 steps | |
| | 999 | 118 ms | deadline @2 s, 3 steps | loss already 4e-26 (initial projection is exact at near-true β) |
| coupled-tanh (Full) | 128 | 4 ms | 21 ms, 24 steps | |
| | 256 | 14 ms | 0.33 s, 35 steps | |
| | 512 | 56 ms | 3.8 s, 39 steps | |
| | 999 | 213 ms | deadline @5 s, **3 steps, loss 0.33** | ~1.7 s per LM iteration |
| polynomial (pure Linear) | 128 → 999 | 4 → 205 ms | one solve: 3 ms → **1.21 s** (0 steps, 1 eval) | the "free" route is a single dense Gram+factorisation |

At suite budgets the picture is starker: exp-mixture at p = 512 with a 25 ms budget returns
`deadline` after **0 steps** in 46 ms wall (initial VarPro solve only); at p = 999 a 100 ms budget
takes 216 ms wall and still 0 steps. Peak RSS grew ~99 MiB on the p = 999 exp fit (dense
m×p Jacobians/basises: 3996×999 f64 ≈ 32 MB per matrix, several alive at once).

Conclusions for a p < 1000 suite design:

1. **Compile is not the bottleneck** for sum-structured expressions (hash-consed DAG shares the
   per-term derivatives; `src/expr.rs:659` bitsets are p/64 words per node). It would be for
   dense pairwise-interaction expressions — worth one adversarial family (below).
2. **Per-iteration dense algebra is.** LM iteration ≈ Gram O(m·n²) + Cholesky O(n³/3), with an
   SVD fallback when pivots collapse (`src/linalg.rs:206` threshold 1e-2; VarPro projection
   threshold 1e-5 at `src/linalg.rs:346`). VarPro adds a projection factorisation **per trial**
   (including rejected steps): Gram O(m·k²) + O(k³/3), plus Kaufman products O(m·k·(p−k)).
   At p = 999, m = 3996 that is ~10⁹ flops per operation — seconds per iteration, and the
   deadline is only checked between evaluations (`src/tracker.rs`), hence the 2× budget overshoots.
3. **Fixed 1–25 ms budgets measure nothing at large p.** Budgets must scale with p (log-spaced
   per tier, e.g. 25 ms…30 s) or the metric must become time-to-target. Note compile time is
   also outside `budget_ms` by design (separate `compile` call) — at p = 999 that is 0.1–0.2 s
   of unmeasured work per distinct expression, relevant to SR loops that compile per candidate.
4. **Structure is wasted.** Everything is dense: block-diagonal multi-curve problems, banded
   MGH Jacobians, local-support splines, and repeated 2×2/4×4 blocks (extended Rosenbrock/Powell)
   all pay full Gram cost. p < 1000 is exactly where "dense is fine" stops being free but sparse
   would be 10–100× cheaper — the regime Ceres's sparse/Schur solvers exist for (§4).

### Proposed scaling families (all expressible today unless noted)

| # | Family | p grid | m grid | Route stressed | Why it's missing/common |
|---|---|---|---|---|---|
| A | Existing 3 families, m **fixed** {256, 1024} crossing p/m (add p > m tier) | 128, 256, 512, 999 | 256/1024/4096 | Separable + Full | Current m = 4p hides the p/m transition |
| B | Pure-linear expansions: Chebyshev poly, fixed-frequency Fourier, B-spline coefficients | 128…999 | 4p and 2p | Linear (one solve; Gram vs SVD thresholds) | All-linear at scale never tested (max pure-linear today: gate reproducer p = 12) |
| C | Peak trains: Σ Lorentzian/Gaussian/pseudo-Voigt peaks + linear background, p = 3K…4K | K to ~250 | 512–4096, overlapping peaks | Separable, bounded-positive widths | The canonical Mantid/spectroscopy shape; Lorentzian absent (§2.2) |
| D | Multi-curve global: shared β (≤5) + per-curve α (amp/offset), or shared β + per-curve β | n_curves to ~300 ⇒ p ≈ 900 | stacked | Block-diagonal waste; needs stacked data + group variable (bench-side encoding via indicator trick exists for MGH only) | How p ≈ 1000 actually arises in practice; today every curve is a separate fit |
| E | Ridge nets Σ aₖ·φ(wₖ·x+bₖ), d = 3–10 vars, φ ∈ {tanh, Gaussian, ReLU-ish max(0,·)} | K·(d+2) < 1000 | 4p | Full + Separable (aₖ linear) | Multivariate, nonseparable, modern SR/ML overlap |
| F | Variable-dimension MGH scaled: Watson, penalty1/2, trigonometric, Brown-almost-linear, discrete BV/integral, Broyden banded/tridiagonal | n = 100, 300, 1000 | m ≈ n…2n | Full, sparse/banded Jacobian; needs vector-output tape (indicator export ⇒ m vars × m² data entries and every residual evaluated on every row — unwieldy at n = 1000) | Constructors already take n (`bench/suites/mgh.py:341`); bench-Python can run them today, Rust cannot honestly |
| G | Repeated-block problems: extended Rosenbrock/Powell tiled to n ≈ 1000 | 1000 | 1000 | Block-diagonal detection (none exists) | Trivially generated; exposes dense waste in its purest form |
| H | Adversarial compile: quadratic forms Σᵢⱼ aᵢⱼxᵢxⱼ (d ≈ 44 ⇒ p ≈ 990), pairwise-product sums | ~990 | 4p | Compile + Full | Tests the O(p·nodes) symbolic-diff assumption in §3.1 |

Plus, at every size: starts {ones, near, far-box, zero-where-safe}, a weighted variant (C) and a
bounded variant (C with positive widths/rates) — plumbing that already half-exists (§5).

## 4. Ceres VarPro, compared

Four different things are conflated under this name. Only the fourth is in this repo.

**(a) Stock Ceres, full problem (what `bench/native` runs).** One parameter block of size p,
one residual block of m residuals (`bench/native/ceres/ceres_fit.cc:261`), `DynamicAutoDiffCostFunction`
with Jet stride capped at 32 — at p = 999 each Jacobian costs ⌈p/32⌉ = 32 interpreted tape passes
per observation (`ceres_fit.cc:254`). Options as wired: LM + DENSE_QR, 50 iterations, tol 1e-6
(default) or tight (1000 iters, 1e-15, optional DOGLEG / DENSE_NORMAL_CHOLESKY), 1 thread,
no bounds, no loss function (`ceres_fit.cc:263`). Deadline is enforced by failing evaluations
and aborting via callback, with best-so-far harvested by the harness tracker — comparable
discipline to symbfitrs. This is a fair *same-tape* comparison and a deliberately weak *Ceres*
comparison: a real Ceres user writes a compiled analytic functor, splits blocks, and uses
SPARSE_NORMAL_CHOLESKY/SCHUR/DENSE_SCHUR with all threads.

**(b) Stock Ceres "inner iterations"** (`Solver::Options::use_inner_iterations`) — the docs'
own VarPro discussion. It is Ruhe–Wedin **Algorithm II generalised**: take the full trust-region
step over *all* parameters, *then* re-optimise a chosen subset (for a linear subset, one exact
linear solve). The constraint is on block *groups*: each group in `inner_iteration_ordering`
must be an independent set — no two blocks in the group co-occur in any residual block
(upstream `Program::IsParameterBlockSetIndependent` counts group members per residual block and
rejects >1). Two consequences for curve fitting, often conflated:

- *Per-term blocks fail:* if each amplitude aₖ is its own block, every residual contains all of
  them, so they cannot share a group — no legal elimination.
- *One amplitudes block works:* a group containing the single α block (rates in another block)
  is trivially independent, and the inner step then re-solves α exactly — precisely the docs'
  own exp-sum example. So Alg II is available for sums, it just does not shrink the step:
  the full-size Jacobian factorisation happens every iteration anyway, the polishing solve is
  extra work on top, and Ceres auto-disables inner iterations once their relative gain falls
  below `inner_iteration_tolerance` (default 1e-3) — early iterations only, by design. It also
  cannot be combined with an `EvaluationCallback` (the usual deadline/guard hook) and
  "highly recommends" max threads. And with a *single* total parameter block — as wired in
  this repo's harness — Ceres reports `inner_iterations_used = false`: nothing to coordinate.

Golub–Pereyra VarPro (Algorithm I, the reduced problem) is explicitly described upstream as
"tedious and expensive" to implement — i.e., not provided.

**(c) Hong–Zach–Fitzgibbon's Ceres VarPro patch** (CVPR 2017, "Revisiting the Variable Projection
Method…"): a fork of Ceres adding RW2 and Embedded Point Iteration inner loops
(`inner_iteration_type`, `use_linear_inner_iterations`, `use_block_qr_for_rw2`, `lm_damping_type`,
…), formulated for separable problems `r(u,v) = F(u) + G(u)·v` — bundle adjustment and matrix
factorisation, where each residual touches one camera block and one point block, so elimination
is per-residual independent. It requires the problem posed in F(u)+G(u)·v form with the linear
block identified to the inner-iteration ordering — our one-block autodiff tape exposes neither
split — is labelled "without any warranty", and has no maintained release. Its RW2 mode is
Alg II with the trust-region radius update corrected for the separable case (the patch notes
its own `TRUST_REGION_UPDATE` expected-reduction calculation is not properly calculated for
SNLS problems, hence compulsory `TRADITIONAL_UPDATE` for RW2) — aimed at many-small-block
problems (BA points), where per-block
elimination is embarrassingly parallel, rather than one dense amplitudes block.
**Verdict: do not vendor it**
as a baseline; cite it when users ask. A fair in-repo "Ceres VarPro" would instead wrap stock
Ceres around the reduced problem: β-only parameter block, custom cost function returning
r(β) = (I−UUᵀ)(y−c(β)) with a hand-supplied Kaufman Jacobian — ~100 lines on top of
`ceres_fit.cc`, and it would inherit Ceres's bounds/Dogleg/sparse machinery for the reduced
problem. That is the comparison worth having; nobody has measured it.

**(d) What this repo actually benchmarks as VarPro,** besides symbfitrs itself:

| | symbfitrs VarPro (`src/solvers/varpro.rs`) | `varpro_rs` (Rust `varpro` crate) | `varpropy` |
|---|---|---|---|
| Elimination | α re-solved exactly at **every** trial β; LM over β only | α eliminated (Kaufman LM in crate) | α eliminated |
| Jacobian | Kaufman J = (I−UUᵀ)·∂f/∂β (`varpro.rs:5`) — the Kaufman simplification of Golub–Pereyra (second GP term dropped) | Kaufman, but ∂Φ/∂β obtained from **k+1 Jacobian evaluations** per iterate (`bench/native/src/varpro_crate.rs:112`) | Kaufman/GP options exist upstream, but our wrapper supplies basis only (no ∂Φ/∂β), so its solver falls back to finite differences |
| Offset c(β) | supported (separable tape carries c) | **rejected** if c depends on β (`varpro_crate.rs:103`) | **rejected** the same way (`bench/baselines.py:280`) |
| Rank-deficient Φ | normal-Cholesky fast path (pivot test 1e-5) else QR→SVD truncated basis; VarPro stopping converged/stalled at a zero-rank Φ ⇒ restart as Full LM from the start (`src/fit.rs:122`) | crate SVD; non-finite Φ aborts (nalgebra SVD doesn't terminate on NaN) | — |
| Bounds | on β pass through; on α ⇒ VarPro off, Full route (`src/fit.rs:58`) | none | none set by our wrapper (the library supports parameter bounds) |
| Deadline behaviour | best-so-far θ recorded at every trial | only final returned params credited; late return ⇒ discarded (`varpro_crate.rs:196`) | similar |
| Eligibility | any model with ≥1 linear param (else Full/Linear routes) | needs both blocks | needs both blocks |

Measured consequence (synthetic_scale, pooled ≤1e-6 target; `results/synthetic_scale_rust/summary.md`):
at 1 ms symbfitrs 86% vs pyceres-FD `ceres_lm` 46% vs `varpro_rs` 16% vs `varpropy` 12% — and the
VarPro baselines score **0% on coupled-tanh** by ineligibility, dragging their pooled numbers.
(That table's `ceres_lm` is the pyceres baseline with FD Jacobians, `bench/baselines.py:200`;
the native autodiff `ceres_rs` is a separate runner and is not in these summary tables.)
That gap is consistent with harness costs rather than the elimination mathematics: the
k+1-Jacobian evaluations per iterate and the absence of best-so-far harvesting at the deadline
(table above) tax both VarPro baselines before convergence quality enters into it.
Ceres's *Schur complement* solvers (DENSE/SPARSE_SCHUR) deserve one line: they eliminate a block
from the **linear** step's normal equations while still iterating all parameters with damping —
algebraically adjacent to VarPro, different trajectory, and the machinery Hong's patch builds on.

At p → 1000 the honest summary is: Algorithm-I VarPro halves the LM dimension whichever host
implements it (Alg II does not — §4b); symbfitrs's edge is automatic separable detection from
the expression string, tape-vectorised evaluation, and deadline harvesting; stock Ceres's edge
is everything around the step (sparse algebra, bounds, loss functions, threads, Dogleg, Schur)
— none of which the current single-block harness switches on. Both share the dense-algebra
wall in §3 for unstructured problems; both would need block structure (multi-curve, splines,
BA-like) to go past it.

## 5. Recommended additions, in order

1. **Weighted FitBenchmarking variant** (config-only: `use_errors` plumbing exists end-to-end,
   `bench/experiment.py:71`). Cheapest coverage of a shipped feature — and gate hardening, not
   just coverage: today a gate pass says nothing about the weighted path, so a weighted-arithmetic
   change rests on unit tests alone.
2. **Bounded variants** of NIST/FitB/synthetic peak problems (widths/rates ≥ 0, amplitudes ≥ 0).
   Needs a `bounds` field through `Case`/exporter and `SetParameterLowerBound` in the Ceres
   harness — small, and it exercises the VarPro-on/off switch at `src/fit.rs:58`. Same gate
   argument as (1): the bounded code path is currently unmeasured by the panel. (Adding either
   means a new panel version and recalibration — the owner's call, per the gate policy.)
3. **Scaling suite** (§3 families A–C, E, G; budgets log-spaced per p tier; raise or stream
   `MAX_THETA_P`). F/H need the compile-adversarial and vector-output work noted there.
4. **Lorentzian/pseudo-Voigt/EMG peak family** (expressible today; EMG via `expwerfc`) at
   p = 3–13 (realistic) and in peak-train scaling form (family C).
5. **Multi-curve global fits** (family D) — the realistic route to p ≈ 1000; bench-side stacking
   encoding first, library multi-dataset API only if the encoding proves misleading.
6. **Scaled MGH** (family F) on the Python harness now; honest Rust numbers wait on a
   vector-output tape API replacing the indicator trick.
7. **Multivariate/Feynman-style suite** (monomials, products, ridge nets d ≥ 3) — grammar already
   allows the variables; only fixtures are missing.
8. **Honest "Ceres VarPro" baselines** instead of vendoring the 2017 fork (§4b–c): (i) the cheap
   one — two-block Alg II (`use_inner_iterations` with the amplitudes as one block) reusing the
   existing tape functor split in two; (ii) the fair Alg-I comparison — a β-only reduced-residual
   cost function with hand-supplied Kaufman Jacobian on stock Ceres LM/Dogleg.
9. Later, needs library features first: robust losses, priors/regularisation at p ≈ m,
   ODE-trajectory model type, Bessel/Faddeeva ops. Until then these are bench-only gaps and
   should be labelled as such rather than silently absent.

## 6. Caveats

- The §3 numbers are one machine (Apple Silicon), one start per size, near-truth starts, the
  0.2.0 wheel (§3), and sum-structured expressions chosen to be favourable to hash-consing. They
  establish orders of magnitude and the budget-granularity problem, not publications-grade timings.
- Suite counts were taken from exported `problems.json` files, which reflect the Rust-exportable
  subsets (§1); Python-side suites (SAGE-Fit FD candidates, MGH vector form) are larger.
- §2's "commonly found" rests on the benchmark ecosystems this repo already draws from
  (Mantid/FitBenchmarking function catalogue, NIST StRD, MGH, SRBench/Feynman & Strogatz,
  Stringer) plus standard curve-fitting practice. §4's upstream claims were checked against
  Ceres's docs/`solver.h` and the Hong et al. patch README (accessed 2026-12-11):
  <https://ceres-solver.org/nnls_solving.html> (Inner Iterations),
  <https://github.com/ceres-solver/ceres-solver/blob/master/include/ceres/solver.h>,
  <https://github.com/jhh37/ceres-solver> (CVPR 2017 patch, RW2/EPI options).
