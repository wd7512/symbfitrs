# v0.2.0 Overhaul Plan (`dev-2-0`)

## 1. Vision & Philosophy

1. **Rust-First Dual-Installable Package**:
   - The repository root is a standard, self-contained Cargo package (`Cargo.toml` and `src/` at the root) so Rust users can depend on `symbfitrs` directly (`cargo add symbfitrs`) with zero Python, C++, or benchmark bloat (`default = []` in `Cargo.toml`).
   - Python remains a first-class installable package (`pip install symbfitrs` / `uv add symbfitrs`) built via `maturin` from the root `Cargo.toml` by enabling `--features python` (`src/python.rs` + `python/symbfitrs/`).
2. **True v0.1.0 Strip-Back to Prove the New Process**:
   - We strip the library on `dev-2-0` all the way back to the clean, minimal **v0.1.0 baseline** (~102 lines in `src/linalg.rs`, ~58 lines in `src/fit.rs`, ~160 lines in `src/driver.rs`, ~168 lines in `python/symbfitrs/__init__.py`).
   - Why? Not only does it give us a crystal-clear, ultra-compact starting point, **we already know that our post-0.1.0 math, speed, and feature improvements (`qrsolv`, flat-buffer normal equations, Jacobi SVD fallback, VarPro rank-deficiency handover, live-register tape reuse, convergence outputs, bounds, priors, etc.) are real wins**—making them the ultimate test cases to validate our new Stockfish-style PR gate process!
   - Every stripped feature AND every stripped performance/math improvement is placed into a GitHub Milestone with its own self-contained issue, ready to earn its way back into `dev-2-0` via focused PRs before `v0.2.0` is released to `main`.
3. **Hardened Repository Gate (`wills-agentic-tools` + Rust & Layout Checks)**:
   - Adopt `wills-agentic-tools` (`uv run gate` and `uv run check`) and extend the check suite with a strict **repository layout & dependency hygiene gate** (`repo-layout`) and **Rust quality gates** (`cargo fmt --check`, `cargo clippy`, `cargo test`).
4. **Stockfish-Style 3-Tier Runtime & Quality Gate**:
   - Every PR is judged by paired A/B execution on a single unsharded GitHub runner comparing the candidate commit against its target baseline, measuring **Python end-to-end wall time** (`wall_ms`), **pure Rust solver time** (`rust_ms`), **parallel batch throughput**, and **case-specific target loss & parameter recovery**.
5. **Isolated SOTA Baselines in `bench/`**:
   - Keep the best few SOTA solvers across Rust, Python, and C++ isolated entirely inside `bench/` (`bench/native/` for Rust `varpro` / `levenberg-marquardt` and C/C++ `Ceres` / `GSL`, and `bench/baselines.py` for Python `scipy` / `iminuit`), completely decoupled from the root `Cargo.toml` and `src/`.

---

## 2. Target Repository File Structure

This structure will be strictly enforced by our repository layout gate check:

```text
symbfitrs/
├── Cargo.toml                 # Root Rust package manifest (pure symbfitrs; default = [])
├── Cargo.lock                 # Locked Rust dependencies
├── pyproject.toml             # Maturin build + wills-agentic-tools [tool.devtools] config
├── uv.lock                    # Locked Python dev/bench dependencies
├── README.md
├── CHANGELOG.md
├── LICENSE
├── .python-version
├── .gitignore
├── .github/
│   └── workflows/
│       ├── ci.yml             # Static gates + Tier 1 (<10s branch check) + Tier 2 (~2m PR->dev gate)
│       ├── release-gate.yml   # Tier 3: Manual workflow_dispatch full dev->main gate
│       └── release.yml        # Tag/release wheel + crate publishing
├── src/                       # Core Rust library (stripped to clean v0.1.0 baseline)
│   ├── lib.rs                 # Public Rust API exports (Model, FitResult, Pool, compile)
│   ├── expr.rs                # Symbolic parser, differentiation, linear parameter detection
│   ├── tape.rs                # Vectorised bytecode tape
│   ├── special.rs             # Special math functions (erf, erfc)
│   ├── problem.rs             # Data-bound model evaluation & workspace buffers
│   ├── linalg.rs              # Core QR/SVD linear algebra (~100 LoC in v0.2.0 base)
│   ├── tracker.rs             # Budget timer, evaluations counter, best-loss tracker
│   ├── fit.rs                 # VarPro + LM orchestration
│   ├── driver.rs              # Single fit and multi-threaded batch Pool
│   ├── python.rs              # #[cfg(feature = "python")] PyO3 bindings (`symbfitrs._core`)
│   └── solvers/
│       ├── mod.rs             # Solver dispatch
│       ├── core.rs            # Shared Levenberg-Marquardt trust-region / damping step logic
│       ├── varpro.rs          # Separable Variable Projection + LM solver
│       └── full.rs            # Full-parameter LM solver
├── python/
│   └── symbfitrs/             # Python package wrapper (~165 LoC in v0.2.0 base)
│       ├── __init__.py        # Re-exports & Pythonic wrappers for compile, Model, Pool, FitResult
│       └── py.typed           # PEP 561 marker
├── bench/                     # Benchmark harness, 3-tier A/B gate engine, & SOTA baselines
│   ├── native/                # Isolated Cargo crate for C++ (Ceres, GSL) & Rust (varpro, minpack) SOTA baselines
│   │   ├── Cargo.toml
│   │   ├── build.rs
│   │   ├── ceres/
│   │   ├── gsl/
│   │   └── src/
│   ├── tiers/                 # Generator & definitions for Tier 1, Tier 2, Tier 3 benchmark suites
│   └── ...
├── tests/                     # Test suite enforced by wills-agentic-tools
│   ├── unit/                  # Mirrored unit tests for Python modules + test_architecture.py
│   └── integration/           # End-to-end Python + Rust package & gate tests
└── docs/
    ├── plans/
    │   └── PLAN_0_2_0.md      # This iterative overhaul plan
    └── how-to/
        ├── how-to-setup-a-pr.md
        └── how-to-do-a-release.md
```

---

## 3. Stripped-Back v0.2.0 Core API & Release Surface Inventory

### 3.1 Initial Stripped Core Surface on `dev-2-0` (matches `v0.1.0`)
- **`compile(expr, variables=("x",), params=None) -> Model`**
- **`Model.fit(x, y, *, p0=None, weights=None, budget_ms=5.0) -> FitResult`**
- **`Pool(threads=None).fit_many(jobs, *, variables=("x",), budget_ms=5.0, progress=True) -> list[FitResult]`**
- **`FitResult`**:
  - `names: tuple[str, ...]`
  - `params: np.ndarray`
  - `loss: float`
  - `status: str` (`"converged"`, `"stalled"`, `"deadline"`, `"failure"`, `"error"`)
  - `message: str`
  - `nfev: int`
  - `time_ms: float`
  - `success: bool` (property: `status in ("converged", "stalled") and isfinite(loss)`)
  - `__getitem__(name)` and `as_dict()`

### 3.2 Explicit `v0.1.3` -> `v0.2.0` API Inventory
Before merging `dev-2-0 -> main` for `v0.2.0`, every `v0.1.3` capability is classified explicitly:
- **Required for `v0.2.0` Release (Must earn re-entry into `dev-2-0` before `main` merge)**:
  - All 7 Phase B core math & speed improvements (`qrsolv`, flat-buffer normal equations, Jacobi SVD verification, VarPro rank-deficiency handover, live-register tape reuse, in-place Jacobian scaling, immediate worker wakeup).
  - Core Phase C ergonomics: convergence output and fit telemetry (`converged`, `steps`, `n_nonfinite`, and **opt-in** `history_ms` / `history_loss`), `Model.predict`, compiled `Model` jobs in `Pool.fit_many`, and extended special functions (`atan2`, `wrap`, `step`, `expwerfc`). `FitResult.status` remains the source for the stopping reason. The history records elapsed time and loss at each new best fit only when requested; the default path records none.
  - Parameter bounds (`bounds={name: (lo, hi)}`, #60).
  - Fit diagnostics (`Model.diagnose`, #61): rank, conditioning, unidentified directions, covariance, standard errors, correlations, and warnings; supports `weights` and `bounds`, not `prior`.
  - Profile likelihoods (`Model.profile`, #62): fixed-parameter grid, single `p0`, optional `bounds`, not multi-start.
- **Deferred beyond `v0.2.0`**
  - 2-D multi-start `p0` (#11), `trace` / `max_steps` (#14), and Gaussian priors (`prior=`) (#19).
- **Discontinued**
  - `symbfitrs.empirical_bayes` (#63) and the built-in Adam optimizer (`method="adam"` / `lr=`, #64).

---

## 4. Gate, Repository Hygiene & Stockfish Conciseness Rules (`wills-agentic-tools`)

We adopt `wills-agentic-tools` in `pyproject.toml` and enforce static code quality, repository architecture, and a **Stockfish-inspired anti-bloat discipline**:

### 4.1 `uv run gate` (Static & Correctness Gates)
- **Python**: `ruff format --check`, `ruff check`, `ty check python/symbfitrs`, `pytest`, `uv lock --check`.
- **Rust**: `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test --release --no-default-features`, `cargo test --release --features python`.

### 4.2 `uv run check` + Architectural Layout Gate (`tests/unit/test_architecture.py`)
- Enforces `wills-agentic-tools` checks (`test-layout`, `test-names`, `filename-portability`, `secrets`, `untracked-paths`).
- **Hard File & Directory Whitelist**:
  - Asserts exact allowed top-level repository files and directories.
  - Asserts exact allowed modules inside `src/` and `python/symbfitrs/`.
- **Root Crate Purity & Packaging Verification**:
  - Asserts root `Cargo.toml` has `default = []` and contains no C++ (`cc`) or external baseline solver (`varpro`, `levenberg-marquardt`, `nalgebra034`) dependencies.
  - Verifies `cargo package --list` excludes `bench/`, `tests/`, and `docs/`.
  - CI smoke-tests installing the built wheel from sdist/wheel in a clean virtualenv and compiling a minimal external Rust consumer against the root crate with default features.

### 4.3 Stockfish Ethos: Anti-Bloat, Readability & Complexity Budgets
In Stockfish development, **complexity is a liability**: every line of code must continuously justify its existence in measurable performance or capability, and deleting code without losing strength is celebrated as a major win. We enforce this mechanically:

1. **Zero-Plumbing Architecture (`FitOptions` Struct)**:
   - Internal solver configuration is passed via a single `FitOptions` struct with `Default`. New features touch only `FitOptions` and the exact lines where the math runs.
2. **Hard Function & Module Complexity Ceilings (Enforced by Clippy, Ruff & `test_architecture.py`)**:
   - **Max arguments per function**: `clippy::too_many_arguments` (max 5) and Ruff `PLR0913` (max 5 positional args) — bans positional tuple-plumbing.
   - **Max function complexity & length**: `clippy::cognitive_complexity` (max 25), `clippy::too_many_lines` (max 60 lines per function), and Ruff McCabe complexity `C901` (max 12) — bans deeply nested `if/else` spaghetti.
   - **Per-File LoC Budgets**: `test_architecture.py` enforces clear line-count ceilings on core production files (`src/*.rs` and `python/symbfitrs/__init__.py`, excluding `#[cfg(test)]` unit test blocks). To add a new feature when near a module's ceiling, the author must simplify existing code first.
3. **Replace, Don't Stack**:
   - When a superior numerical routine enters (e.g., `qrsolv` Givens sweep), it must **replace** the inferior path rather than stacking redundant fallback layers.

### 4.4 Routing-First Solver Dispatch

The solver is selected in one place, before any algorithm runs:

- `ProblemClass` / `Route` has three bins: `Linear`, `Separable`, `Full`.
- `Linear`: all parameters are jointly linear and no option disables projection. One
  dedicated OLS solve; no VarPro scaffolding and no left-basis `U`.
- `Separable`: at least one linear and one nonlinear parameter, with VarPro enabled.
  LM runs on the nonlinear parameters and hands rank-deficient cases to full LM.
- `Full`: no linear parameters, or an option (`bounds` on a linear parameter, later
  `prior`) disables VarPro.
- Rank-deficient linear problems stay in `Linear` and use the SVD/minimum-norm path.
- A new bin exists only when it selects a materially different algorithm. Add it at the
  classifier, never as a one-off branch inside a solver.
- The routing comments mark the extension points for `bounds`, `prior`, `profile`, and
  `diagnose`.

The router and pure-linear path are one standalone speed change. If they fail their own
gate, park them; #60 proceeds separately with the smallest local conditional needed to
disable VarPro for bounded linear parameters.

---

## 5. Stockfish-Style 3-Tier Runtime & Quality Gates

### 5.1 Workload-Matched Instrumentation & Benchmark "Solved" Definition
Every A/B benchmark run executes through the installed package (`Model.fit` and `Pool.fit_many`) in isolated virtual environments (`base` vs `candidate`) with order-balanced interleaved `AB / BA` rounds on the **same single unsharded GitHub runner**, recording:
1. **Single-Threaded Latency (`threads=1`)**:
   - `wall_ms`: End-to-end Python call wall time (captures Python wrapper, PyO3 marshaling, and Rust compilation/solving).
   - `rust_ms`: Pure Rust execution time reported by `FitResult.time_ms` (diagnostic for raw Rust solver speed).
2. **Multi-Threaded Batch Throughput (`Pool.fit_many`, fixed thread count)**:
   - Elapsed batch wall time across a multi-curve workload.
3. **Quality & Benchmark "Solved" Criteria (Independent of `FitResult.success`)**:
   - A fit is only scored as **benchmark-solved** if its final residual loss reaches the case's **ground-truth target loss** ($\text{loss} \le \text{target\_loss}$) within the time budget—never merely because `FitResult.success` is `True` (since a stalled fit can be finite at a poor loss).
   - For deadline-limited fits that consume the full budget, the gate compares the **achieved loss at deadline**.
   - For synthetic `(equation, data, true_p)` problems, the gate checks **parameter recovery** ($\|\hat{\theta} - \theta^*\| \le \text{tol}$ on uniquely identifiable models) and **prediction/loss alignment** on rank-deficient or symmetric models where multiple parameter vectors represent the same optimum.

### 5.2 The 3 Gate Tiers (All Unsharded on a Single Runner for Identical CPU Conditions)

| Tier | Trigger | Baseline Resolution | Budget | Problem Set Design |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Branch Quick Gate (`G0`)** | Every branch push (`on: push`) | Feature branch push: `git merge-base HEAD origin/dev-2-0` (or `origin/dev`). Direct push to `dev-2-0`/`dev`: `github.event.before` (`HEAD~1`). Never compares `HEAD` to itself! | **< 10s** measurement | **~500–1,000 varied `(equation, data, true_p)` cases + targeted numerical reproducers**: deterministic synthetic generator spanning linear, separable nonlinear (exponentials, Gaussians, rational, damped sinusoids, sigmoids, power laws, 1D–3D multi-variable, rank-deficient proportional columns, VarPro rank-loss starts), varied data sizes ($N \in [20, 2000]$), parameter counts ($p \in [2, 25]$), noise levels, and starting perturbations. Calibrated on hosted runners to finish interleaved `AB/BA` rounds in <10s. |
| **Tier 2: PR -> `dev` Gate (`G1`)** | Any PR targeting `dev-2-0` or `dev` | `github.event.pull_request.base.sha` (or merge-base with `github.base_ref`) | **~2 mins** (~60s base + ~60s candidate) | **Fixed stratified subset of the actual Tier 3 workload**: synthetic families, reproducers, MGH, NIST StRD, scale (p2–p99, near/far), FitBenchmarking and Stringer2019, plus the multi-threaded `Pool.fit_many` throughput batch (~500 fits across order-balanced interleaved `AB/BA` rounds). Every case is byte-identical to its Tier 3 counterpart. Blocking check to merge into `dev-2-0` / `dev`. |
| **Tier 3: `dev` -> `main` Release Gate (`G2`)** | Manual (`workflow_dispatch`) on `dev -> main` PRs | `origin/main` (or pinned `v0.1.3` release tag) | **Full sweep** (~5–15 mins on a **single unsharded GH runner**) | **Complete benchmark suite on one machine**: Tier 2 at high repetition count + large-scale synthetic sweep (up to ~100 parameters), FitBenchmarking, real biological curve batches, and SOTA baseline check. Running unsharded on a single VM guarantees Base and Candidate share the exact same physical CPU, cache, and thermal conditions across all suites. Must pass on the exact release candidate SHA to merge into `main` and trigger release. |

### 5.3 Acceptance Criteria & A/A Noise Calibration
- **Fixed Case Set & Per-Case Non-Regression**: Base and Candidate are evaluated on the exact same fixed case list (including any failures/NaNs). Both the aggregate score and per-case regressions (any previously solved case becoming unsolved) are reported.
- **Shared Quality Gate**: All three tiers apply the same blocking per-case rules to the paired fit records, independently of speed. The report identifies missing required evidence and explains when a check does not apply. Tier 2 evidence covers the frozen sample. Tier 3 is the full release comparison against published v0.1.3.
- **Runner Noise Calibration (A/A Test)**: Before locking the blocking speed floor (e.g., `0.995x`), we run an A/A benchmark (comparing the same build against itself across repeated runs on `ubuntu-latest`) to measure empirical runner variance and define an auto-retry rule for borderline noise.
- **Four Clear PR Acceptance Modes (with $\Delta\text{LoC}$ Scorecard on Every Report)**:
  1. **Simplification PR ($\Delta \text{LoC} < 0$)**: Passes if no solved cases are lost ($\Delta \text{solved} \ge 0$, 0 case regressions) and runtime is non-regressing within the calibrated noise bound.
  2. **Speed Optimization PR**: Must show a statistically significant speedup on `wall_ms` / `rust_ms` (or lower deadline loss) with 0 quality regressions, justified against $\Delta \text{LoC}$ on the scorecard.
  3. **Numerical Correctness / Accuracy PR**: Must fix its targeted numerical reproducer (and improve solved count / loss) while staying within its issue's Target LoC Budget and showing non-regression on the remaining suite.
  4. **Feature Re-entry PR**: Must stay within its issue's Target LoC Budget, pass all feature tests, and prove **zero overhead** (non-regression on both `wall_ms` and `rust_ms`) on the core benchmark suite when the feature is unused.

---

## 6. Branch Strategy, Re-Entry Lifecycle & `v0.2.0` Release Flow

To ensure the published `v0.2.0` package on `main` (PyPI & Cargo) is **strictly faster, more accurate, and cleaner than `v0.1.3`**, we use `dev-2-0` as the staging integration branch for the entire `v0.2.0` cycle:

```text
1. Setup Foundation on `dev-2-0`:
   main (v0.1.3) ──> dev-2-0 (Restructured Rust-first layout + stripped v0.1.0 core + 3-Tier Gate Engine)

2. Re-Entry PRs into `dev-2-0` (Tier 1 <10s + Tier 2 ~2m Gate against `dev-2-0` parent):
   ├── PR: Fast Cholesky Normal Eqs (<=50 LoC)      ──> passes Tier 2 speedup gate  ──> merges into dev-2-0
   ├── PR: MINPACK qrsolv Givens Sweep (<=60 LoC)   ──> passes Tier 2 speedup gate  ──> merges into dev-2-0
   ├── PR: Verified Jacobi SVD Fallback (<=70 LoC)  ──> passes Tier 2 accuracy gate ──> merges into dev-2-0
   ├── PR: VarPro Rank-Deficient Handover (<=35 LoC)──> passes Tier 2 accuracy gate ──> merges into dev-2-0
   ├── PR: Live-Register Tape Slot Reuse (<=50 LoC) ──> passes Tier 2 speedup gate  ──> merges into dev-2-0
   └── PRs: Milestone Features (FitOptions-based)   ──> pass Tier 2 zero-overhead + LoC budget ──> merge into dev-2-0

3. Release Promotion (`dev-2-0` ──> `main` & `dev`):
   - Complete staging sign-off first: all in-scope features merged, `static`/Tier 1/Tier 2 green, known-regression reproducers passing, and version/changelog/docs frozen.
   - Run Tier 3 Full Release Gate (`G2`, manual workflow_dispatch) on the exact frozen candidate SHA, comparing it against published `v0.1.3` (`origin/main`). Do not run Tier 3 on unfinished staging.
   - Verify the candidate beats `v0.1.3` on speed and quality with no per-case regressions, has at most 3,000 production lines (about 6% fewer than v0.1.3), and produces a wheel at least 10% smaller.
   - Remove temporary `dev-2-0` trigger from `ci.yml`, sync `dev` to `dev-2-0`, merge `dev -> main` via Release PR, tag `v0.2.0`, publish wheels + crate, and delete temporary `dev-2-0`.
```

---

## 7. GitHub Milestones & Issues Plan

Every feature and post-0.1.0 performance optimization stripped in `dev-2-0` is tracked as an individual issue with an explicit **Target LoC Budget** and **Reproducer / Acceptance Criterion** so it re-enters `dev-2-0` cleanly before we cut `v0.2.0` to `main`.

Milestones on GitHub:

| Milestone | Issues |
| :--- | :--- |
| **v0.2.0 Core & Gate Overhaul** | #48, #49, #46, #47 |
| **v0.2.x Core Math & Speed Re-entry** | #50–#56 |
| **v0.2.x Feature Re-entry** | Required: #57, #60, #61, #62 (plus merged #58, #59). Deferred: #11, #14, #19. Discontinued: #63, #64. |

### Phase A Issues (Foundation on `dev-2-0`)
- **#48 — Phase A1: Rust-first restructure and v0.1.0 core strip-back**: move `rust/` to root `Cargo.toml` + `src/`, isolate native SOTA baselines into `bench/native/`, add `FitOptions`, strip to the `v0.1.0` core.
- **#49 — Phase A2: Adopt `wills-agentic-tools`, layout and complexity gates**: configure `[tool.devtools]`, Clippy/Ruff complexity ceilings, packaging smoke checks, and `test_architecture.py` whitelists and LoC budgets.
- **#46 — Phase A3: Tier 1 + Tier 2 CI speed and quality gates (G0/G1)**: deterministic `(equation, data, true_p)` corpus, numerical reproducers, paired A/B runner, per-event baseline SHA resolution, A/A calibration.
- **#47 — Phase A4: Tier 3 release gate (G2), promotion and publish**: single-runner full comparison against `origin/main` (`v0.1.3`), atomic promotion, PyPI + Cargo release.

### Phase B Issues (Core Math & Speed Re-entry into `dev-2-0` before `v0.2.0` Release)
Each proven post-0.1.0 algorithmic win re-enters `dev-2-0` via its own gated PR with a strict conciseness budget:
- **#50 — Phase B5: Tall Cholesky normal equations + iterative refinement** (budget ≤ 50 LoC; Tier 2 speed).
- **#51 — Phase B6: MINPACK `qrsolv` Givens sweep for damped LM steps** (budget ≤ 60 LoC; replaces per-step SVD).
- **#52 — Phase B7: Verified SVD + one-sided Jacobi fallback** (budget ≤ 70 LoC; proportional-column and MGH17 reproducers).
- **#53 — Phase B8: VarPro rank-deficient basis handover to full LM** (budget ≤ 35 LoC; `a*(1 - b**i)` reproducer).
- **#54 — Phase B9: Lazy tape binding + live-register slot sharing** (budget ≤ 50 LoC; O(m) memory).
- **#55 — Phase B10: In-place Jacobian scaling + nonlinear-only VarPro tape** (budget ≤ 40 LoC).
- **#56 — Phase B11: Immediate worker wakeup in `Pool.fit_many`** (budget ≤ 25 LoC).

### Phase C Issues (Feature Re-entry into `dev-2-0` / `v0.2.x`)
Each feature returning to the package must pass the zero-overhead and LoC gates.

Required for v0.2.0:

- **#57 — Phase C12: Convergence output and opt-in step history** (`converged`, `steps`, `n_nonfinite`, opt-in `history_ms` / `history_loss`). History is a deliberate behaviour change from v0.1.3; the default path records none.
- **#58 — Phase C13: `Model.predict`, `Model.jacobian` and compiled models in `Pool.fit_many`** (merged).
- **#59 — Phase C14: `atan2`, `wrap`, `step`, `expwerfc` and parameter-wins-over-`pi`** (merged).
- **#60 — Phase C15: Parameter bounds (`bounds={name: (lo, hi)}`)**.
- **#61 — Phase C19: Fit diagnostics (`Model.diagnose`)** (re-queued from #36); `weights` and `bounds`, no `prior`.
- **#62 — Phase C20: Profile likelihoods (`Model.profile`)**; single `p0` and optional `bounds`, no multi-start.

Deferred beyond v0.2.0:

- **#11 — Phase C16: Multi-start fitting (2-D `p0`, `start_losses`, `start_params`)**.
- **#14 — Phase C17: Accepted-step parameter trace and `max_steps`**.
- **#19 — Phase C18: Gaussian priors / MAP regularisation (`prior=(mean, cov)`)**.

Discontinued: empirical Bayes (#63) and first-order Adam (#64).

---

## 8. Detailed Execution Specification (Cold-Start Playbook)

This section provides the exact manifests, type signatures, reference commit SHAs, architectural gate assertions, and statistical CLI contracts so any engineer or agent can execute this plan cold without ambiguity.

### 8.1 Exact Root `Cargo.toml` & `pyproject.toml` Specifications

#### Root `Cargo.toml`
Move `rust/Cargo.toml` -> `Cargo.toml` and `rust/src/` -> `src/`. Strip out `build.rs`, `ceres/`, `gsl/`, `varpro`, `nalgebra034`, and `levenberg-marquardt` (moving those into `bench/native/`):

```toml
[package]
name = "symbfitrs"
version = "0.2.0-dev"
edition = "2021"
description = "Fast nonlinear least-squares fitter (variable projection + LM)"
license = "MIT"
readme = "README.md"
repository = "https://github.com/wd7512/symbfitrs"
exclude = ["bench/**", "tests/**", "docs/**", "examples/**", ".github/**"]

[lib]
name = "symbfitrs"
path = "src/lib.rs"
crate-type = ["cdylib", "rlib"]

[features]
default = []
python = ["dep:pyo3"]

[dependencies]
nalgebra = "0.35"
libm = "0.2"
pyo3 = { version = "0.30", features = ["abi3-py310", "extension-module"], optional = true }

[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
debug = false
panic = "unwind"
```

#### Root `pyproject.toml`
Update `pyproject.toml` to point `maturin` at the root `Cargo.toml` and configure `wills-agentic-tools`:

```toml
[build-system]
requires = ["maturin>=1.9,<2"]
build-backend = "maturin"

[project]
name = "symbfitrs"
dynamic = ["version"]
description = "Fast nonlinear least-squares fitting on millisecond CPU budgets."
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
authors = [{ name = "William Dennis" }]
requires-python = ">=3.10"
dependencies = ["numpy>=1.23", "tqdm>=4.60"]

[dependency-groups]
dev = [
    "wills-agentic-tools",
    "pytest>=8.3",
    "pytest-timeout>=2.3",
    "pytest-xdist>=3.6",
    "ruff>=0.11",
    "ty>=0.0.1a0",
]
bench = [
    "scipy>=1.13",
    "threadpoolctl>=3.5",
    "pandas>=2.2",
    "tabulate>=0.9",
    "matplotlib>=3.9",
    "sympy>=1.13",
    "pydantic>=2.7",
]

[tool.maturin]
manifest-path = "Cargo.toml"
python-source = "python"
module-name = "symbfitrs._core"
features = ["python"]
no-default-features = true
include = [{ path = "LICENSE", format = "sdist" }]

[tool.devtools.gate]
source = "python/symbfitrs"
tests = ["tests/unit", "tests/integration"]

[tool.devtools.check]
source_package = "python/symbfitrs"
unit_tests = "tests/unit"
tests_dir = "tests"
mirror_exceptions = [
    "tests/unit/test_architecture.py",
    "tests/unit/test_rust_gate.py",
]
changelog_exempt = ["docs/", "bench/", "tests/"]
base = "origin/dev-2-0"

[tool.uv]
default-groups = ["dev", "bench"]
cache-keys = [{ file = "pyproject.toml" }, { file = "Cargo.toml" }, { file = "src/**/*.rs" }]

[tool.uv.sources]
wills-agentic-tools = { git = "https://github.com/wd7512/wills-agentic-tools", tag = "v0.2.1" }
```

*Note on how `uv run gate` executes the Rust gates*: Because `wills-agentic-tools` runs `pytest` on `[tool.devtools.gate].tests`, `tests/unit/test_rust_gate.py` runs `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test --release --no-default-features`, and `cargo package --list --allow-dirty` as deterministic subprocess assertions. Thus a single `uv run gate` command checks both Python and Rust!

---

### 8.2 Exact Stripped Core Rust API & `FitOptions` Contract

When stripping `src/` back to `v0.1.0` (`git checkout v0.1.0 -- ...`), introduce `FitOptions` immediately in `src/driver.rs` / `src/fit.rs` so no function ever takes >5 arguments:

```rust
// src/driver.rs (and re-exported in src/lib.rs)
#[derive(Clone, Debug)]
pub struct FitOptions {
    pub budget_ms: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self { budget_ms: 5.0 }
    }
}

#[derive(Clone, Debug)]
pub struct FitResult {
    pub names: Vec<String>,
    pub params: Vec<f64>,
    pub loss: f64,
    pub status: &'static str,
    pub message: String,
    pub nfev: usize,
    pub time_ms: f64,
}
```

And in `src/lib.rs`, publicly export the clean Rust API so external Rust crates can use `symbfitrs` directly:
```rust
pub use driver::{compile, fit_many, CompiledModel as Model, FitJob, FitOptions, FitResult};
```

---

### 8.3 Hard Repository Layout & LoC Budget Spec (`tests/unit/test_architecture.py`)

`tests/unit/test_architecture.py` must enforce the following exact invariants:

1. **Allowed Top-Level Tracked Entries (`git ls-files`)**:
   ```python
   ALLOWED_TOP_LEVEL = {
       ".github", ".gitignore", ".python-version",
       "CHANGELOG.md", "Cargo.lock", "Cargo.toml",
       "LICENSE", "README.md", "pyproject.toml", "uv.lock",
       "src", "python", "bench", "tests", "docs", "examples",
   }
   ```
2. **Allowed Files Under `src/`**:
   ```python
   ALLOWED_RUST_SRC = {
       "src/lib.rs", "src/expr.rs", "src/tape.rs", "src/special.rs",
       "src/problem.rs", "src/linalg.rs", "src/tracker.rs", "src/fit.rs",
       "src/driver.rs", "src/python.rs",
       "src/solvers/mod.rs", "src/solvers/core.rs",
       "src/solvers/varpro.rs", "src/solvers/full.rs",
   }
   ```
3. **Production Line-of-Code (LoC) Budgets (Non-blank, non-comment lines before `#[cfg(test)]`)**:
   - `src/lib.rs`: $\le 40$
   - `src/special.rs`: $\le 70$
   - `src/fit.rs`: $\le 90$
   - `src/tracker.rs`: $\le 150$
   - `src/python.rs`: $\le 220$
   - `src/problem.rs`: $\le 250$
   - `src/driver.rs`: $\le 260$
   - `src/linalg.rs`: $\le 320$ (starts at ~100 in stripped v0.1.0; ceiling allows concise re-entry of Cholesky + `qrsolv` + Jacobi SVD)
   - `src/tape.rs`: $\le 380$
   - `src/solvers/mod.rs`: $\le 70$, `src/solvers/full.rs`: $\le 90$, `src/solvers/core.rs`: $\le 220$, `src/solvers/varpro.rs`: $\le 220$
   - `src/expr.rs`: $\le 750$
   - `python/symbfitrs/__init__.py`: $\le 250$ (starts at ~165 in stripped v0.1.0)
4. **Root `Cargo.toml` Dependency & Packaging Hygiene**:
   - Parse `Cargo.toml` with `tomllib`: assert `features["default"] == []`.
   - Assert `"dependencies"` keys are a subset of `{"nalgebra", "libm", "pyo3"}`.
   - Assert `"build-dependencies"` is absent.
   - Run `cargo package --list --allow-dirty` and assert no path starts with `bench/`, `tests/`, `docs/`, or `examples/`.

---

### 8.4 Exact Reference Git Commits for Stripping & Re-Entry Issues

Every milestone issue has an exact reference SHA in git history so the implementer can inspect the historical diff (`git show <sha>`) while crafting a cleaner, more concise version for `dev-2-0`:

| Issue / Step | Reference Commit SHA | Key Files / Functions to Inspect | Target Net LoC Budget |
| :--- | :--- | :--- | :--- |
| **Phase A1: Strip to v0.1.0 Core** | `v0.1.0` (`3b42851`) | `rust/src/**`, `python/symbfitrs/__init__.py` | Baseline (~2,100 production LoC) |
| **Phase B5: Tall Cholesky Normal Eqs + Refinement** | `0510067`, `0c3bb3f`, `8fd027b` | `linalg.rs` (`NormalFactor`, flat $p \le 16$ Gram/Cholesky, 1-step refinement) | $\le 50$ LoC |
| **Phase B6: MINPACK `qrsolv` Givens Sweep** | `decdcc6` | `linalg.rs` (`qrsolv`, Householder QR + Givens damping sweep) | $\le 60$ LoC |
| **Phase B7: Verified SVD + Jacobi SVD Fallback** | `ed577eb` | `linalg.rs` (`A V = U Σ` check + one-sided Jacobi SVD) | $\le 70$ LoC |
| **Phase B8: VarPro Rank-Deficient Handover** | `ed577eb` | `fit.rs` (continue with full LM when VarPro ends at rank-deficient $\Phi$) | $\le 35$ LoC |
| **Phase B9: Lazy Tape Binding & Live-Register Slot Sharing** | `04c5a07` | `tape.rs`, `problem.rs` (recycle dynamic register slots after last reader) | $\le 50$ LoC |
| **Phase B10: In-Place Jacobian Scaling & VarPro Tape** | `48c9cda`, `710b225`, `81254c6` | `solvers/core.rs`, `solvers/varpro.rs` | $\le 40$ LoC |
| **Phase B11: Immediate Worker Wakeup in `Pool.fit_many`** | `c88a8d0` | `driver.rs`, `python.rs` (`Condvar` notification on batch completion) | $\le 25$ LoC |
| **Phase C12: Convergence & Opt-In History** | `0f3b0b4`, `d0203b5` | `tracker.rs`, `FitResult` (`converged`, `steps`, `n_nonfinite`, opt-in `history_ms`, `history_loss`) | $\le 45$ LoC |
| **Phase C13: `Model.predict`, `Model.jacobian` & `Model` in `Pool`** | `0f3b0b4`, `42ecd87` | `driver.rs`, `python.rs`, `python/symbfitrs/__init__.py` | $\le 45$ LoC |
| **Phase C14: Special Functions (`atan2`, `wrap`, `step`, `expwerfc`)** | `cfeee78`, `0f3b0b4` | `expr.rs`, `special.rs`, `tape.rs` | $\le 55$ LoC |
| **Phase C15: Parameter Bounds (`bounds=`)** | `3d34c92` | `solvers/core.rs`, `FitOptions` (active-set box constraints) | $\le 75$ LoC |
| **Phase C16: Multi-Start Fitting (`2-D p0`)** | `0477767` | `driver.rs`, `FitOptions` | $\le 45$ LoC |
| **Phase C17: Parameter Trace & `max_steps`** | `d0203b5` | `tracker.rs`, `FitOptions` | $\le 35$ LoC |
| **Phase C18: Gaussian Priors (`prior=`)** | `42ecd87` | `problem.rs`, `FitOptions` | $\le 50$ LoC |
| **Phase C19: Fit Diagnostics (`Model.diagnose`)** | `9785460`, `0f4b5d9` | `python/symbfitrs/__init__.py` (or dedicated `python/symbfitrs/diagnose.py`) | $\le 95$ LoC |
| **Phase C20: Profile Likelihoods (`Model.profile`)** | `b40f92d` | `python/symbfitrs/__init__.py` | $\le 55$ LoC |

Empirical Bayes (#63) and Adam (#64) are discontinued; their reference commits remain in
git history but are not v0.2.0 deliverables.

---

### 8.5 3-Tier Stockfish Benchmark CLI & Statistical Contract

#### Unified CLI Entrypoint
```bash
uv run python -m bench.tiers run \
  --tier {tier1,tier2,tier3} \
  --base-python /tmp/base-venv/bin/python \
  --cand-python /tmp/cand-venv/bin/python \
  --base-sha "$BASE_SHA" \
  --cand-sha "$CAND_SHA" \
  --mode {speed,accuracy,feature,simplify} \
  --summary-md gate-summary.md \
  --summary-json gate-summary.json
```

#### Baseline SHA Resolution in `.github/workflows/ci.yml`
```bash
if [ "$GITHUB_EVENT_NAME" = "pull_request" ]; then
  BASE_SHA="${{ github.event.pull_request.base.sha }}"
elif [ "$GITHUB_REF_NAME" = "dev-2-0" ] || [ "$GITHUB_REF_NAME" = "dev" ]; then
  BASE_SHA="${{ github.event.before }}"
else
  BASE_SHA="$(git merge-base HEAD origin/dev-2-0 2>/dev/null || git merge-base HEAD origin/dev)"
fi
```

#### Order-Balanced Paired Execution & Decision Math
1. **Execution Protocol**:
   - Warmup round (discarded): run Base (`A`) and Candidate (`B`) once on a 32-case slice to warm OS page cache, Python imports, and CPU frequency scaling.
   - Measured rounds ($R$ blocks; $R=4$ for Tier 1, $R=8$ for Tier 2, $R=12$ for Tier 3):
     - Odd blocks run `A` then `B`; even blocks run `B` then `A` (`AB, BA, AB, BA, ...`).
   - Each block records per-case `(loss, status, rust_ms)` and total block `(wall_ms, rust_ms_sum)` for single-threaded latency (`threads=1`), plus batch `wall_ms` for multi-threaded `Pool.fit_many(threads=4)`.
2. **Quality & Reproducer Scoring**:
   - Case $i$ is **solved** iff $\text{isfinite}(\text{loss}_i)$ and $\text{loss}_i \le \text{target\_loss}_i$ (and for uniquely identifiable synthetic models with true parameter vector $\theta^*_i$, $\max_j |\hat{\theta}_{i,j} - \theta^*_{i,j}| / \max(|\theta^*_{i,j}|, 1) \le \text{param\_tol}_i$).
   - **Hard Non-Regression Check**: Any case $i$ solved by Base across all $R$ rounds that fails in Candidate is flagged as a `CASE_REGRESSION`.
3. **Speed Ratio & Confidence Bound**:
   - For each paired block $r \in \{1 \dots R\}$, compute log speed ratio $d_r = \ln(T_{\text{base}, r} / T_{\text{cand}, r})$ for both `wall_ms` and `rust_ms`.
   - Mean speedup ratio $= \exp(\bar{d})$, with 95% lower confidence bound $\text{LCB}_{95} = \exp(\bar{d} - t_{0.95, R-1} \cdot s_d / \sqrt{R})$.
   - **Pass Rule**:
     - `simplify` ($\Delta \text{LoC} < 0$) / `feature` / `accuracy`: 0 `CASE_REGRESSION`s, $\Delta \text{solved} \ge 0$ (`> 0` or reproducer fixed for `accuracy`), and $\text{LCB}_{95} \ge 1 - \epsilon_{\text{noise}}$ (where $\epsilon_{\text{noise}}$ is calibrated by the A/A self-test, initially $0.015$).
     - `speed`: 0 `CASE_REGRESSION`s, $\Delta \text{solved} \ge 0$, and median speedup $> 1.01\times$ with $\text{LCB}_{95} \ge 1.00\times$.

