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
  - Core Phase C ergonomics: convergence output (`converged` / `steps` / `history_ms` / `history_loss`), `Model.predict`, compiled `Model` jobs in `Pool.fit_many`, and extended special functions (`atan2`, `wrap`, `step`, `expwerfc`).
- **Candidate `v0.2.0` / `v0.2.x` Features (Re-enter only if they pass the zero-overhead & LoC conciseness gate; otherwise documented in `CHANGELOG.md` as intentional `0.2.0` simplifications slated for `0.2.x`)**:
  - `bounds`, 2-D multi-start `p0`, `trace` / `max_steps`, `prior`, `Model.diagnose`, `Model.profile`, `empirical_bayes`.
- **Intentionally Dropped unless Proven**:
  - `method="adam"` / `lr=` (first-order Adam optimizer).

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
| **Tier 2: PR -> `dev` Gate (`G1`)** | Any PR targeting `dev-2-0` or `dev` | `github.event.pull_request.base.sha` (or merge-base with `github.base_ref`) | **~2 mins** (~60s base + ~60s candidate) | **Tier 1 corpus + MGH + NIST StRD + hard nonlinear families + multi-threaded `Pool.fit_many` throughput batch** (~1,500–3,000 fits across order-balanced interleaved `AB/BA` rounds). Blocking check to merge into `dev-2-0` / `dev`. |
| **Tier 3: `dev` -> `main` Release Gate (`G2`)** | Manual (`workflow_dispatch`) on `dev -> main` PRs | `origin/main` (or pinned `v0.1.3` release tag) | **Full sweep** (~5–15 mins on a **single unsharded GH runner**) | **Complete benchmark suite on one machine**: Tier 2 at high repetition count + large-scale synthetic sweep (up to ~100 parameters), FitBenchmarking, real biological curve batches, and SOTA baseline check. Running unsharded on a single VM guarantees Base and Candidate share the exact same physical CPU, cache, and thermal conditions across all suites. Must pass on the exact release candidate SHA to merge into `main` and trigger release. |

### 5.3 Acceptance Criteria & A/A Noise Calibration
- **Fixed Case Set & Per-Case Non-Regression**: Base and Candidate are evaluated on the exact same fixed case list (including any failures/NaNs). Both the aggregate score and per-case regressions (any previously solved case becoming unsolved) are reported.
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
   - Run Tier 3 Full Release Gate (`G2`, manual workflow_dispatch) comparing `dev-2-0` against `origin/main` (v0.1.3).
   - Verify `dev-2-0` beats `v0.1.3` on speed and quality while having a fraction of the code complexity.
   - Remove temporary `dev-2-0` trigger from `ci.yml`, sync `dev` to `dev-2-0`, merge `dev -> main` via Release PR, tag `v0.2.0`, publish wheels + crate, and delete temporary `dev-2-0`.
```

---

## 7. GitHub Milestones & Issues Plan

Every feature and post-0.1.0 performance optimization stripped in `dev-2-0` is tracked as an individual issue with an explicit **Target LoC Budget** and **Reproducer / Acceptance Criterion** so it re-enters `dev-2-0` cleanly before we cut `v0.2.0` to `main`.

### Phase A Issues (Foundation on `dev-2-0`)
1. **Repo Restructure & v0.1.0 Core Strip-Back on `dev-2-0`**: Move `rust/` to root `Cargo.toml` + `src/`, isolate native SOTA baselines into `bench/native/`, introduce `FitOptions` struct, and strip `src/` and `python/` to the v0.1.0 baseline.
2. **Adopt `wills-agentic-tools` & Hard File-Structure + Complexity Gate**: Configure `[tool.devtools]`, Clippy/Ruff complexity ceilings, packaging smoke checks, and `test_architecture.py` layout & per-file LoC enforcement.
3. **CI Speed & Quality Testing (`G0` <10s Branch Check & `G1` ~2m PR Gate)** *(updates #46)*: Build the deterministic `(equation, data, true_p)` + numerical-reproducer generator, paired A/B runner (`wall_ms`, `rust_ms`, batch throughput, $\Delta\text{LoC}$ scorecard), and run the A/A noise calibration.
4. **Release Automation (`G2` Manual Full Gate & Publish)** *(updates #47)*: Full single-runner comparison against `origin/main` (`v0.1.3`), plus dual PyPI + Cargo release workflow.

### Phase B Issues (Core Math & Speed Re-entry into `dev-2-0` before `v0.2.0` Release)
Each proven post-0.1.0 algorithmic win re-enters `dev-2-0` via its own gated PR with a strict conciseness budget:
5. **Fast Tall Cholesky Normal Equations + Iterative Refinement** (Target budget: $\le 50$ net LoC; Acceptance: Tier 2 speedup on tall problems).
6. **MINPACK `qrsolv` Givens Sweep for Damped LM Steps** (Target budget: $\le 60$ net LoC; Acceptance: replaces per-step SVD, Tier 2 speedup on MGH/square/ill-conditioned problems).
7. **Verified SVD (`A V = U Σ`) + One-Sided Jacobi SVD Fallback** (Target budget: $\le 70$ net LoC; Acceptance: fixes rank-deficient proportional-column `i*(1*x1 + ... + 10*x10)` and 2x2 MGH17 SVD reproducers with 0 speed regression).
8. **VarPro Rank-Deficient Basis Handover to Full LM** (Target budget: $\le 35$ net LoC; Acceptance: fixes `a*(1 - b**i)` from `b = 1` rank-loss stationary point reproducer with 0 speed regression).
9. **Lazy Tape Binding & Live-Register Slot Sharing ($O(m^2) \to O(m)$ memory)** (Target budget: $\le 50$ net LoC; Acceptance: Tier 2 speedup & memory reduction on large-expression MGH/synthetic problems).
10. **In-Place Jacobian Scaling & Nonlinear-Only VarPro Tape Binding** (Target budget: $\le 40$ net LoC; Acceptance: Tier 2 speedup on separable models with $\ge 4$ linear params).
11. **Immediate Worker Completion Notification in `Pool.fit_many`** (Target budget: $\le 25$ net LoC; Acceptance: lowers batch latency on fast `Pool.fit_many` calls).

### Phase C Issues (Feature Re-entry into `dev-2-0` / `v0.2.x`)
Each stripped user-facing feature gets its own issue and must pass the zero-overhead gate + LoC budget:
12. **Convergence Output & Step History (`converged`, `steps`, `history_ms`, `history_loss`, `n_nonfinite`)** *(updates #14)*.
13. **Model Evaluation Helpers (`Model.predict`, `Model.jacobian`) & Compiled `Model` Jobs in `Pool.fit_many`**.
14. **Extended Special Functions (`atan2`, `wrap`, `step`, `expwerfc`) & Parameter-Wins-Over-`pi` Rule**.
15. **Parameter Bounds (`bounds={name: (lo, hi)}`)** — active-set box-constrained LM via `FitOptions`.
16. **Multi-Start Fitting (`2-D p0`, `start_losses`, `start_params`)** *(updates #11)*.
17. **Accepted-Step Parameter Trace & Step Limit (`trace=True`, `max_steps=k`)** *(split from #14)*.
18. **Gaussian Priors / MAP Regularisation (`prior=(mean, cov)`)** *(updates #19)*.
19. **Fit Diagnostics (`Model.diagnose`, `Diagnostics`)** *(re-queued from #36)*.
20. **Profile Likelihoods (`Model.profile`, `ProfileResult`)**.
21. **Empirical Bayes (`symbfitrs.empirical_bayes`, `EmpiricalBayesResult`)**.
22. **First-Order Optimizer (`method="adam"`, `lr=`)** (evaluate if wanted; otherwise omit from `v0.2.0`).
