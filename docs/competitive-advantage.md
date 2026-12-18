# Competitive advantage map

Where symbfitrs is measurably ahead of other fitters, where it is level or behind, and where
nobody has measured yet. The statuses come from versioned evidence
([`competitive/register.csv`](competitive/register.csv)) by fixed rules
([`competitive/taxonomy.toml`](competitive/taxonomy.toml)). They are regenerated, not hand-edited
(see [Updating the map](#updating-the-map)). Tracked in #291.

> **Draft — awaiting owner review.** The taxonomy, the parity policy (1.2× time band, 5-point
> success margin) and the research priorities below are proposals. Until they are approved, no
> status here is a published competitive claim.

## In two minutes

- **Ahead (measured, 0.4.0):** every measured cell with p ≤ 8, for small dense, separable and
  structured problems. symbfitrs solves at least as many cases as each of 13 alternatives and is
  1.9–320× faster on the cases both solve (PyTorch Adam excluded: it solves almost none).
- **Widest leads (measured):** at 33–99 parameters. On separable problems symbfitrs solves 100%
  of cases at the strict target within 25 ms, against at most 68% for any alternative. On
  structured problems it solves the same 74% as the best alternative but is at least 430× faster
  on those cases: its specialised starts often solve them in one evaluation.
- **Level:** small dense problems with 9–32 parameters (NIST, MGH, FitBenchmarking) against native
  MINPACK and GSL LM. Success is 92% against 94%, and MINPACK takes 0.77× symbfitrs' time
  (interval 0.51–1.16×). This is the closest race among the tested workloads.
- **Behind (pilot, one seed):** large dense problems from p = 100 to 1,000. A hand-vectorised
  L-BFGS reaches the same MSE 1.3× faster at p = 100 and about 39× faster at p = 1,000. At
  p = 1,000 symbfitrs' whole-process peak RSS is about 2.9× L-BFGS's. It beats SciPy LM on time
  but not on memory.
- **Not measured:** sparse problems, observation counts varied independently of p, batched or
  repeated-fit throughput against any alternative, every p > 99 apart from one pilot family, and
  memory for every row except large dense. These are the
  [highest-priority experiments](#research-backlog).
- **Absolute weakness inside an advantage:** structured problems with 9–32 parameters. symbfitrs
  wins the comparison but reaches the strict target within 25 ms on only 45% of cases: Stringer
  56%, impedance 50%, XPS 8% (XPS fits are scored to 1 s in the README and mostly need more than
  25 ms). Being ahead of the field is not the same as solving the class.

## Start here: where to contribute

Every **? unverified** cell below names the experiment that would measure it. Each experiment only
measures; none asks for solver code. Pick one, run it, and the map fills in:

| Experiment | What it settles | Cells it fills | Effort |
|---|---|---|---|
| [R3](#research-backlog) Observation-count scaling | Is symbfitrs still ahead when n reaches 10⁷? | The large-n row; separable and structured above n:p = 64 | S |
| [R5](#research-backlog) Capped-RAM runs | The real memory ceiling, with OOM kills recorded | The memory map for the small rows, and the RAM-budget table | S |
| [R2](#research-backlog) Memory attribution | Why symbfitrs needs 2.9× L-BFGS's memory at p = 1,000 | Explains a measured loss | S |
| [R7](#research-backlog) Small dense p 9–32 | Why symbfitrs only ties MINPACK there | Turns a parity into a lead, or explains it | S |
| [R8](#research-backlog) Reference types | Whether the structured wins are true recoveries | Splits the structured row (after PR #236) | S |
| [R1](#research-backlog) Large dense, multi-seed | Whether the loss to L-BFGS is structural | Separable and structured from p = 101 to 5,000; large dense from 1,001 to 5,000; large dense at n:p 4–64 | M |
| [R4](#research-backlog) Sparse fixtures | Whether a sparse class exists where symbfitrs could win | The sparse row | M |
| [R6](#research-backlog) Batched throughput | Compile-once/fit-many against process pools | The batched row | M |
| [R9](#research-backlog) New domains (#228) | Whether the wins hold outside today's suites | New cells in the existing rows | L |

S is under a day of runner time and scripting, M a few days, L a week or more. When an experiment
is done, add its results as a `[[source]]` and rebuild ([Updating the map](#updating-the-map)), then
open a PR. The map's evidence is `needs-owner`, so the owner reviews the new statuses.

## Runtime and success map

<img alt="Runtime and success at the strict target by problem structure and parameter count. Small dense: advantage at p 1–8, parity at 9–32, n/a above. Separable and structured: advantage at p 1–100, unverified above (R1). Large dense: disadvantage at p 33–1,000 in the one-seed pilot. Sparse (R4), large observation counts (R3) and batched throughput (R6) are unverified." src="competitive/runtime-map.svg">


Each cell compares symbfitrs with every fixed competitor measured there and shows the **least
favourable** result, so ▲ means "ahead of every alternative tested", not "ahead of the typical
one". Main view: each suite's strict target, success within a 25 ms cap, one thread, setup
excluded. The 25 ms cap is common to every suite. The README scores some suites to 100 ms or
1 s, and those later solves count as unsolved here, for symbfitrs and competitors alike.
Large-dense cells come from the pilot (MSE ≤ 1e-24, no cap).

Reading a cell: **— n/a** means the row does not apply at that size (small dense stops at 32
parameters, where large dense starts; sparse problems start at 33; large-n and batched rows cover
the small models they are about). **? unverified → R*n*** means nobody has measured it yet, and
names the [backlog experiment](#research-backlog) that would. A bare **? unverified** is a
gap no planned experiment reaches yet (p above 5,000, or large dense and sparse problems with
more than 64 observations per parameter).

<!-- generated:runtime-strict -->
| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>vs Ceres via pyceres | ● parity<br>vs MINPACK (Rust) | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>vs varpro crate | ▲ advantage<br>vs VarProPy | ▲ advantage<br>vs SciPy trf | ▲ advantage<br>vs SciPy trf | ▲ advantage<br>vs SciPy trf | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ● parity<br>vs Ceres via pyceres |
| Structured equations / specialised starts | ▲ advantage<br>vs iminuit Migrad | ▲ advantage<br>vs GSL LM (native) | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ● parity<br>vs Ceres via pyceres |
| Large dense nonlinear | — n/a | — n/a | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ● parity<br>vs Ceres via pyceres | ▼ disadvantage<br>vs Ceres via pyceres | ● parity<br>vs Ceres via pyceres |
| Sparse / local parameter dependencies | — n/a | — n/a | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy lm | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky |
| Large observation counts (n independent of p) | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy trf | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy lm | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->

<details><summary>Loose-target view</summary>

<!-- generated:runtime-loose -->
| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ▲ advantage<br>vs Ceres via pyceres | ● parity<br>vs MINPACK (Rust) | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ▲ advantage<br>vs varpro crate | ▲ advantage<br>vs GSL LM (native) | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs SciPy trf | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy trf | ● parity<br>vs Ceres via pyceres |
| Structured equations / specialised starts | ▲ advantage<br>vs iminuit Migrad | ▲ advantage<br>vs Ceres C++ autodiff, tight tol. | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ● parity<br>vs Ceres via pyceres |
| Large dense nonlinear | — n/a | — n/a | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ● parity<br>vs Ceres via pyceres | ▼ disadvantage<br>vs Ceres via pyceres | ● parity<br>vs Ceres via pyceres |
| Sparse / local parameter dependencies | — n/a | — n/a | ● parity<br>vs Ceres via pyceres | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky |
| Large observation counts (n independent of p) | ▲ advantage<br>vs Ceres via pyceres | ◆ mixed<br>vs PyTorch Adam | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs Ceres via pyceres | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->
</details>

<details><summary>Observations per parameter (n:p), strict target</summary>

<!-- generated:runtime-np -->
| Problem / workload | n:p ≤ 4 | n:p 4–16 | n:p 16–64 | n:p > 64 |
|---|---|---|---|---|
| Small dense nonlinear curve fitting | ● parity<br>vs GSL LM (native) | ▲ advantage<br>vs Ceres C++ autodiff, tight tol. | ▲ advantage<br>vs varpro crate | ▲ advantage<br>vs MINPACK (Rust) |
| Linear and separable nonlinear | ▲ advantage<br>vs SciPy trf | ▲ advantage<br>vs varpro crate | ▲ advantage<br>vs varpro crate | ▲ advantage<br>vs SARAH (NumPy) |
| Structured equations / specialised starts | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs varpro crate | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs GSL LM (native) |
| Large dense nonlinear | ◆ mixed<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres |
| Sparse / local parameter dependencies | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ● parity<br>vs SciPy trf with LSMR and Jacobian sparsity |
| Large observation counts (n independent of p) | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs SciPy lm |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs SciPy lm | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres |
<!-- /generated -->
</details>

### Evidence behind each measured cell

The least favourable competitor for each cell, at the strict target. Success counts all cases
the competitor can express (supported cases). Unsolved cases and cases with no competitor record
(a watchdog kill; `missing_share` in the register, at most 11%) count as failures. Δ is
symbfitrs minus the competitor, in percentage points. The time ratio is the competitor's time
over symbfitrs' (above 1 means symbfitrs is faster), as a geometric mean over the cases both
solve. Intervals are 95% bootstraps over problems. The register has every competitor, both
targets, unconditional success, unsupported and missing shares, and the caveats.

<!-- generated:evidence -->
| Row | p | Least favourable competitor | Status | Problems / cases | Success, symbfitrs vs competitor (supported) | Δ points [95% CI] | Time ratio [95% CI] | Source |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | 1–8 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 18 / 18 | 100% vs 100% | +0.0 [+0.0, +0.0] | 9.11× [8.50, 9.59] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Small dense nonlinear curve fitting | 9–32 | MINPACK (Rust) (native, exact derivatives) | ● parity (measured) | 18 / 49 | 92% vs 94% | -2.0 [-6.4, +0.0] | 0.77× [0.51, 1.16] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Linear and separable nonlinear | 1–8 | varpro crate (native, exact derivatives) | ▲ advantage (measured) | 40 / 80 | 95% vs 94% | +1.2 [+0.0, +3.8] | 35.92× [16.14, 82.80] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Linear and separable nonlinear | 9–32 | VarProPy (Python, finite differences) | ▲ advantage (measured) | 20 / 40 | 100% vs 100% | +0.0 [+0.0, +0.0] | 301.84× [283.70, 325.18] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Linear and separable nonlinear | 33–100 | SciPy trf (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 36 / 36 | 100% vs 100% | +0.0 [+0.0, +0.0] | 10.35× [9.58, 11.18] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Linear and separable nonlinear | 101–250 | SciPy trf (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 15 / 15 | 100% vs 93% | +6.7 [+0.0, +20.0] | 12.30× [7.32, 22.54] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Linear and separable nonlinear | 251–500 | SciPy trf (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 15 / 15 | 100% vs 80% | +20.0 [+0.0, +40.0] | 4.20× [3.45, 5.02] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Linear and separable nonlinear | 501–1,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 5 / 5 | 100% vs 0% | +100.0 [+100.0, +100.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Linear and separable nonlinear | 1,001–5,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 5 / 5 | 100% vs 0% | +100.0 [+100.0, +100.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Linear and separable nonlinear | >5,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ● parity (measured) | 3 / 3 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Structured equations / specialised starts | 1–8 | iminuit Migrad (Python, finite differences) | ▲ advantage (measured) | 338 / 626 | 92% vs 89% | +3.2 [+0.3, +6.1] | 48.30× [44.66, 51.96] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Structured equations / specialised starts | 9–32 | GSL LM (native) (native, exact derivatives) | ▲ advantage (measured) | 556 / 662 | 45% vs 38% | +6.6 [+3.2, +10.3] | 3.12× [2.38, 4.10] | [sweep-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50069634218) |
| Structured equations / specialised starts | 33–100 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 36 / 36 | 100% vs 100% | +0.0 [+0.0, +0.0] | 5.38× [5.23, 5.54] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Structured equations / specialised starts | 101–250 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 5.05× [4.95, 5.15] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Structured equations / specialised starts | 251–500 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 15 / 15 | 100% vs 100% | +0.0 [+0.0, +0.0] | 4.32× [4.05, 4.59] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Structured equations / specialised starts | 501–1,000 | SARAH (NumPy) (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 5 / 5 | 100% vs 0% | +100.0 [+100.0, +100.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Structured equations / specialised starts | 1,001–5,000 | SARAH (NumPy) (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 5 / 5 | 100% vs 0% | +100.0 [+100.0, +100.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Structured equations / specialised starts | >5,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ● parity (measured) | 3 / 3 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Large dense nonlinear | 33–100 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 72 / 72 | 100% vs 100% | +0.0 [+0.0, +0.0] | 5.33× [5.04, 5.64] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Large dense nonlinear | 33–100 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.77× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 101–250 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 2.41× [2.28, 2.54] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Large dense nonlinear | 101–250 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.17× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 251–500 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.48× [1.41, 1.56] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Large dense nonlinear | 251–500 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.07× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 501–1,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ● parity (measured) | 10 / 10 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.16× [1.12, 1.22] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Large dense nonlinear | 501–1,000 | SciPy L-BFGS-B (Python, analytic derivatives hand-written for this equation) | ▼ disadvantage (pilot) | 1 / 1 | – | – [–, –] | 0.03× [–, –] | [pilot-0.3.4](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) |
| Large dense nonlinear | 1,001–5,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ▼ disadvantage (measured) | 10 / 10 | 50% vs 100% | -50.0 [-80.0, -20.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Large dense nonlinear | >5,000 | Ceres via pyceres (Python, derivatives from the compiled symbfitrs model) | ● parity (measured) | 6 / 6 | 0% vs 0% | +0.0 [+0.0, +0.0] | –× [–, –] | [r1-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Sparse / local parameter dependencies | 33–100 | SciPy lm (Python, exact analytic derivatives) | ▲ advantage (measured) | 60 / 60 | 100% vs 100% | +0.0 [+0.0, +0.0] | 1.79× [1.54, 2.05] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 101–250 | SciPy lm (Python, exact analytic derivatives) | ▲ advantage (measured) | 30 / 30 | 100% vs 100% | +0.0 [+0.0, +0.0] | 2.32× [1.86, 2.85] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 251–500 | SciPy trf with LSMR and Jacobian sparsity (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 12 / 12 | 100% vs 100% | +0.0 [+0.0, +0.0] | 0.01× [0.01, 0.03] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 501–1,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 36 / 36 | 86% vs 92% | -5.6 [-19.4, +8.3] | 0.08× [0.06, 0.11] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | 1,001–5,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 33 / 33 | 27% vs 94% | -66.7 [-81.8, -51.5] | –× [–, –] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Sparse / local parameter dependencies | >5,000 | Ceres via pyceres, sparse normal Cholesky (Python, exact analytic derivatives) | ▼ disadvantage (measured) | 15 / 15 | 0% vs 80% | -80.0 [-100.0, -60.0] | –× [–, –] | [r4-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50340086534) |
| Large observation counts (n independent of p) | 1–8 | SciPy lm (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 48 / 48 | 100% vs 100% | +0.0 [+0.0, +0.0] | 4.71× [4.16, 5.32] | [r3-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50306157865) |
| Large observation counts (n independent of p) | 9–32 | SciPy trf (Python, derivatives from the compiled symbfitrs model) | ▲ advantage (measured) | 48 / 48 | 88% vs 83% | +4.2 [+0.0, +10.4] | 9.40× [8.01, 11.60] | [r3-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50306157865) |
| Repeated fits / symbolic regression / batched throughput | 1–8 | SciPy lm (Python, finite differences) | ▲ advantage (measured) | 250 / 500 | 97% vs 88% | +8.6 [+6.2, +11.0] | 10.38× [9.56, 11.25] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Repeated fits / symbolic regression / batched throughput | 9–32 | SciPy lm (Python, finite differences) | ▲ advantage (measured) | 30 / 60 | 100% vs 95% | +5.0 [+0.0, +11.7] | 30.40× [25.54, 35.71] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
| Repeated fits / symbolic regression / batched throughput | 33–100 | SciPy lm (Python, finite differences) | ▲ advantage (measured) | 60 / 120 | 100% vs 65% | +35.0 [+24.2, +45.8] | 19.21× [15.45, 23.83] | [r6-0.4.0](https://github.com/wd7512/symbfitrs/actions/runs/50288391051) |
<!-- /generated -->

## Memory map

Peak RSS is a separate dimension, not folded into runtime. Every number is whole-process peak
RSS measured by `/usr/bin/time` around one fresh process. It includes the interpreter, imports,
data and compiled model, not just the solver's own allocation. The ratio band is the same
1.2× as for time.


<!-- generated:memory -->
| Problem / workload | 1–8 | 9–32 | 33–100 | 101–250 | 251–500 | 501–1,000 | 1,001–5,000 | >5,000 |
|---|---|---|---|---|---|---|---|---|
| Small dense nonlinear curve fitting | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Linear and separable nonlinear | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ? unverified |
| Structured equations / specialised starts | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ● parity<br>vs SARAH (NumPy) | ▼ disadvantage<br>vs SARAH (NumPy) | ? unverified |
| Large dense nonlinear | — n/a | — n/a | ● parity<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ▲ advantage<br>vs SARAH (NumPy) | ? unverified |
| Sparse / local parameter dependencies | — n/a | — n/a | ● parity<br>vs Ceres via pyceres | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs Ceres via pyceres, sparse normal Cholesky | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity | ▼ disadvantage<br>vs SciPy trf with LSMR and Jacobian sparsity |
| Large observation counts (n independent of p) | ▼ disadvantage<br>vs SARAH (NumPy) | ▼ disadvantage<br>vs SARAH (NumPy) | — n/a | — n/a | — n/a | — n/a | — n/a | — n/a |
| Repeated fits / symbolic regression / batched throughput | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | ▲ advantage<br>vs Ceres via pyceres | — n/a | — n/a | — n/a | — n/a | — n/a |
<!-- /generated -->

### Speed and memory together

At matched accuracy (MSE ≤ 1e-24, same start). A solver is Pareto-optimal when no other solver
is both at least as fast and at least as small; otherwise the table names the solvers that dominate
it. symbfitrs is dominated by L-BFGS-B at every tested size.

<!-- generated:pareto -->
| p | Solver | Time to MSE ≤ 1e-24 | Peak RSS | Pareto-optimal |
|---|---|---|---|---|
| 100 | L-BFGS-B | 0.00351 s | 83 MiB | yes |
| 100 | symbfitrs | 0.00453 s | 86 MiB | no (L-BFGS-B) |
| 100 | SciPy lm | 0.00994 s | 82 MiB | yes |
| 100 | SARAH | 0.277 s | 82 MiB | yes |
| 250 | L-BFGS-B | 0.0103 s | 84 MiB | yes |
| 250 | symbfitrs | 0.0613 s | 96 MiB | no (L-BFGS-B) |
| 250 | SciPy lm | 0.131 s | 90 MiB | no (L-BFGS-B) |
| 250 | SARAH | 0.411 s | 83 MiB | yes |
| 500 | L-BFGS-B | 0.0445 s | 90 MiB | yes |
| 500 | symbfitrs | 0.677 s | 143 MiB | no (L-BFGS-B) |
| 500 | SARAH | 0.953 s | 89 MiB | yes |
| 500 | SciPy lm | 1.01 s | 119 MiB | no (L-BFGS-B, SARAH) |
| 1,000 | L-BFGS-B | 0.151 s | 113 MiB | yes |
| 1,000 | SARAH | 1.72 s | 113 MiB | yes |
| 1,000 | symbfitrs | 5.83 s | 326 MiB | no (L-BFGS-B, SARAH) |
| 1,000 | SciPy lm | 8.42 s | 233 MiB | no (L-BFGS-B, SARAH) |
<!-- /generated -->


### RAM-budget feasibility

The largest tested p each solver reached at the matched target, given each whole-process peak RSS
budget. These are **inferred from uncapped peaks**. No run was killed or capped, so no OOM was
observed. The capped rerun in the backlog (R5) replaces this table.

<!-- generated:ram-budget -->
| RAM budget | symbfitrs | SARAH (NumPy) | SciPy L-BFGS-B | SciPy lm |
|---|---|---|---|---|
| 128 MiB | p = 250 | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 500 |
| 256 MiB | p = 500 | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 512 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 1,024 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 2,048 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 4,096 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
| 8,192 MiB | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) | p = 1,000 (largest tested) |
<!-- /generated -->

The seed run also measured peak RSS with each solver's own stopping rule
([run 49695530063](https://github.com/wd7512/symbfitrs/actions/runs/49695530063), logs in
`competitive/evidence/pilot-0.3.4/runtime-rss.txt`, on an Intel Xeon 6973P-C VM). It gave the
same picture: 327 MiB for symbfitrs at p = 1,000 against 114 MiB for L-BFGS and 113 MiB for SARAH.

## What the statuses mean

| Status | Rule (proposed, `[policy]` in `taxonomy.toml`) |
|---|---|
| ▲ advantage | Success is ≥ 5 points higher with a 95% interval above 0, or success is undecided (the difference is under 5 points or its interval spans 0) and the time ratio is ≥ 1.2× with its interval above 1. No metric favours the competitor. |
| ▼ disadvantage | The mirror image of advantage. |
| ◆ mixed | One metric favours symbfitrs and the other favours the competitor, for example more solves but slower. |
| ● parity | Neither success nor time separates the two, with at least 10 cases both solved so time could have; or neither solver reaches the target within the cap. |
| ✕ unsupported | The competitor cannot express at least 50% of the cases (VarPro packages need a separable form; PyTorch cannot take some expressions). This is recorded separately from failing. |
| ? unverified | Fewer than 3 problems, no evidence, or success undecided while both solve fewer than 10 common cases (too few to time). |

- **Grades:** *measured* cells meet the rules above. *Pilot* cells are one seed of one family, so
  the status comes from the point estimate with no interval. Treat them as a hypothesis with a
  number attached, not a result.
- **Fixed competitor list:** one setting per library, fixed before any cell was computed (the
  README chart's best settings plus the native crates), so the least-favourable rule cannot be
  gamed by searching variants.
- **Comparing like with like:**
  - The Python sweep baselines use finite-difference Jacobians (PyTorch Adam uses autograd), so
    their time ratios include Python and Jacobian overhead. The pilot's baselines (SciPy LM
    included) use analytic derivatives hand-written for that one equation. The native rows (Ceres C++, MINPACK, GSL, varpro) are the fair
    algorithmic comparison.
  - Time is time to a common target, never final runtime alone.
  - References follow each suite's type (certified, known zero, or best found; see #235 /
    PR #236).
- **Not the gate:** this map does not replace the calibrated STC/LTC regression gate and is not
  read by it.

## Edge cases and coverage

Each entry says what covers it today. Full audit:
[`plans/BENCHMARK_GAPS.md`](plans/BENCHMARK_GAPS.md).

| Edge case | Covered by | Competitive status |
|---|---|---|
| Rank deficiency, ill-conditioning, near-collinear parameters | MGH singular problems, NIST Lanczos/Bennett5, gate rank reproducers (p ≤ 12) | Inside the small dense row only; not separated out |
| n < p, n ≈ p | MGH (m = p for 14 problems); nothing at scale | Gap |
| Noisy vs noise-free | Empirical suites are noisy; synthetic suites are noise-free with a zero reference | Not separated; no SNR sweep |
| Near, far and adversarial starts | Synthetic near/far, NIST start1/start2, MGH x0/10x0/100x0 | Pooled into each row; a per-start view is a backlog item |
| Local minima, permutation symmetry, identifiability | Mixtures (permutable), Stringer | Loss-based success only; parameter recovery needs #236 |
| Non-finite evaluations, saturation | Soil retention, E. coli growth, tanh families | Pooled |
| Weighted residuals | Impedance and soil retention fit weighted residuals; FitBenchmarking has error columns but runs without them | Pooled, not separated |
| Bounds, transforms; linear blocks whose bounds disable VarPro | None in the benchmark | Gap |
| Dense vs sparse Jacobians | Dense only | Gap (R4) |
| Expression depth and size | Shallow (depth ~2–3) | Gap |
| Large n independent of p | m ≤ 1,712 in the sweep and m = 4p in the pilot | Gap (R3) |
| Memory pressure, deadline overruns at large p | Pilot; 0.4.0 scale diagnostic (exp mixture at p ≥ 512 hits its deadline) | Pilot only |
| Compile cost vs steady-state fit | Excluded from every timing; recorded in the pilot and the scale diagnostic | Not compared (R6) |
| Single vs many workers, SMT | symbfitrs only (`benchmarks-parallel.md`) | No competitor measured (R6) |
| Equal loss vs equal parameter recovery; precision floor | Success is loss-based; the pilot reports parameter error | Recovery view waits on #236 |
| Failure vs unsupported vs missing record | Split in the register (`unsupported_share`, `missing_share`) | Done |

## Research backlog

Ranked by practical impact, size of the measured gap, how plausible a structural advantage is,
cost, and confidence in the current evidence. **Measure first. Nothing here asks for solver
code,** and each item must leave small-fit STC/LTC no slower. Effort: S is under a day of
runner time and scripting, M a few days, L a week or more.

| # | Question (falsifiable hypothesis) | Baseline | Minimum decisive experiment | Success criterion | Effort | Links |
|---|---|---|---|---|---|---|
| R1 | Is the large-dense loss to L-BFGS structural? H: at p ≥ 250, L-BFGS-B reaches MSE ≤ 1e-12 at least 5× faster than symbfitrs on at least 3 of 4 dense families, seeds pooled. | SciPy L-BFGS-B, SciPy LM/TRF, Ceres dense LM, SARAH | 4 dense families (tanh/sin, exp mixture, rational, coupled tanh) × p ∈ {50, 100, 250, 500, 1,000, 2,000} × 5 seeds, n = 4p, plus n = 16p and 64p up to p = 500 for the n:p view. Gradients come from the **same symbolic expression** (no hand-vectorised advantage). Compile time recorded separately. | Confirmed if the 5× gap holds with intervals excluding 1 on ≥ 3 families. If refuted, mark the pilot cells obsolete. | M | The 0.3.4 pilot; #228 |
| R2 | Where do the ~213 MiB that symbfitrs uses beyond L-BFGS at p = 1,000 go? H: more than half of symbfitrs' incremental peak is dense m×p copies (Jacobian, VarPro basis, J′J) beyond the theoretical ~38 MiB. | Theoretical workspace: m·p·8 B (≈ 32 MB) + p²·8 B | Allocation profile (heaptrack or RSS sampling) of the pilot fit at p = 500 and 1,000, attributing peak bytes to call sites | A named list of buffers that explains ≥ 80% of the incremental peak. Then a follow-up issue with a measured target. | S | Memory map |
| R3 | Does time scale linearly in n at fixed p? H: for p ∈ {4, 32}, symbfitrs' time to target grows ≤ 1.2× per doubling of n up to n = 10⁷, and its RSS stays within 2× of the data footprint. | SciPy LM/TRF, Ceres, L-BFGS, mini-batch Adam/SARAH | 2 families (an exp mixture, which is separable, and coupled tanh) × n ∈ 10²…10⁷ (×10) × 3 seeds, at matched targets, with time and peak RSS | The large-n row gets measured statuses for p ≤ 32 | S | n:p view |
| R4 | Is there a sparse/local-dependency class where symbolic sparsity wins? H: on block-structured problems (K independent local peaks, p = 50–5,000), Ceres sparse Cholesky beats symbfitrs' dense path by ≥ 10× from p ≥ 500. | Ceres SPARSE_NORMAL_CHOLESKY, SciPy TRF + `jac_sparsity`/LSMR | A sparse fixture generator (local peaks, piecewise spline coefficients), n:p from 2 to 64, 3 seeds, at matched targets, with time and peak RSS | Sparse row measured. A ≥ 10× gap justifies designing a symbolic-sparsity route; otherwise it is a recorded non-goal. | M | BENCHMARK_GAPS §2.2 |
| R5 | What is the real RAM ceiling? H: under a 256 MiB cgroup cap symbfitrs solves p ≤ 500 dense problems, while L-BFGS solves p = 1,000 (the largest tested). | As R1 | R1's grid under `systemd-run -p MemoryMax=` at each budget, plus one fresh-process peak-RSS run per sweep suite (small rows), recording OOM kill, cap exceeded, timeout and unsupported separately | RAM-budget table regenerated from capped runs; memory cells for the small rows measured | S | RAM-budget table |
| R6 | Does compile-once/fit-many beat alternatives end to end? H: on the 1,123-fit queue, symbfitrs' Pool clears the queue ≥ 5× faster than Ceres or SciPy in a process pool of equal size, compile and setup included. | Ceres (C++ and pyceres) and SciPy in a `multiprocessing` pool; PySR's internal optimiser for symbolic-regression candidate ranking | The existing throughput job with competitors added, timing compile and setup both amortised and unamortised, and peak RSS, 1–5 workers | The batched row is measured. Fitter claims are kept apart from end-to-end symbolic-regression claims. | M | #278, #274 |
| R7 | Why is p 9–32 small dense only level with MINPACK? H: MINPACK's 0.77× time ratio comes from a few problems with many cheap iterations, where symbfitrs' per-step overhead dominates. | MINPACK (Rust), GSL LM (native) | Per-problem time ratios from the existing sweep, then a trace of the slowest 3 problems | A named mechanism and a gate-sized speed PR, or a documented reason for the parity | S | Gate |
| R8 | Are the structured-row wins real recoveries or best-found artefacts? H: under known-parameter references, the structured 9–32 strict success (45%) rises above 70% and the status holds. | Same competitors | Rerun the structured row with the reference types of PR #236 | The structured row is split by reference type | S (after #236) | #235, #236 |
| R9 | Do the wins survive outside today's suites? H: on #228's new domains, symbfitrs keeps ▲ at p ≤ 32. | Same competitors | The next release sweep with #228's suites | Each new suite is a cell entry with its own status | L | #228, #157 |

### Non-goals (revisit when the evidence changes)

- **GPU and device-memory competition.** The library is a CPU fitter. Host RSS is never compared
  with VRAM.
- **End-to-end symbolic regression search.** PySR and SAGE-Fit are compared as fitters only.
- **Optimising large or sparse cases at the expense of small-fit STC/LTC.** R1–R5 measure first;
  any route they motivate must pass the gate like everything else.
- **Claiming a class from one dataset.** A row is a sample of a class, never the class.

## Updating the map

1. After a release chart sweep (`benchmark-charts.yml`), download its `benchmark-charts`
   artifact.
2. Extract the cases:
   `uv run python -m bench.competitive extract <artifact>/results docs/competitive/evidence/sweep-<version>/cases.csv.gz`.
3. Copy `docs/benchmark-manifest.json` beside the cases.
4. Add a `[[source]]` entry in `taxonomy.toml`. Retire the source it replaces by removing its entry
   and keeping its files, so links to old evidence still resolve.
5. Run `uv run python -m bench.competitive build`. It rewrites `register.csv`, `runtime-map.svg` and
   the generated blocks of this page. `build --check` fails when any of them is stale, and a unit
   test runs it.
6. Review every status that changed against the raw records before merging. A status change is a
   claim change and needs the owner. Mark incomparable evidence (a different target, harness or
   reference type) in its source's `caveat` rather than mixing it in.

Hand-written text outside the generated blocks, including the two-minute summary, must be
checked against the regenerated numbers in the same PR.

## Sources

- **sweep-0.4.0:** `benchmark-charts` [run 50069634218](https://github.com/wd7512/symbfitrs/actions/runs/50069634218),
  symbfitrs 0.4.0 from PyPI, 2026-12-17, AMD EPYC 9V45 (2 cores, 4 threads), pinned to one CPU.
  Library versions are in [`evidence/sweep-0.4.0/manifest.json`](competitive/evidence/sweep-0.4.0/manifest.json).
  Nine of the ten configured suites have records (corporate investment produced none), and each
  measured cell has 29–662 cases. The case-level extract is in
  [`evidence/sweep-0.4.0/cases.csv.gz`](competitive/evidence/sweep-0.4.0/cases.csv.gz).
  The p = 128–999 scale diagnostic (symbfitrs only) is in `scale-diagnostic.jsonl`.
- **pilot-0.3.4:** large-scale pilot, symbfitrs 0.3.4 from PyPI, 2026-12-16, Intel Xeon 6975P-C
  (the runtime/RSS run was on a 6973P-C),
  one seed, y = tanh(Aθ) + 0.1 sin(Aθ), n = 4p, FP64, all solvers from θ = 0.
  [Matched-MSE run 49696389670](https://github.com/wd7512/symbfitrs/actions/runs/49696389670) and
  [runtime/RSS run 49695530063](https://github.com/wd7512/symbfitrs/actions/runs/49695530063).
  The experiment's branch has been deleted, so its script, workflow, logs and CPU topology are kept
  in [`evidence/pilot-0.3.4/`](competitive/evidence/pilot-0.3.4/). symbfitrs' hit times are shifted
  up by the unobserved setup and tail (at most 0.76 s at p = 1,000), which favours the baselines.
