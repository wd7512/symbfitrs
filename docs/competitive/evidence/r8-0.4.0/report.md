# R8 by reference type (sweep-300-0.4.0, strict target)

| Structured row, reference type | Objective | p bin | Status | Deciding competitor | Problems / cases | Success | Time ratio |
|---|---|---|---|---|---|---|---|
| Best found (measured data) | fixed | 1–8 | advantage | MINPACK (Rust) | 8 / 16 | 100% vs 100% | 2.85× [2.41, 3.24] |
| Best found (measured data) | fixed | 9–32 | unverified | Ceres C++ autodiff, tight tol. | 4 / 8 | 100% vs 100% | – |
| Best found (measured data) | competitive | 1–8 | advantage | MINPACK (Rust) | 210 / 370 | 89% vs 88% | 2.27× [2.16, 2.39] |
| Best found (measured data) | competitive | 9–32 | advantage | MINPACK (Rust) | 542 / 634 | 32% vs 16% | 2.47× [2.01, 2.99] |
| Best found (measured data) | competitive | 33–100 | parity | Ceres C++ autodiff, tight tol. | 7 / 14 | 0% vs 0% | – |
| Known zero (synthetic coupled tanh and shapes) | recovery | 1–8 | advantage | Ceres C++ autodiff, tight tol. | 120 / 240 | 100% vs 88% | 5.29× [5.00, 5.60] |
| Known zero (synthetic coupled tanh and shapes) | recovery | 9–32 | advantage | GSL LM (native) | 10 / 20 | 100% vs 100% | 5.01× [4.74, 5.32] |
| Known zero (synthetic coupled tanh and shapes) | recovery | 33–100 | advantage | MINPACK (Rust) | 20 / 40 | 100% vs 25% | 6.34× [5.97, 6.80] |
