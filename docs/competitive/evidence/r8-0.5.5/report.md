# R8 by reference type (sweep-055, strict target)

| Structured row, reference type | Objective | p bin | Status | Deciding competitor | Problems / cases | Success | Time ratio |
|---|---|---|---|---|---|---|---|
| Best found (measured data) | fixed | 1–8 | advantage | MINPACK (Rust) | 8 / 16 | 100% vs 100% | 2.36× [1.86, 3.03] |
| Best found (measured data) | fixed | 9–32 | unverified | Ceres C++ autodiff, Cholesky | 4 / 8 | 100% vs 100% | – |
| Best found (measured data) | competitive | 1–8 | advantage | MINPACK (Rust) | 210 / 370 | 88% vs 86% | 3.52× [3.33, 3.72] |
| Best found (measured data) | competitive | 9–32 | advantage | MINPACK (Rust) | 542 / 634 | 33% vs 5% | 3.98× [3.49, 4.50] |
| Best found (measured data) | competitive | 33–100 | unsolved | Ceres C++ autodiff, Cholesky | 7 / 14 | 0% vs 0% | – |
| Known zero (synthetic coupled tanh and shapes) | recovery | 1–8 | advantage | Ceres C++ autodiff, Cholesky | 120 / 240 | 100% vs 88% | 5.48× [5.21, 5.77] |
| Known zero (synthetic coupled tanh and shapes) | recovery | 9–32 | advantage | GSL LM (native) | 10 / 20 | 100% vs 100% | 6.81× [6.62, 6.98] |
| Known zero (synthetic coupled tanh and shapes) | recovery | 33–100 | advantage | MINPACK (Rust) | 20 / 40 | 100% vs 25% | 10.03× [9.49, 10.61] |
