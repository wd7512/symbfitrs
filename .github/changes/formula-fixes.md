Fit parameters inside `wrap`, `step` and `sign` as nonlinear; they were solved as linear, giving wrong answers reported as `converged`.
Fit models whose `sqrt` argument is zero at a data point, such as `a*sqrt(b*x)` at `x = 0`, instead of failing with a non-finite Jacobian.
Reject expressions nested more than 500 levels deep with a `ValueError`, and compile very long sums and products; both could crash the process.
