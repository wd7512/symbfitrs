Breaking change: `FitResult.success` in Python is now true only for `converged` with a finite loss, as in SciPy. A `stalled` fit used to count; its `status`, `params` and `loss` are unchanged.
