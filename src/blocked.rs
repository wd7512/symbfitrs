//! Kernels for large variable-projection fits (64 linear terms or more).

use nalgebra::{DMatrix, DVector};

use crate::constants::{COMPRESS_RTOL, LARGE_COLUMNS, RANK_RTOL};
use crate::linalg::factor_with;

/// Pivots after which `compress` expects the remainder to have shrunk.
const PROBE: usize = 8;

/// Aᵀ B through `gemm`, which is cache-blocked, unlike nalgebra's `tr_mul`.
pub(crate) fn tr_mul(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    a.transpose() * b
}

/// Column-pivoted Gram–Schmidt up to the numerical rank: A ≈ Q B, with Q orthonormal and
/// every column of A − Q B no longer than `tol`. `None` if that needs more than `cap`
/// columns. Costs O(m n r), where a full factorisation costs O(m n²).
pub(crate) fn compress(
    a: &DMatrix<f64>,
    tol: f64,
    cap: usize,
) -> Option<(DMatrix<f64>, DMatrix<f64>)> {
    let (m, n) = a.shape();
    let mut rest = a.clone();
    let mut q = DMatrix::zeros(m, cap);
    let mut b = DMatrix::zeros(cap, n);
    let mut first = 0.0;
    for rank in 0..=cap {
        let (mut pivot, mut norm) = (0, 0.0);
        for (j, column) in rest.column_iter().enumerate() {
            let length = column.norm();
            if length > norm {
                (pivot, norm) = (j, length);
            }
        }
        if norm <= tol {
            return Some((
                q.columns(0, rank).into_owned(),
                b.rows(0, rank).into_owned(),
            ));
        }
        if rank == 0 {
            first = norm;
        }
        // Low-rank columns decay fast. Stop early on a matrix that does not.
        if rank == cap || (rank == PROBE && norm > 1e-2 * first) {
            break;
        }
        let mut u = rest.column(pivot) / norm;
        // Orthogonalise again: the pivot column may be mostly cancellation.
        let again = q.columns(0, rank).tr_mul(&u);
        u.gemv(-1.0, &q.columns(0, rank), &again, 1.0);
        u.unscale_mut(u.norm());
        let row = rest.tr_mul(&u);
        rest.ger(-1.0, &u, &row, 1.0);
        q.set_column(rank, &u);
        b.row_mut(rank).tr_copy_from(&row);
    }
    None
}

/// The same truncated, minimum-norm solution as the SVD of `a`, found through its numerical
/// rank: exponential mixtures have hundreds of columns and a rank near ten.
pub(crate) fn low_rank_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
) -> Option<(DVector<f64>, DMatrix<f64>)> {
    let (m, n) = a.shape();
    if n < LARGE_COLUMNS || m <= n || !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let largest = a.column_iter().map(|c| c.norm()).fold(0.0, f64::max);
    let cut = largest * COMPRESS_RTOL;
    let (q, small) = blocked::compress(a, cut, n / 4)?;
    if q.ncols() == 0 {
        return None;
    }
    // LQ of the wide factor, so that the SVD is only r × r.
    let lq = small.transpose().qr();
    let mut fac = factor_with(&lq.r().transpose(), &q.tr_mul(b), true, false)?;
    fac.tol = fac.smax * m as f64 * RANK_RTOL;
    let mut z = DVector::zeros(q.ncols());
    fac.solve_with_g(&mut z);
    let keep: Vec<_> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
    let u = q * fac.u()?.select_columns(&keep);
    Some((lq.q() * z, u))
}
