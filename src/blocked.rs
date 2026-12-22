//! Kernels for large variable-projection fits (64 linear terms or more).

use nalgebra::linalg::Cholesky;
use nalgebra::{DMatrix, DVector, Dyn};

use crate::constants::{COMPRESS_RTOL, LARGE_COLUMNS, NORMAL_PIVOT_RATIO, RANK_RTOL};
use crate::linalg::{checked_cholesky, factor_with};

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

/// The projection of a large fit, both forms built from `gemm` products.
pub(crate) enum Large {
    /// The normal equations, as for small fits.
    Normal(Cholesky<f64, Dyn>),
    /// The explicit basis of a numerically low-rank Φ.
    LowRank(DMatrix<f64>),
}

impl Large {
    /// J = D − P D, with P the projector onto range(Φ).
    pub(crate) fn project(&self, phi: &DMatrix<f64>, d: &DMatrix<f64>, j: &mut DMatrix<f64>) {
        j.copy_from(d);
        match self {
            Large::Normal(chol) => j.gemm(-1.0, phi, &chol.solve(&tr_mul(phi, d)), 1.0),
            Large::LowRank(u) => j.gemm(-1.0, u, &tr_mul(u, d), 1.0),
        }
    }
}

/// Least squares for a tall Φ with many columns, or `None` to leave it to the SVD.
pub(crate) fn fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<(DVector<f64>, Large)> {
    if a.nrows() <= a.ncols() || !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return None;
    }
    normal_fit(a, b).or_else(|| low_rank_fit(a, b))
}

fn normal_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<(DVector<f64>, Large)> {
    // Pivots of a leading block are pivots of the whole, so an ill-conditioned matrix is
    // rejected without forming all of AᵀA.
    let lead = a.columns(0, LARGE_COLUMNS / 2).into_owned();
    checked_cholesky(tr_mul(&lead, &lead), NORMAL_PIVOT_RATIO)?;
    let chol = checked_cholesky(tr_mul(a, a), NORMAL_PIVOT_RATIO)?;
    let g = a.tr_mul(b);
    let mut x = chol.solve(&g);
    // One refinement step against the original (unsquared) system.
    x += chol.solve(&(g - a.tr_mul(&(a * &x))));
    x.iter()
        .all(|v| v.is_finite())
        .then_some((x, Large::Normal(chol)))
}

/// The same truncated, minimum-norm solution as the SVD of `a`, found through its numerical
/// rank: exponential mixtures have hundreds of columns and a rank near ten.
fn low_rank_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<(DVector<f64>, Large)> {
    let (m, n) = a.shape();
    let largest = a.column_iter().map(|c| c.norm()).fold(0.0, f64::max);
    let cut = largest * COMPRESS_RTOL;
    let (q, small) = compress(a, cut, n / 4)?;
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
    Some((lq.q() * z, Large::LowRank(u)))
}
