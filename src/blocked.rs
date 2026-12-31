//! Kernels for large variable-projection fits (64 linear terms or more).

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

use crate::constants::{COMPRESS_RTOL, GEMM_ROWS, LARGE_COLUMNS, NORMAL_PIVOT_RATIO, RANK_RTOL};
use crate::linalg::{checked_cholesky, factor_with};
use crate::tracker::Tracker;

/// Pivots after which `compress` expects the remainder to have shrunk.
const PROBE: usize = 8;

/// Columns from which the blocked Cholesky pays, the diagonal blocks it leaves to nalgebra,
/// and the width of the strips it updates.
pub(crate) const CHOLESKY_COLUMNS: usize = 192;
const BLOCK: usize = 32;
const STRIP: usize = 128;

/// A low estimate of the m n² per second that an SVD of an m × n matrix gets through.
const SVD_RATE: f64 = 1e9;
/// Below this many columns the estimate is several times too high, so the SVD is just run.
const RUSH_COLUMNS: usize = 512;

/// Aᵀ B. `gemm` is cache-blocked, unlike nalgebra's `tr_mul`, but needs Aᵀ copied out, which
/// only pays with many columns in B.
fn tr_mul(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    if b.ncols() < PROBE {
        a.tr_mul(b)
    } else {
        crate::room::require(a.len());
        a.transpose() * b
    }
}

/// AᵀA, kept out of line so that small fits keep their code. Each strip of columns is
/// multiplied only down to its own diagonal block, and the rest mirrored. Below
/// [`LARGE_COLUMNS`] the rows go in blocks, so that the copy of Aᵀ stays small.
#[cold]
#[inline(never)]
pub(crate) fn gram(a: &DMatrix<f64>) -> DMatrix<f64> {
    let (m, n) = a.shape();
    let rows = if n < LARGE_COLUMNS { GEMM_ROWS } else { m };
    let width = if n < 384 { 32 } else { 64 };
    let mut g = DMatrix::zeros(n, n);
    for top in (0..m).step_by(rows) {
        let block = a.rows(top, rows.min(m - top));
        crate::room::require(block.len());
        let t = block.transpose();
        let beta = if top == 0 { 0.0 } else { 1.0 };
        // `gemm` sums in another order under 6 columns, so a short last strip joins its
        // neighbour.
        for j in (0..n - 5).step_by(width) {
            let w = if j + width < n - 5 { width } else { n - j };
            g.view_mut((0, j), (j + w, w))
                .gemm(1.0, &t.rows(0, j + w), &block.columns(j, w), beta);
        }
    }
    g.fill_lower_triangle_with_upper_triangle();
    g
}

/// Cholesky by blocks: nalgebra's works a column at a time, so only the small diagonal blocks
/// are left to it and the remainder is updated with `gemm`.
#[cold]
#[inline(never)]
pub(crate) fn cholesky(mut a: DMatrix<f64>) -> Option<Cholesky<f64, Dyn>> {
    let n = a.nrows();
    for j in (0..n).step_by(BLOCK) {
        let w = BLOCK.min(n - j);
        let diagonal = a.view((j, j), (w, w)).into_owned().cholesky()?.unpack();
        a.view_mut((j, j), (w, w)).copy_from(&diagonal);
        let below = n - j - w;
        if below == 0 {
            break;
        }
        let mut t = a.view((j + w, j), (below, w)).transpose();
        diagonal.solve_lower_triangular_mut(&mut t);
        let panel = t.transpose();
        a.view_mut((j + w, j), (below, w)).copy_from(&panel);
        for k in (0..below).step_by(STRIP) {
            let s = STRIP.min(below - k);
            a.view_mut((j + w + k, j + w + k), (below - k, s)).gemm(
                -1.0,
                &panel.rows(k, below - k),
                &t.columns(k, s),
                1.0,
            );
        }
    }
    Some(Cholesky::pack_dirty(a))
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
    crate::room::require(a.len());
    let mut rest = a.clone();
    let mut q = crate::room::zeros(m, cap);
    let mut b = DMatrix::zeros(cap, n);
    let (mut rank, mut first) = (0, 0.0);
    loop {
        let (mut pivot, mut norm) = (0, 0.0);
        for (j, column) in rest.column_iter().enumerate() {
            let length = column.norm();
            if length > norm {
                (pivot, norm) = (j, length);
            }
        }
        if norm <= tol || rank == n {
            crate::room::require(m * rank);
            return Some((
                q.columns(0, rank).into_owned(),
                b.rows(0, rank).into_owned(),
            ));
        }
        if rank == 0 {
            first = norm;
        }
        // Low-rank columns decay fast. Stop early on a matrix that does not.
        if rank == cap || (rank == PROBE && cap < n && norm > 1e-2 * first) {
            return None;
        }
        let mut u = rest.column(pivot) / norm;
        let again = q.columns(0, rank).tr_mul(&u);
        u.gemv(-1.0, &q.columns(0, rank), &again, 1.0);
        let left = u.norm();
        // Mostly cancelled: what remains of this column is rounding, and normalising it
        // would give a vector that is not orthogonal to Q.
        if left < 0.5 {
            // This early it means repeated columns: the rank stays too low to be used.
            if rank < PROBE {
                return None;
            }
            rest.column_mut(pivot).fill(0.0);
            continue;
        }
        u.unscale_mut(left);
        let row = rest.tr_mul(&u);
        rest.ger(-1.0, &u, &row, 1.0);
        q.set_column(rank, &u);
        b.row_mut(rank).tr_copy_from(&row);
        rank += 1;
    }
}

/// The projection of a large fit, both forms built from `gemm` products.
pub(crate) enum Large {
    /// The normal equations, as for small fits.
    Normal(DMatrix<f64>),
    /// The explicit basis of a numerically low-rank Φ.
    LowRank(DMatrix<f64>),
}

/// Whether the SVD of an m × q Jacobian, which cannot be interrupted, would not finish before
/// the deadline.
pub(crate) fn svd_overruns(m: usize, q: usize, tr: &Tracker) -> bool {
    // Size first, so that smaller fits never read the clock.
    q >= RUSH_COLUMNS && (m * q) as f64 * q as f64 / SVD_RATE > tr.remaining_s()
}

impl Large {
    /// J = D − P D, with P the projector onto range(Φ).
    #[cold]
    #[inline(never)]
    pub(crate) fn project(
        &self,
        phi: &DMatrix<f64>,
        d: &DMatrix<f64>,
        j: &mut DMatrix<f64>,
    ) -> Option<DMatrix<f64>> {
        j.copy_from(d);
        match self {
            Large::Normal(l) => {
                let xtd = solve(l, tr_mul(phi, d));
                j.gemm(-1.0, phi, &xtd, 1.0);
                Some(xtd)
            }
            Large::LowRank(u) => {
                j.gemm(-1.0, u, &tr_mul(u, d), 1.0);
                None
            }
        }
    }
}

/// Least squares for a tall Φ with many columns, or `None` to leave it to the SVD.
#[cold]
#[inline(never)]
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
    let l = checked_cholesky(gram(a), NORMAL_PIVOT_RATIO)?.unpack();
    let g = DMatrix::from_column_slice(a.ncols(), 1, a.tr_mul(b).as_slice());
    let mut x = solve(&l, g.clone());
    // One refinement step against the original (unsquared) system.
    x += solve(&l, g - tr_mul(a, &(a * &x)));
    let x = DVector::from_column_slice(x.as_slice());
    x.iter()
        .all(|v| v.is_finite())
        .then_some((x, Large::Normal(l)))
}

/// (L Lᵀ)⁻¹ B.
fn solve(l: &DMatrix<f64>, mut b: DMatrix<f64>) -> DMatrix<f64> {
    l.solve_lower_triangular_mut(&mut b);
    l.tr_solve_lower_triangular_mut(&mut b);
    b
}

/// The same truncated, minimum-norm solution as the SVD of `a`, found through its numerical
/// rank: exponential mixtures have hundreds of columns and a rank near ten.
fn low_rank_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<(DVector<f64>, Large)> {
    let (m, n) = a.shape();
    let largest = a.column_iter().map(|c| c.norm()).fold(0.0, f64::max);
    let cut = largest * COMPRESS_RTOL;
    let (q, small) = compress(a, cut, n / 4)?;
    // Ranks this low come from repeated columns, as in a mixture started with every term equal.
    // There the SVD's rounding is what tells the terms apart, so leave those to it.
    if q.ncols() < PROBE {
        return None;
    }
    // LQ of the wide factor, so that the SVD is only r × r.
    let (p, l) = compress(&small.transpose(), 0.0, small.nrows())?;
    let mut fac = factor_with(&l.transpose(), &q.tr_mul(b), true, false)?;
    fac.tol = fac.smax * m as f64 * RANK_RTOL;
    let mut z = DVector::zeros(q.ncols());
    fac.solve_with_g(&mut z);
    let keep: Vec<_> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
    let small = fac.wide_basis()?.select_columns(&keep);
    crate::room::require(q.nrows() * small.ncols());
    let u = q * small;
    Some((p * z, Large::LowRank(u)))
}

#[cfg(test)]
mod cholesky_tests {
    use super::*;

    #[test]
    fn gram_is_the_full_product_whatever_the_last_strip() {
        for n in [66, 69, 70, 389] {
            let a = DMatrix::from_fn(n + 40, n, |i, j| ((i * 31 + j * 17 + i * j) as f64).sin());
            assert_eq!(gram(&a), a.transpose() * &a, "{n} columns");
        }
    }

    #[test]
    fn gram_by_row_blocks_counts_every_row_once() {
        for (m, n) in [
            (GEMM_ROWS, 36),
            (GEMM_ROWS + 1, 40),
            (3 * GEMM_ROWS - 1, 63),
        ] {
            let a = DMatrix::from_fn(m, n, |i, j| ((i * 31 + j * 17 + i * j) as f64).sin());
            let want = a.transpose() * &a;
            assert!(
                (gram(&a) - &want).norm() <= 1e-13 * want.norm(),
                "{m} x {n}"
            );
        }
    }

    #[test]
    fn matches_nalgebra_and_rejects_an_indefinite_matrix() {
        let n = CHOLESKY_COLUMNS + 5;
        let a = DMatrix::from_fn(2 * n, n, |i, j| ((i * 31 + j * 17 + i * j) as f64).sin());
        let mut g = a.tr_mul(&a);
        let (got, want) = (cholesky(g.clone()).unwrap(), g.clone().cholesky().unwrap());
        assert!((got.l() - want.l()).norm() <= 1e-9 * want.l().norm());
        g[(n - 1, n - 1)] = -1.0;
        assert!(cholesky(g).is_none());
    }
}
