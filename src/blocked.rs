//! Level-3 kernels for large variable-projection fits: every heavy product goes through
//! `gemm`, which is cache-blocked, unlike nalgebra's column-at-a-time QR, SVD and `tr_mul`.

use nalgebra::{DMatrix, DVector};

/// Panels this narrow are factorised one column at a time.
const PANEL: usize = 16;

/// Aᵀ B through `gemm`.
pub(crate) fn tr_mul(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    a.transpose() * b
}

/// Householder QR of the columns of A that are independent of those before them; the rest
/// are skipped (their coefficient is zero). `Q = I − V T Vᵀ`.
pub(crate) struct Qr {
    v: DMatrix<f64>,
    t: DMatrix<f64>,
    r: DMatrix<f64>,
    keep: Vec<usize>,
    n: usize,
}

struct Work {
    a: DMatrix<f64>,
    v: DMatrix<f64>,
    t: DMatrix<f64>,
    keep: Vec<usize>,
    tol: f64,
}

impl Work {
    /// Factorise columns `lo..hi`, adding reflectors after the `keep.len()` existing ones.
    fn factor(&mut self, lo: usize, hi: usize) {
        if hi - lo <= PANEL {
            return self.panel(lo, hi);
        }
        let (mid, m, k0) = (lo + (hi - lo) / 2, self.a.nrows(), self.keep.len());
        self.factor(lo, mid);
        let k1 = self.keep.len();
        let n1 = k1 - k0;
        if n1 > 0 {
            let v = self.v.view((k0, k0), (m - k0, n1)).into_owned();
            let t = self.t.view((k0, k0), (n1, n1)).into_owned();
            let mut b = self.a.view_mut((k0, mid), (m - k0, hi - mid));
            let w = t.transpose() * (v.transpose() * &b);
            b.gemm(-1.0, &v, &w, 1.0);
        }
        self.factor(mid, hi);
        let n2 = self.keep.len() - k1;
        if n1 > 0 && n2 > 0 {
            // T₁₂ = −T₁₁ (V₁ᵀ V₂) T₂₂
            let v1 = self.v.view((k1, k0), (m - k1, n1)).transpose();
            let cross = v1 * self.v.view((k1, k1), (m - k1, n2));
            let t12 = self.t.view((k0, k0), (n1, n1)) * cross * self.t.view((k1, k1), (n2, n2));
            self.t.view_mut((k0, k1), (n1, n2)).copy_from(&-t12);
        }
    }

    fn panel(&mut self, lo: usize, hi: usize) {
        let (m, k0) = (self.a.nrows(), self.keep.len());
        for j in lo..hi {
            let k = self.keep.len();
            for i in k0..k {
                let v = self.v.column(i);
                let mut column = self.a.column_mut(j);
                let dot = v.rows_range(i..).dot(&column.rows_range(i..));
                column
                    .rows_range_mut(i..)
                    .axpy(-self.t[(i, i)] * dot, &v.rows_range(i..), 1.0);
            }
            if k == m {
                continue;
            }
            let x = self.a.column(j).rows_range(k..).into_owned();
            let norm = x.norm();
            if norm <= self.tol {
                continue;
            }
            let alpha = -norm.copysign(x[0]);
            let head = x[0] - alpha;
            let tau = -head / alpha;
            self.v
                .column_mut(k)
                .rows_range_mut(k..)
                .copy_from(&(x / head));
            self.v[(k, k)] = 1.0;
            self.a[(k, j)] = alpha;
            if k > k0 {
                let w = self.v.view((k, k0), (m - k, k - k0)).tr_mul(&self.v.column(k).rows_range(k..));
                let col = self.t.view((k0, k0), (k - k0, k - k0)) * w * -tau;
                self.t.view_mut((k0, k), (k - k0, 1)).copy_from(&col);
            }
            self.t[(k, k)] = tau;
            self.keep.push(j);
        }
    }
}

impl Qr {
    pub(crate) fn new(a: &DMatrix<f64>) -> Option<Qr> {
        let (m, n) = a.shape();
        let largest = a.column_iter().map(|c| c.norm()).fold(0.0, f64::max);
        if !largest.is_finite() || !a.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut w = Work {
            a: a.clone(),
            v: DMatrix::zeros(m, n.min(m)),
            t: DMatrix::zeros(n.min(m), n.min(m)),
            keep: Vec::with_capacity(n.min(m)),
            tol: largest * m.max(n) as f64 * RANK_RTOL,
        };
        w.factor(0, n);
        let rank = w.keep.len();
        let r = DMatrix::from_fn(rank, rank, |i, j| {
            if i <= j {
                w.a[(i, w.keep[j])]
            } else {
                0.0
            }
        });
        Some(Qr {
            v: w.v.columns(0, rank).into_owned(),
            t: w.t.view((0, 0), (rank, rank)).into_owned(),
            r,
            keep: w.keep,
            n,
        })
    }

    pub(crate) fn rank(&self) -> usize {
        self.keep.len()
    }

    /// Basic least-squares solution of A x = b: skipped columns get zero.
    pub(crate) fn solve(&self, b: &DVector<f64>) -> Option<DVector<f64>> {
        let rank = self.rank();
        let w = self.t.tr_mul(&self.v.tr_mul(b));
        let mut y = b.rows(0, rank).into_owned();
        y.gemv(-1.0, &self.v.rows(0, rank), &w, 1.0);
        let z = self.r.solve_upper_triangular(&y)?;
        let mut x = DVector::zeros(self.n);
        for (&j, &value) in self.keep.iter().zip(&z) {
            x[j] = value;
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }

    /// D − Q₁ (Q₁ᵀ D), with Q₁ the first `rank` columns of Q.
    pub(crate) fn project_out(&self, d: &DMatrix<f64>, out: &mut DMatrix<f64>) {
        let rank = self.rank();
        let mut q = &self.v * (&self.t * self.v.rows(0, rank).transpose());
        q.neg_mut();
        for i in 0..rank {
            q[(i, i)] += 1.0;
        }
        let qtd = tr_mul(&q, d);
        out.copy_from(d);
        out.gemm(-1.0, &q, &qtd, 1.0);
    }
}

use crate::constants::RANK_RTOL;
