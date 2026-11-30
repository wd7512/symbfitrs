//! Rank-revealing least-squares factorisation for A δ = b.
//!
//! Tall, well-conditioned matrices take a normal-equations fast path: form `AᵀA` and `Aᵀb`,
//! Cholesky-factorise `AᵀA`, and solve `(AᵀA + λI) δ = −Aᵀb` per damping value. That replaces the
//! Householder QR (`m n²`) plus a dense SVD of the triangular factor (`n³`) with `m n²/2` plus a
//! Cholesky (`n³/6`), and gives the projection `A (AᵀA)⁻¹ Aᵀ` directly.
//!
//! Everything else falls back to the rank-revealing path, unchanged: QR then a direct SVD of the
//! small triangular factor (tall A), or a direct SVD (wide A). Normal equations square A's
//! condition number, so the fast path is taken only when the Cholesky factors look healthy; a
//! failure to factorise, a poor pivot spread, or any non-finite value drops through to QR→SVD.
//!
//! One factorisation serves every damping value λ of a Levenberg–Marquardt iteration
//! (`δ(λ) = −V diag(σ/(σ²+λ)) Uᵀb` on the SVD path, `δ(λ) = −(AᵀA + λI)⁻¹Aᵀb` on the normal
//! path), so rejected steps never refactorise.

use nalgebra::linalg::{Cholesky, QR};
use nalgebra::{DMatrix, DVector, Dyn};

/// How far the Cholesky pivots (`diag(L)`) may spread before the normal-equations path is
/// considered too ill-conditioned for its squared condition number. Conservative: the pivot
/// spread is only a proxy, and a rejected normal factor costs the `AᵀA` it already formed, so
/// the QR→SVD path must stay the default for degenerate bases (nearly collinear Φ columns).
const NORMAL_PIVOT_RATIO: f64 = 1e-10;

/// What is needed to form the left singular vectors U on demand: forming Q explicitly is a large
/// share of a variable-projection residual, and U is only needed where a Jacobian is taken.
pub enum Basis {
    /// Tall A = Q R, R = U_r Σ Vᵀ: U = Q U_r.
    Tall(QR<f64, Dyn, Dyn>, DMatrix<f64>),
    /// Wide A: U from the direct SVD.
    Wide(DMatrix<f64>),
}

/// The normal-equations factorisation of a tall A.
struct Normal {
    /// A itself, kept only when the caller may ask for [`Factor::project`].
    a: Option<DMatrix<f64>>,
    /// AᵀA, refactorised for each damping value λ in [`Factor::step`].
    ata: DMatrix<f64>,
    /// Cholesky factor of the undamped AᵀA, reused by the linear solve and the projection.
    chol: Cholesky<f64, Dyn>,
}

pub struct Factor {
    /// singular values (any order); empty on the normal path
    pub s: DVector<f64>,
    /// right singular vectors as columns, n × r; empty on the normal path
    pub v: DMatrix<f64>,
    /// Uᵀ b (SVD path) or Aᵀ b (normal path)
    pub g: DVector<f64>,
    /// left singular vectors, formed by [`Factor::u`] (only if requested)
    basis: Option<Basis>,
    pub smax: f64,
    /// singular values ≤ tol are treated as zero (rank truncation); 0 on the normal path
    pub tol: f64,
    normal: Option<Normal>,
}

pub fn factor(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool) -> Option<Factor> {
    factor_with_g(a, b, want_u, None)
}

/// Like [`factor`], but reuses a caller-computed `Aᵀb` (the normal path's `g`) when it is
/// already available, skipping a second `m × n` product. The hint must be `Aᵀb` for this `a`.
pub fn factor_with_g(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    want_u: bool,
    g_hint: Option<&DVector<f64>>,
) -> Option<Factor> {
    let (m, n) = a.shape();
    if n == 0 || !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    if m > n && n >= 2 {
        if let Some(f) = normal_factor(a, b, want_u, g_hint) {
            return Some(f);
        }
    }
    svd_factor(a, b, want_u)
}

/// AᵀA in half the flops of a general product: symmetric, so only i ≤ j is formed.
/// Four columns share each load of the left column. Every entry still accumulates in the same
/// eight partial sums, and combines them in the same order, as nalgebra's `dot`, so the result
/// is bit-for-bit the scalar path while the shared load amortises the dot product.
fn gram(a: &DMatrix<f64>) -> DMatrix<f64> {
    let (m, n) = a.shape();
    let s = a.as_slice();
    let mut ata = DMatrix::zeros(n, n);
    for i in 0..n {
        let mut j = i;
        while j + 4 <= n {
            let (mut a0, mut a1, mut a2, mut a3) =
                ([0.0_f64; 8], [0.0_f64; 8], [0.0_f64; 8], [0.0_f64; 8]);
            let mut base = 0;
            while base + 8 <= m {
                let x = &s[i * m + base..i * m + base + 8];
                let y0 = &s[j * m + base..j * m + base + 8];
                let y1 = &s[(j + 1) * m + base..(j + 1) * m + base + 8];
                let y2 = &s[(j + 2) * m + base..(j + 2) * m + base + 8];
                let y3 = &s[(j + 3) * m + base..(j + 3) * m + base + 8];
                for k in 0..8 {
                    a0[k] += x[k] * y0[k];
                    a1[k] += x[k] * y1[k];
                    a2[k] += x[k] * y2[k];
                    a3[k] += x[k] * y3[k];
                }
                base += 8;
            }
            for (b, acc) in [&a0, &a1, &a2, &a3].iter().enumerate() {
                let mut r = 0.0;
                r += acc[0] + acc[4];
                r += acc[1] + acc[5];
                r += acc[2] + acc[6];
                r += acc[3] + acc[7];
                for k in base..m {
                    r += s[i * m + k] * s[(j + b) * m + k];
                }
                ata[(i, j + b)] = r;
                ata[(j + b, i)] = r;
            }
            j += 4;
        }
        while j < n {
            let v = a.column(i).dot(&a.column(j));
            ata[(i, j)] = v;
            ata[(j, i)] = v;
            j += 1;
        }
    }
    ata
}

/// The normal-equations fast path: `None` sends the caller to QR→SVD.
fn normal_factor(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    want_u: bool,
    g_hint: Option<&DVector<f64>>,
) -> Option<Factor> {
    let n = a.ncols();
    let ata = gram(a);
    if !ata.iter().all(|v| v.is_finite()) {
        return None;
    }
    let chol = Cholesky::new(ata.clone())?;
    let l = chol.l_dirty();
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for i in 0..n {
        let d = l[(i, i)];
        if !d.is_finite() {
            return None;
        }
        lo = lo.min(d);
        hi = hi.max(d);
    }
    if !(lo > 0.0) || lo <= hi * NORMAL_PIVOT_RATIO {
        return None;
    }
    let g = match g_hint {
        Some(h) if h.len() == n => h.clone(),
        _ => a.tr_mul(b),
    };
    if !g.iter().all(|v| v.is_finite()) {
        return None;
    }
    // smax² = λmax(AᵀA). Only seeds and caps λ (see `core::solve`), so the Gershgorin row-sum
    // bound — an upper bound within a factor n — is enough and costs only n².
    let mut smax2 = 0.0_f64;
    for i in 0..n {
        smax2 = smax2.max((0..n).map(|j| ata[(i, j)].abs()).sum::<f64>());
    }
    let smax = smax2.sqrt();
    if !smax.is_finite() {
        return None;
    }
    Some(Factor {
        s: DVector::zeros(0),
        v: DMatrix::zeros(0, 0),
        g,
        basis: None,
        smax,
        tol: 0.0,
        normal: Some(Normal { a: if want_u { Some(a.clone()) } else { None }, ata, chol }),
    })
}

/// The rank-revealing path: QR then an SVD of R (tall), or a direct SVD (wide).
fn svd_factor(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool) -> Option<Factor> {
    let (m, n) = a.shape();
    let (s, v, g, basis) = if m > n {
        let qr = a.clone().qr();
        let r = qr.r();
        let mut qtb = b.clone();
        qr.q_tr_mul(&mut qtb);
        let svd = r.try_svd_unordered(true, true, f64::EPSILON, 10_000)?;
        let ur = svd.u?;
        let vt = svd.v_t?;
        let g = ur.tr_mul(&qtb.rows(0, n));
        let basis = if want_u { Some(Basis::Tall(qr, ur)) } else { None };
        (svd.singular_values, vt.transpose(), g, basis)
    } else {
        let svd = a.clone().try_svd_unordered(true, true, f64::EPSILON, 10_000)?;
        let u = svd.u?;
        let vt = svd.v_t?;
        let g = u.tr_mul(b);
        (svd.singular_values, vt.transpose(), g, if want_u { Some(Basis::Wide(u)) } else { None })
    };
    let mut smax = 0.0_f64;
    for &x in s.iter() {
        if !x.is_finite() {
            return None;
        }
        smax = smax.max(x);
    }
    let tol = smax * (m.max(n) as f64) * f64::EPSILON;
    Some(Factor { s, v, g, basis, smax, tol, normal: None })
}

impl Factor {
    /// True when the factor came from the normal-equations fast path.
    pub fn is_normal(&self) -> bool {
        self.normal.is_some()
    }

    /// Damped step for min ‖A δ + b‖² + λ‖δ‖²: δ = −V diag(σ/(σ²+λ)) g on the SVD path,
    /// δ = −(AᵀA + λI)⁻¹ g on the normal path. λ = 0 gives the rank-truncated Gauss–Newton
    /// step. Returns (δ, predicted reduction of ‖·‖²).
    pub fn step(&self, lam: f64, out: &mut DVector<f64>) -> f64 {
        if let Some(nz) = self.normal.as_ref() {
            return nz.step(&self.g, lam, out);
        }
        out.fill(0.0);
        let mut pred = 0.0;
        for i in 0..self.s.len() {
            let (s, g) = (self.s[i], self.g[i]);
            if s <= self.tol {
                continue;
            }
            let coef = s / (s * s + lam);
            out.axpy(-coef * g, &self.v.column(i), 1.0);
            let resid = g * lam / (s * s + lam);
            pred += g * g - resid * resid;
        }
        pred
    }

    /// Least-squares solution of A x = c for the same A when U was kept: x = V Σ⁺ Uᵀ c, or
    /// x = (AᵀA)⁻¹ Aᵀ c on the normal path.
    pub fn solve_with_g(&self, out: &mut DVector<f64>) {
        if let Some(nz) = self.normal.as_ref() {
            out.copy_from(&nz.chol.solve(&self.g));
            if !out.iter().all(|v| v.is_finite()) {
                out.fill(0.0);
            }
            return;
        }
        out.fill(0.0);
        for i in 0..self.s.len() {
            if self.s[i] > self.tol {
                out.axpy(self.g[i] / self.s[i], &self.v.column(i), 1.0);
            }
        }
    }

    /// The projected Jacobian J = (I − U Uᵀ) D, where U is an orthonormal basis of range(A):
    /// `J = D − A (AᵀA)⁻¹ Aᵀ D` on the normal path and `J = D − U Uᵀ D` on the SVD path.
    /// Requires `want_u`: the normal path keeps A, the SVD path its QR basis.
    pub fn project(&self, dnl: &DMatrix<f64>, j: &mut DMatrix<f64>) {
        if let Some(nz) = self.normal.as_ref() {
            let a = nz.a.as_ref().expect("project() needs a factor built with want_u");
            let xtd = nz.chol.solve(&a.tr_mul(dnl));
            if xtd.iter().all(|v| v.is_finite()) {
                j.copy_from(dnl);
                j.gemm(-1.0, a, &xtd, 1.0);
                if j.iter().all(|v| v.is_finite()) {
                    return;
                }
            }
            // A pass through the squared system went non-finite (it should not for an accepted
            // normal factor): rebuild the projection from a plain SVD of A.
            if let Some(f) = svd_factor(a, &DVector::zeros(a.nrows()), true) {
                f.project_svd(dnl, j);
                return;
            }
            j.copy_from(dnl);
            return;
        }
        self.project_svd(dnl, j);
    }

    fn project_svd(&self, dnl: &DMatrix<f64>, j: &mut DMatrix<f64>) {
        let keep: Vec<usize> = (0..self.s.len()).filter(|&i| self.s[i] > self.tol).collect();
        let rank = keep.len();
        let mut u = DMatrix::zeros(dnl.nrows(), rank);
        match self.basis.as_ref().expect("u requested") {
            Basis::Tall(qr, ur) => {
                let selected;
                let ur = if rank == ur.ncols() {
                    ur
                } else {
                    selected = ur.select_columns(&keep);
                    &selected
                };
                if ur.nrows() >= DIRECT_Q_THRESHOLD {
                    // For larger bases, apply Q's Householder reflectors directly to U_r. This
                    // avoids an m × k temporary Q and the GEMM that would form Q U_r.
                    u.rows_mut(0, ur.nrows()).copy_from(ur);
                    let packed = qr.qr_internal();
                    for i in (0..ur.nrows()).rev() {
                        let axis = packed.view_range(i.., i);
                        let reflection = nalgebra::geometry::Reflection::new(
                            nalgebra::Unit::new_unchecked(axis),
                            0.0,
                        );
                        reflection.reflect(&mut u.rows_range_mut(i..));
                    }
                } else {
                    let q = qr.q();
                    u.gemm(1.0, &q, ur, 0.0);
                }
            }
            Basis::Wide(basis) => {
                u.copy_from(&basis.select_columns(&keep));
            }
        }
        let utd = u.tr_mul(dnl);
        j.copy_from(dnl);
        j.gemm(-1.0, &u, &utd, 1.0);
    }

    /// The left singular vectors U (m × r), if they were requested and the factor is SVD-based.
    pub fn u(&self) -> Option<DMatrix<f64>> {
        match self.basis.as_ref()? {
            Basis::Tall(qr, ur) => Some(qr.q() * ur),
            Basis::Wide(u) => Some(u.clone()),
        }
    }

    pub fn rank(&self) -> usize {
        if self.normal.is_some() {
            return self.g.len();
        }
        self.s.iter().filter(|&&s| s > self.tol).count()
    }
}

/// Below this basis size, forming Q and using GEMM is faster than applying each reflector.
const DIRECT_Q_THRESHOLD: usize = 8;

impl Normal {
    fn step(&self, g: &DVector<f64>, lam: f64, out: &mut DVector<f64>) -> f64 {
        let n = g.len();
        let mut damped = self.ata.clone();
        for i in 0..n {
            damped[(i, i)] += lam;
        }
        let d = match Cholesky::new(damped.clone()) {
            Some(ch) => {
                let mut d = -g;
                ch.solve_mut(&mut d);
                d
            }
            // Unreachable for a factor accepted above and λ ≥ 0; keep the step finite if
            // rounding ever makes the damped system indefinite.
            None => match damped.lu().solve(&(-g)) {
                Some(d) => d,
                None => {
                    out.fill(0.0);
                    return 0.0;
                }
            },
        };
        if !d.iter().all(|v| v.is_finite()) {
            out.fill(0.0);
            return 0.0;
        }
        // ‖b‖² − ‖b + Aδ‖² for (AᵀA + λI)δ = −g: −g·δ + λ‖δ‖², the same reduction the
        // SVD path reports.
        let pred = -g.dot(&d) + lam * d.norm_squared();
        out.copy_from(&d);
        if pred.is_finite() {
            pred
        } else {
            out.fill(0.0);
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tall matrix with near-orthogonal columns (well conditioned enough for the fast path).
    fn tall(m: usize, n: usize) -> DMatrix<f64> {
        DMatrix::from_fn(m, n, |i, j| {
            let x = (i as f64 + 0.5) / m as f64;
            ((j + 1) as f64 * std::f64::consts::PI * x).cos()
        })
    }

    #[test]
    fn gram_matches_dot_bitwise() {
        for &m in &[1usize, 7, 8, 9, 15, 16, 17, 64, 128] {
            for &n in &[1usize, 2, 3, 4, 5, 8, 16, 31, 32] {
                let a = DMatrix::from_fn(m, n, |i, j| {
                    (((i * 37 + j * 101) % 97) as f64 - 48.0) / 17.0 + i as f64 * 0.001
                });
                let ours = gram(&a);
                for i in 0..n {
                    for j in i..n {
                        let d = a.column(i).dot(&a.column(j));
                        assert_eq!(
                            ours[(i, j)].to_bits(),
                            d.to_bits(),
                            "m={m} n={n} i={i} j={j}: {} vs {d}",
                            ours[(i, j)]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gn_step_solves_linear_lsq() {
        let a = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]);
        let x_true = DVector::from_vec(vec![0.5, -2.0]);
        let r = &a * &x_true; // residual at 0 for target r: min ‖A δ − r‖ ⇒ δ = x_true
        let f = factor(&a, &(-&r), false).unwrap();
        assert!(f.is_normal());
        let mut d = DVector::zeros(2);
        let pred = f.step(0.0, &mut d);
        assert!((&d - &x_true).norm() < 1e-12);
        assert!((pred - r.norm_squared()).abs() < 1e-10);
    }

    #[test]
    fn normal_path_matches_normal_equations() {
        let (m, n) = (60, 5);
        let a = tall(m, n);
        let b = DVector::from_iterator(m, (0..m).map(|i| (0.7 * i as f64).sin()));
        let f = factor(&a, &b, false).unwrap();
        assert!(f.is_normal());
        let ata = a.tr_mul(&a);
        let g = a.tr_mul(&b);

        let mut d = DVector::zeros(n);
        f.step(0.0, &mut d);
        let gn = Cholesky::new(ata.clone()).unwrap().solve(&(-&g));
        assert!((&d - &gn).norm() < 1e-10);

        let lam = 0.37;
        let pred = f.step(lam, &mut d);
        let dexp = Cholesky::new(ata.clone() + DMatrix::identity(n, n) * lam)
            .unwrap()
            .solve(&(-&g));
        assert!((&d - &dexp).norm() < 1e-10);
        let pexp = -g.dot(&dexp) + lam * dexp.norm_squared();
        assert!((pred - pexp).abs() <= 1e-10 * pexp.abs().max(1.0));

        let mut x = DVector::zeros(n);
        f.solve_with_g(&mut x);
        let xexp = Cholesky::new(ata).unwrap().solve(&g);
        assert!((&x - &xexp).norm() < 1e-10);
    }

    #[test]
    fn rank_deficient_falls_back_to_svd() {
        let (m, n) = (40, 4);
        let mut a = tall(m, n);
        for i in 0..m {
            a[(i, n - 1)] = a[(i, 0)];
        }
        let b = DVector::from_iterator(m, (0..m).map(|i| (0.3 * i as f64).cos()));
        let f = factor(&a, &b, true).unwrap();
        assert!(!f.is_normal());
        assert_eq!(f.rank(), n - 1);
        assert!(f.u().is_some());
        let mut d = DVector::zeros(n);
        let pred = f.step(1e-3, &mut d);
        assert!(d.iter().all(|v| v.is_finite()) && pred.is_finite());
    }
}

