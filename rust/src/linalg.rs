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

/// The smallest Cholesky pivot spread, min diag(L) / max diag(L), at which a caller accepts the
/// normal-equations path. The pivots scale like A's singular values, so a spread of `t` admits
/// roughly cond(A) ≲ 1/t, and cond(AᵀA) ≲ 1/t². Below it the rank-revealing QR→SVD path runs.
///
/// Variable projection's basis Φ: 1e-5. A looser 1e-10 admitted cond(A) ≈ 3e10, where the step
/// had no correct digits (`ill_conditioned_falls_back_to_svd`); 1e-6 still sent NIST MGH17's
/// basis down the normal path, where its first start reached a wrong local minimum.
pub const VARPRO_PIVOT_SPREAD: f64 = 1e-5;
/// The LM step's scaled Jacobian: 1e-2. Looser gates changed the LM trajectory on harder fits
/// (the 32-parameter exponential microbenchmark took 29 evaluations instead of 22) without making
/// the well-conditioned cases, where the gain is, any faster.
pub const LM_PIVOT_SPREAD: f64 = 1e-2;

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

pub fn factor(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool, min_spread: f64) -> Option<Factor> {
    let (m, n) = a.shape();
    if n == 0 {
        return None;
    }
    // The normal path rejects non-finite input itself (it poisons `AᵀA` or `Aᵀb`), so the
    // finiteness scan is only needed before the SVD path.
    if m > n {
        if let Some(f) = normal_factor(a, b, min_spread) {
            return Some(f);
        }
    }
    if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    svd_factor(a, b, want_u)
}

/// AᵀA in half the flops of a general product: symmetric, so only i ≤ j is formed.
fn gram(a: &DMatrix<f64>) -> DMatrix<f64> {
    let n = a.ncols();
    let mut ata = DMatrix::zeros(n, n);
    for i in 0..n {
        let ci = a.column(i);
        for j in i..n {
            let v = ci.dot(&a.column(j));
            ata[(i, j)] = v;
            ata[(j, i)] = v;
        }
    }
    ata
}

/// The normal-equations fast path: `None` sends the caller to QR→SVD. It keeps no basis, so
/// `want_u` does not apply; [`Factor::project`] works from `A` directly.
fn normal_factor(a: &DMatrix<f64>, b: &DVector<f64>, min_spread: f64) -> Option<Factor> {
    let n = a.ncols();
    let ata = gram(a);
    // A non-finite `AᵀA` either fails the factorisation or leaves a non-finite pivot, which
    // the pivot-spread test below rejects (NaN compares false).
    let chol = Cholesky::new(ata.clone())?;
    let pivots = chol.l_dirty().diagonal();
    let (lo, hi) = (pivots.min(), pivots.max());
    if !(lo > hi * min_spread && hi.is_finite()) {
        return None;
    }
    let g = a.tr_mul(b);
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
        normal: Some(Normal { ata, chol }),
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
    pub fn step(&self, a: &DMatrix<f64>, lam: f64, out: &mut DVector<f64>) -> f64 {
        if let Some(nz) = self.normal.as_ref() {
            return nz.step(a, &self.g, lam, out);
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
    pub fn solve_with_g(&self, a: &DMatrix<f64>, out: &mut DVector<f64>) {
        if let Some(nz) = self.normal.as_ref() {
            out.copy_from(&self.g);
            nz.chol.solve_mut(out);
            // Always refine: these are the linear coefficients behind the reported loss, so
            // the squared condition number of the normal equations must not reach the fit.
            refine(&nz.chol, a, 0.0, &self.g, out);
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
    /// `a` supplies A on the normal path; the SVD path ignores it (it kept its QR basis, so it
    /// needs `want_u`). Returns whether J is finite, so callers need not rescan it.
    pub fn project(&self, a: &DMatrix<f64>, dnl: &DMatrix<f64>, j: &mut DMatrix<f64>) -> bool {
        if let Some(nz) = self.normal.as_ref() {
            let xtd = nz.chol.solve(&a.tr_mul(dnl));
            if xtd.iter().all(|v| v.is_finite()) {
                j.copy_from(dnl);
                j.gemm(-1.0, a, &xtd, 1.0);
                if j.iter().all(|v| v.is_finite()) {
                    return true;
                }
            }
            // A pass through the squared system went non-finite (it should not for an accepted
            // normal factor): rebuild the projection from a plain SVD of A.
            if let Some(f) = svd_factor(a, &DVector::zeros(a.nrows()), true) {
                return f.project_svd(dnl, j);
            }
            j.copy_from(dnl);
            return j.iter().all(|v| v.is_finite());
        }
        self.project_svd(dnl, j)
    }

    fn project_svd(&self, dnl: &DMatrix<f64>, j: &mut DMatrix<f64>) -> bool {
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
                // U = Q U_r. Applying the packed reflectors directly dropped nalgebra's
                // per-reflector sign (QR::r() reports |diag R|), which gave the wrong span for
                // rank-deficient Φ; forming Q folds the signs in.
                let q = qr.q();
                u.gemm(1.0, &q, ur, 0.0);
            }
            Basis::Wide(basis) => {
                u.copy_from(&basis.select_columns(&keep));
            }
        }
        let utd = u.tr_mul(dnl);
        j.copy_from(dnl);
        j.gemm(-1.0, &u, &utd, 1.0);
        j.iter().all(|v| v.is_finite())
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


/// Factors with fewer columns than this also refine each damped step: their fits are short,
/// and the extra `m n` products are what recover the certified NIST solutions.
const REFINE_BELOW: usize = 4;

/// One step of iterative refinement of `(AᵀA + λI) x = b`, using the original `A` so that the
/// residual is not computed through the squared system.
fn refine(chol: &Cholesky<f64, Dyn>, a: &DMatrix<f64>, lam: f64, b: &DVector<f64>, x: &mut DVector<f64>) {
    let mut r = b - a.tr_mul(&(a * &*x)) - &*x * lam;
    chol.solve_mut(&mut r);
    *x += r;
}

impl Normal {
    fn step(&self, a: &DMatrix<f64>, g: &DVector<f64>, lam: f64, out: &mut DVector<f64>) -> f64 {
        let n = g.len();
        let mut damped = self.ata.clone();
        for i in 0..n {
            damped[(i, i)] += lam;
        }
        // Cannot fail for λ ≥ 0 once the undamped matrix factorised; give up on this λ if it
        // ever does.
        let Some(ch) = Cholesky::new(damped) else {
            out.fill(0.0);
            return 0.0;
        };
        let mut d = -g;
        ch.solve_mut(&mut d);
        if n < REFINE_BELOW {
            refine(&ch, a, lam, &-g, &mut d);
        }
        // ‖b‖² − ‖b + Aδ‖² for (AᵀA + λI)δ = −g, the same reduction the SVD path reports.
        // Non-finite δ makes it non-finite too.
        let pred = -g.dot(&d) + lam * d.norm_squared();
        if !pred.is_finite() {
            out.fill(0.0);
            return 0.0;
        }
        out.copy_from(&d);
        pred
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
    fn gn_step_solves_linear_lsq() {
        // n >= 4 so the normal path is used; the columns are near-orthogonal.
        let (m, n) = (24, 4);
        let a = tall(m, n);
        let x_true = DVector::from_vec(vec![0.5, -2.0, 1.25, -0.75]);
        let r = &a * &x_true; // residual at 0 for target r: min ‖A δ − r‖ ⇒ δ = x_true
        let f = factor(&a, &(-&r), false, VARPRO_PIVOT_SPREAD).unwrap();
        assert!(f.is_normal());
        let mut d = DVector::zeros(n);
        let pred = f.step(&a, 0.0, &mut d);
        assert!((&d - &x_true).norm() < 1e-10);
        assert!((pred - r.norm_squared()).abs() < 1e-8);
    }

    #[test]
    fn small_factors_take_the_normal_path() {
        let b = DVector::from_iterator(64, (0..64).map(|i| (0.1 * i as f64).sin()));
        for n in [1, 2, 3, 4, 8] {
            let a = tall(64, n);
            let f = factor(&a, &b, false, VARPRO_PIVOT_SPREAD).unwrap();
            assert!(f.is_normal(), "n={n} should use the normal path");
        }
    }

    #[test]
    fn normal_path_matches_normal_equations() {
        let (m, n) = (60, 5);
        let a = tall(m, n);
        let b = DVector::from_iterator(m, (0..m).map(|i| (0.7 * i as f64).sin()));
        let f = factor(&a, &b, false, VARPRO_PIVOT_SPREAD).unwrap();
        assert!(f.is_normal());
        let ata = a.tr_mul(&a);
        let g = a.tr_mul(&b);

        let mut d = DVector::zeros(n);
        f.step(&a, 0.0, &mut d);
        let gn = Cholesky::new(ata.clone()).unwrap().solve(&(-&g));
        assert!((&d - &gn).norm() < 1e-10);

        let lam = 0.37;
        let pred = f.step(&a, lam, &mut d);
        let dexp = Cholesky::new(ata.clone() + DMatrix::identity(n, n) * lam)
            .unwrap()
            .solve(&(-&g));
        assert!((&d - &dexp).norm() < 1e-10);
        let pexp = -g.dot(&dexp) + lam * dexp.norm_squared();
        assert!((pred - pexp).abs() <= 1e-10 * pexp.abs().max(1.0));

        let mut x = DVector::zeros(n);
        f.solve_with_g(&a, &mut x);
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
        let f = factor(&a, &b, true, VARPRO_PIVOT_SPREAD).unwrap();
        assert!(!f.is_normal());
        assert_eq!(f.rank(), n - 1);
        assert!(f.u().is_some());
        let mut d = DVector::zeros(n);
        let pred = f.step(&a, 1e-3, &mut d);
        assert!(d.iter().all(|v| v.is_finite()) && pred.is_finite());
    }

    #[test]
    fn ill_conditioned_falls_back_to_svd() {
        // Columns 1+x, x, x+εx²: cond(A) grows like 1/ε. The normal equations square it.
        let m = 50;
        for e in [4, 7, 9] {
            let eps = 10f64.powi(-e);
            let a = DMatrix::from_fn(m, 3, |i, j| {
                let x = i as f64 / m as f64;
                [1.0 + x, x, x + eps * x * x][j]
            });
            let x_true = DVector::from_vec(vec![1.0, -2.0, 3.0]);
            let b = -(&a * &x_true);
            let f = factor(&a, &b, false, VARPRO_PIVOT_SPREAD).unwrap();
            assert!(!f.is_normal(), "eps=1e-{e} must take the rank-revealing path");
            let mut d = DVector::zeros(3);
            f.step(&a, 0.0, &mut d);
            assert!((&a * &d + &b).norm() < 1e-12, "eps=1e-{e}: residual not solved");
        }
    }
}
