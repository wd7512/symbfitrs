//! Rank-revealing least-squares factorisation: A = U Σ Vᵀ via Householder QR then an
//! SVD of the small triangular factor (tall A), or a direct SVD (wide A).
//!
//! One factorisation serves every damping value λ of a Levenberg–Marquardt iteration
//! (δ(λ) = −V diag(σ/(σ²+λ)) Uᵀb), so rejected steps never refactorise.

use nalgebra::linalg::{Cholesky, QR};
use nalgebra::{DMatrix, DVector, Dyn};

/// The left basis, kept unfused so a residual evaluation does not form Q: `U = Q U_r`
/// on the tall path, and U itself on the wide path.
pub(crate) enum Basis {
    Tall(QR<f64, Dyn, Dyn>, DMatrix<f64>),
    Wide(DMatrix<f64>),
}

pub struct Factor {
    /// singular values (any order)
    pub s: DVector<f64>,
    /// right singular vectors as columns, n × r
    pub v: DMatrix<f64>,
    /// Uᵀ b
    pub g: DVector<f64>,
    basis: Option<Basis>,
    pub smax: f64,
    /// singular values ≤ tol are treated as zero (rank truncation)
    pub tol: f64,
}

pub fn factor(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool) -> Option<Factor> {
    factor_with(a, b, want_u, true)
}

fn factor_with(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool, verify: bool) -> Option<Factor> {
    let (m, n) = a.shape();
    if n == 0 || !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (s, v, g, basis) = if m > n {
        let qr = a.clone().qr();
        let r = qr.r();
        let mut qtb = b.clone();
        qr.q_tr_mul(&mut qtb);
        let (ur, s, v) = if verify {
            verified_svd(&r)?
        } else {
            plain_svd(&r)?
        };
        let g = ur.tr_mul(&qtb.rows(0, n));
        let basis = want_u.then_some(Basis::Tall(qr, ur));
        (s, v, g, basis)
    } else {
        let (u, s, v) = if verify {
            verified_svd(a)?
        } else {
            plain_svd(a)?
        };
        let g = u.tr_mul(b);
        (s, v, g, want_u.then_some(Basis::Wide(u)))
    };
    if !s.iter().all(|x| x.is_finite()) {
        return None;
    }
    let smax = s.iter().cloned().fold(0.0, f64::max);
    let tol = smax * (m.max(n) as f64) * f64::EPSILON;
    Some(Factor {
        s,
        v,
        g,
        basis,
        smax,
        tol,
    })
}

fn plain_svd(a: &DMatrix<f64>) -> Option<ThinSvd> {
    let svd = a
        .clone()
        .try_svd_unordered(true, true, f64::EPSILON, 10_000)?;
    Some((svd.u?, svd.singular_values, svd.v_t?.transpose()))
}

type ThinSvd = (DMatrix<f64>, DVector<f64>, DMatrix<f64>);

fn verified_svd(a: &DMatrix<f64>) -> Option<ThinSvd> {
    if let Some((u, s, v)) = plain_svd(a) {
        let bound = 32.0 * f64::EPSILON * a.nrows().max(a.ncols()) as f64 * a.amax();
        let product = a * &v;
        let verified = product.column_iter().zip(u.column_iter()).zip(&s).all(
            |((calculated, left), &sigma)| {
                calculated
                    .iter()
                    .zip(left.iter())
                    .all(|(&entry, &vector)| (entry - sigma * vector).abs() <= bound)
            },
        );
        if verified {
            return Some((u, s, v));
        }
    }
    jacobi_svd(a)
}

fn jacobi_svd(a: &DMatrix<f64>) -> Option<ThinSvd> {
    let (m, n) = a.shape();
    if m < n {
        let (u, s, v) = jacobi_svd(&a.transpose())?;
        return Some((v, s, u));
    }
    let scale = a.amax().max(f64::MIN_POSITIVE);
    let mut w = a / scale;
    let mut v = DMatrix::identity(n, n);
    let negligible = m as f64 * f64::EPSILON.powi(2);
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (x, y) = (w.column(p), w.column(q));
                let (norm_x, norm_y, dot) = (x.norm_squared(), y.norm_squared(), x.dot(&y));
                if norm_x.min(norm_y) <= negligible
                    || dot.abs() <= 8.0 * f64::EPSILON * norm_x.sqrt() * norm_y.sqrt()
                {
                    continue;
                }
                let angle = (norm_y - norm_x) / (2.0 * dot);
                let tangent = angle.signum() / (angle.abs() + angle.hypot(1.0));
                let cosine = tangent.hypot(1.0).recip();
                rotate(&mut w, [p, q], cosine, tangent * cosine);
                rotate(&mut v, [p, q], cosine, tangent * cosine);
                rotated |= tangent != 0.0;
            }
        }
        if !rotated {
            let s = DVector::from_iterator(n, w.column_iter().map(|column| column.norm()));
            for (mut column, &value) in w.column_iter_mut().zip(&s) {
                if value > 0.0 {
                    column.unscale_mut(value);
                }
            }
            return Some((w, s * scale, v));
        }
    }
    None
}

fn rotate(a: &mut DMatrix<f64>, [p, q]: [usize; 2], c: f64, s: f64) {
    let (mut x, mut y) = a.columns_range_pair_mut(p, q);
    for (a, b) in x.iter_mut().zip(y.iter_mut()) {
        (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
    }
}

impl Factor {
    /// The left singular vectors U, formed only when a projected Jacobian needs them.
    pub fn u(&self) -> Option<DMatrix<f64>> {
        match self.basis.as_ref()? {
            Basis::Tall(qr, ur) => Some(qr.q() * ur),
            Basis::Wide(u) => Some(u.clone()),
        }
    }

    /// Damped step for min ‖A δ + b‖² + λ‖δ‖²: δ = −V diag(σ/(σ²+λ)) g. λ = 0 gives the
    /// rank-truncated Gauss–Newton step. Returns (δ, predicted reduction of ‖·‖²).
    pub fn step(&self, lam: f64, out: &mut DVector<f64>) -> f64 {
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

    /// Least-squares solution of A x = c for the same A when U was kept: x = V Σ⁺ Uᵀ c.
    pub fn solve_with_g(&self, out: &mut DVector<f64>) {
        out.fill(0.0);
        for i in 0..self.s.len() {
            if self.s[i] > self.tol {
                out.axpy(self.g[i] / self.s[i], &self.v.column(i), 1.0);
            }
        }
    }
}

/// Which factorisation the LM step should use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FactorChoice {
    /// Normal equations when the Gram matrix is safely positive definite, SVD otherwise.
    #[default]
    Auto,
    /// Force the normal-equations path (falls back to SVD if Cholesky fails).
    Normal,
    /// Force the rank-revealing SVD path.
    Svd,
}

pub(crate) enum LmFactor {
    Normal {
        ata: DMatrix<f64>,
        g: DVector<f64>,
        refine: bool,
    },
    /// Householder QR of a tall/square, non-rank-deficient Jacobian. The Gauss–Newton step
    /// is a triangular solve; damped retries solve the small Gram system. This avoids the
    /// SVD on the many moderately conditioned square problems where normal equations are
    /// numerically unsafe but an SVD is overkill.
    Qr {
        r: DMatrix<f64>,
        qtb: DVector<f64>,
        rtg: DVector<f64>,
        ata: DMatrix<f64>,
    },
    Svd(Factor),
}

/// Solve `R x = b` for upper-triangular `R` by back substitution; false if a pivot is zero.
fn back_subst(r: &DMatrix<f64>, b: &DVector<f64>, out: &mut DVector<f64>) -> bool {
    let n = r.nrows();
    out.copy_from(b);
    for i in (0..n).rev() {
        let mut s = out[i];
        for j in i + 1..n {
            s -= r[(i, j)] * out[j];
        }
        let d = r[(i, i)];
        if !d.is_finite() || d == 0.0 {
            return false;
        }
        out[i] = s / d;
    }
    true
}

impl LmFactor {
    /// `scale` is the largest scaled column norm and `g` (when supplied) is `Jᵀr` for the
    /// same `a = J`; the LM loop already has both, so the normal path reuses them.
    pub(crate) fn new(
        a: &DMatrix<f64>,
        b: &DVector<f64>,
        choice: FactorChoice,
        scale: f64,
        g: Option<&DVector<f64>>,
    ) -> Option<(f64, Self)> {
        // Tall or square, well-conditioned systems take the normal-equations fast path. The
        // undamped Gram matrix decides the path; LM damping keeps the damped system positive
        // definite, so an accepted Cholesky here is safe for every λ. Wide or ill-conditioned
        // systems keep the SVD step.
        if choice != FactorChoice::Svd && a.nrows() >= a.ncols() && a.ncols() > 0 {
            let ata = gram(a);
            if let Some(chol) = ata.clone().cholesky() {
                let pivots = chol.l_dirty().diagonal();
                let (lo, hi) = (pivots.min(), pivots.max());
                if hi.is_finite() && (choice == FactorChoice::Normal || lo > 1e-2 * hi) {
                    let g = g.cloned().unwrap_or_else(|| a.tr_mul(b));
                    return Some((
                        scale,
                        Self::Normal {
                            ata,
                            g,
                            refine: a.ncols() < 4,
                        },
                    ));
                }
            }
        }
        // Moderately conditioned tall/square systems: keep QR and avoid the SVD. The
        // unpivoted R diagonal is the rank test; below it, a rank-revealing SVD is required.
        if choice != FactorChoice::Svd && a.nrows() >= a.ncols() && a.ncols() > 0 {
            let qr = a.clone().qr();
            let r = qr.r();
            let diag = r.diagonal().abs();
            let (lo, hi) = (diag.min(), diag.max());
            if hi.is_finite() && lo.abs() > 1e-7 * hi {
                let mut qtb = b.clone();
                qr.q_tr_mul(&mut qtb);
                qtb = qtb.rows(0, a.ncols()).into_owned();
                let ata = r.tr_mul(&r);
                let rtg = r.tr_mul(&qtb);
                return Some((scale, Self::Qr { r, qtb, rtg, ata }));
            }
        }
        factor_with(a, b, false, false).map(|f| (scale, Self::Svd(f)))
    }

    pub(crate) fn step(&self, a: &DMatrix<f64>, lambda: f64, out: &mut DVector<f64>) -> f64 {
        match self {
            Self::Svd(factor) => factor.step(lambda, out),
            Self::Qr { r, qtb, rtg, ata } => {
                if lambda <= 0.0 {
                    let mut rhs = qtb.clone();
                    rhs.scale_mut(-1.0);
                    if !back_subst(r, &rhs, out) {
                        out.fill(0.0);
                        return 0.0;
                    }
                    let pred = -rtg.dot(out);
                    if pred.is_finite() {
                        return pred;
                    }
                    out.fill(0.0);
                    return 0.0;
                }
                let mut damped = ata.clone();
                for i in 0..damped.ncols() {
                    damped[(i, i)] += lambda;
                }
                let Some(chol) = damped.cholesky() else {
                    out.fill(0.0);
                    return 0.0;
                };
                out.copy_from(rtg);
                out.scale_mut(-1.0);
                chol.solve_mut(out);
                let pred = -rtg.dot(out) + lambda * out.norm_squared();
                if pred.is_finite() {
                    pred
                } else {
                    out.fill(0.0);
                    0.0
                }
            }
            Self::Normal { ata, g, refine } => {
                let mut damped = ata.clone();
                for i in 0..damped.ncols() {
                    damped[(i, i)] += lambda;
                }
                let Some(chol) = damped.cholesky() else {
                    out.fill(0.0);
                    return 0.0;
                };
                out.copy_from(g);
                out.scale_mut(-1.0);
                chol.solve_mut(out);
                if *refine {
                    // Small fits refine through the original A, not the squared system.
                    let mut r = -a.tr_mul(&(a * &*out)) - g - &*out * lambda;
                    chol.solve_mut(&mut r);
                    *out += r;
                }
                let pred = -g.dot(out) + lambda * out.norm_squared();
                if pred.is_finite() {
                    pred
                } else {
                    out.fill(0.0);
                    0.0
                }
            }
        }
    }

    /// A damped step over `free`, scattered back into the full `out`.
    pub(crate) fn step_free(
        &self,
        a: &DMatrix<f64>,
        lambda: f64,
        free: Option<&[usize]>,
        out: &mut DVector<f64>,
    ) -> f64 {
        let Some(free) = free.filter(|free| free.len() < out.len()) else {
            return self.step(a, lambda, out);
        };
        let mut sub = DVector::zeros(free.len());
        let pred = self.step(a, lambda, &mut sub);
        out.fill(0.0);
        for (k, &j) in free.iter().enumerate() {
            out[j] = sub[k];
        }
        pred
    }
}

/// The projection operator behind a variable-projection factor: the normal equations keep
/// their Cholesky factor, so `J = D − Φ (ΦᵀΦ)⁻¹ Φᵀ D` matches the released fitter exactly.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Projection {
    Normal(Cholesky<f64, Dyn>),
    Svd(Factor, Vec<usize>),
}

type ProjectedFit = (DVector<f64>, Projection);

pub(crate) fn projected_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<ProjectedFit> {
    if let Some((x, chol)) = normal_fit(a, b) {
        return Some((x, Projection::Normal(chol)));
    }
    let fac = factor_with(a, b, true, false)?;
    let mut x = DVector::zeros(a.ncols());
    fac.solve_with_g(&mut x);
    let keep: Vec<_> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
    Some((x, Projection::Svd(fac, keep)))
}

/// Least-squares solution of `a x = b` without the left basis: the same numerical path as
/// [`projected_fit`] for a pure-linear problem. Writes `b − a x` to `residual`.
pub(crate) fn linear_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    residual: &mut DVector<f64>,
) -> Option<DVector<f64>> {
    let x = match normal_fit(a, b) {
        Some((x, _)) => x,
        None => {
            let fac = factor(a, b, false)?;
            let mut x = DVector::zeros(a.ncols());
            fac.solve_with_g(&mut x);
            x
        }
    };
    residual.copy_from(b);
    residual.gemv(-1.0, a, &x, 1.0);
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Form the symmetric Gram matrix once: dot each column pair and mirror it, matching the
/// released fitter instead of computing the full matrix product.
fn gram(a: &DMatrix<f64>) -> DMatrix<f64> {
    let mut g = DMatrix::zeros(a.ncols(), a.ncols());
    for i in 0..a.ncols() {
        for j in i..a.ncols() {
            g[(i, j)] = a.column(i).dot(&a.column(j));
            g[(j, i)] = g[(i, j)];
        }
    }
    g
}

fn normal_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<(DVector<f64>, Cholesky<f64, Dyn>)> {
    if a.ncols() == 0 || a.nrows() <= a.ncols() {
        return None;
    }
    let chol = gram(a).cholesky()?;
    let pivots = chol.l_dirty().diagonal();
    if !pivots.iter().all(|v| v.is_finite()) || pivots.min() <= 1e-5 * pivots.max() {
        return None;
    }
    let g = a.tr_mul(b);
    let mut x = chol.solve(&g);
    // The normal-equations solve is already accurate for a large, well-conditioned system;
    // the two extra gemvs of iterative refinement only matter for small/ill-conditioned ones.
    let well_conditioned = pivots.min() > 1e-3 * pivots.max();
    if a.nrows() >= 64 && well_conditioned {
        return x.iter().all(|v| v.is_finite()).then_some((x, chol));
    }
    // Refine with the residual of the original (unsquared) system, as the released fitter does.
    let mut dr = &g - a.tr_mul(&(a * &x));
    chol.solve_mut(&mut dr);
    x += dr;
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((x, chol))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gn_step_solves_linear_lsq() {
        let a = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]);
        let x_true = DVector::from_vec(vec![0.5, -2.0]);
        let r = &a * &x_true; // residual at 0 for target r: min ‖A δ − r‖ ⇒ δ = x_true
        let f = factor(&a, &(-&r), false).unwrap();
        let mut d = DVector::zeros(2);
        let pred = f.step(0.0, &mut d);
        assert!((&d - &x_true).norm() < 1e-12);
        assert!((pred - r.norm_squared()).abs() < 1e-10);
    }

    #[test]
    fn proportional_columns_recover_the_minimum_norm_solution() {
        let a = DMatrix::from_fn(20, 10, |i, j| ((i + 1) * (j + 1)) as f64);
        let b = DVector::from_element(20, 1.0);
        let fac = factor(&a, &b, true).unwrap();
        let mut x = DVector::zeros(10);
        fac.solve_with_g(&mut x);
        assert_eq!(fac.s.iter().filter(|&&s| s > fac.tol).count(), 1);
        assert!(((&a * &x - &b).norm_squared() - 4.634146341463414).abs() < 1e-12);
        assert!((x[9] - 2100.0 / (2870.0 * 385.0)).abs() < 1e-13);
    }

    #[test]
    fn qr_path_matches_the_regularized_solution() {
        // Third column scaled by 1e-2: cond ~1e2, so the normal-equations pivot test
        // rejects it but the triangular QR solve is safe.
        let a = DMatrix::from_row_slice(
            6,
            3,
            &[
                1.0, 0.0, 0.01, 0.0, 1.0, 0.01, 0.0, 0.0, 0.01, 1.0, 1.0, 0.01, 2.0, -1.0,
                0.01, -1.0, 2.0, 0.01,
            ],
        );
        let b = DVector::from_vec(vec![1.0, -2.0, 0.5, 3.0, 1.5, -0.25]);
        let (_, factor) = LmFactor::new(&a, &b, FactorChoice::Auto, 1.0, None).unwrap();
        assert!(matches!(factor, LmFactor::Qr { .. }), "expected the QR path");

        let ata = a.tr_mul(&a);
        let g = -a.tr_mul(&b);
        let mut step = DVector::zeros(3);
        for lambda in [0.0, 0.25, 10.0] {
            let pred = factor.step(&a, lambda, &mut step);
            let want = (ata.clone() + DMatrix::identity(3, 3) * lambda)
                .lu()
                .solve(&g)
                .unwrap();
            assert!((&step - &want).norm() < 1e-9, "λ={lambda}: {step:?} vs {want:?}");
            let actual = b.norm_squared() - (&a * &step + &b).norm_squared();
            assert!(
                (pred - actual).abs() < 1e-9,
                "λ={lambda}: pred {pred} vs {actual}"
            );
        }
    }

    #[test]
    fn damping_matches_the_regularized_solution() {
        let a = DMatrix::from_row_slice(4, 2, &[1.0, 0.2, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
        let b = DVector::from_vec(vec![1.0, 3.0, 2.0, 4.0]);
        let (_, factor) = LmFactor::new(&a, &b, FactorChoice::Auto, 1.0, None).unwrap();
        assert!(matches!(factor, LmFactor::Normal { .. }));
        let mut step = DVector::zeros(2);
        for lambda in [1e-6, 0.2, 10.0] {
            let pred = factor.step(&a, lambda, &mut step);
            let g = -a.tr_mul(&b);
            let gram = a.tr_mul(&a) + DMatrix::identity(2, 2) * lambda;
            let want = gram.cholesky().unwrap().solve(&g);
            assert!((&step - want).norm() < 1e-12);
            assert!((pred - (b.norm_squared() - (&a * &step + &b).norm_squared())).abs() < 1e-12);
        }
    }
}
