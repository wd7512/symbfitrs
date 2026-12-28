//! Rank-revealing least-squares factorisation: A = U Σ Vᵀ via Householder QR then an
//! SVD of the small triangular factor (tall A), or a direct SVD (wide A).
//!
//! One factorisation serves every damping value λ of a Levenberg–Marquardt iteration
//! (δ(λ) = −V diag(σ/(σ²+λ)) Uᵀb), so rejected steps never refactorise.

use nalgebra::linalg::{Cholesky, QR};
use nalgebra::{DMatrix, DVector, Dyn};

use crate::blocked::{self, Large};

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

pub(crate) fn factor_with(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    want_u: bool,
    verify: bool,
) -> Option<Factor> {
    let (m, n) = a.shape();
    if n == 0 || !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (s, v, g, basis) = if m > n {
        let qr = a.clone().qr();
        let r = qr.r();
        // Values too large to square overflow the QR, and an SVD of what is left never
        // converges. Small fits lose no time there, so only large ones look.
        if n >= LARGE_COLUMNS && !r.iter().all(|v| v.is_finite()) {
            return None;
        }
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
    let tol = smax * (m.max(n) as f64) * RANK_RTOL;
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
        .try_svd_unordered(true, true, SVD_EPS, SVD_MAX_ITERS)?;
    Some((svd.u?, svd.singular_values, svd.v_t?.transpose()))
}

type ThinSvd = (DMatrix<f64>, DVector<f64>, DMatrix<f64>);

fn verified_svd(a: &DMatrix<f64>) -> Option<ThinSvd> {
    if let Some((u, s, v)) = plain_svd(a) {
        let bound = SVD_CHECK_EPS * f64::EPSILON * a.nrows().max(a.ncols()) as f64 * a.amax();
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

/// One-sided Jacobi, slow but accurate. It runs on the rows above rounding of a pivoted QR's R:
/// few when columns are nearly dependent, the case that brings a fit here.
fn jacobi_svd(a: &DMatrix<f64>) -> Option<ThinSvd> {
    let scale = a.amax().max(f64::MIN_POSITIVE);
    let qr = (a / scale).col_piv_qr();
    let r = qr.r();
    let size = a.nrows().max(a.ncols()) as f64;
    let negligible = size * f64::EPSILON.powi(2);
    let counts = |&i: &usize| r.row(i).norm() > size * f64::EPSILON;
    let rows: Vec<_> = (0..r.nrows()).filter(counts).collect();
    let (mut w, n) = (r.select_rows(&rows).transpose(), rows.len());
    let mut v = DMatrix::identity(n, n);
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (x, y) = (w.column(p), w.column(q));
                let (norm_x, norm_y, dot) = (x.norm_squared(), y.norm_squared(), x.dot(&y));
                if norm_x.min(norm_y) <= negligible
                    || dot.abs() <= JACOBI_ORTHO_EPS * f64::EPSILON * norm_x.sqrt() * norm_y.sqrt()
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
            qr.p().inv_permute_rows(&mut w);
            return Some((qr.q().select_columns(&rows) * v, s * scale, w));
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
    /// U of a matrix that is not tall.
    pub(crate) fn wide_basis(&self) -> Option<&DMatrix<f64>> {
        match self.basis.as_ref()? {
            Basis::Wide(u) => Some(u),
            Basis::Tall(..) => None,
        }
    }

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

pub(crate) enum LmFactor {
    /// `cheap`: ill-conditioned, so the SVD was due, but it could not have finished in time.
    Normal {
        ata: DMatrix<f64>,
        g: DVector<f64>,
        cheap: bool,
    },
    Svd(Factor),
}

impl LmFactor {
    pub(crate) fn new(
        a: &DMatrix<f64>,
        b: &DVector<f64>,
        grad: Option<&DVector<f64>>,
        rushed: bool,
    ) -> Option<(f64, Self)> {
        // Tall, well-conditioned systems take the same normal-equations fast path as the
        // released fitter; square and ill-conditioned systems keep the SVD step.
        if a.nrows() > a.ncols() && a.ncols() > 0 {
            let mut ata = if a.ncols() >= LARGE_COLUMNS {
                blocked::gram(a)
            } else {
                gram(a)
            };
            let conditioned = checked_cholesky(ata.clone(), FAST_PATH_PIVOT_RATIO).is_some();
            if conditioned || rushed {
                let g = grad.map_or_else(|| a.tr_mul(b), Clone::clone);
                let smax2 = (0..ata.ncols()).fold(0.0_f64, |m, i| {
                    m.max((0..ata.ncols()).map(|j| ata[(i, j)].abs()).sum())
                });
                if !conditioned {
                    // The normal equations cost a small part of the SVD, and a ridge at their
                    // rounding level keeps them positive definite.
                    let ridge = smax2 * ata.ncols() as f64 * f64::EPSILON;
                    for i in 0..ata.ncols() {
                        ata[(i, i)] += ridge;
                    }
                }
                let cheap = !conditioned;
                return Some((smax2.sqrt(), Self::Normal { ata, g, cheap }));
            }
        }
        // nalgebra's SVD can give up on repeated columns; the verified one does not.
        factor_with(a, b, false, false)
            .or_else(|| factor_with(a, b, false, true))
            .map(|f| (f.smax, Self::Svd(f)))
    }

    pub(crate) fn step(&self, lambda: f64, out: &mut DVector<f64>) -> f64 {
        match self {
            Self::Svd(factor) => factor.step(lambda, out),
            Self::Normal { ata, g, .. } => {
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
        lambda: f64,
        free: Option<&[usize]>,
        out: &mut DVector<f64>,
    ) -> f64 {
        let Some(free) = free.filter(|free| free.len() < out.len()) else {
            return self.step(lambda, out);
        };
        let mut sub = DVector::zeros(free.len());
        let pred = self.step(lambda, &mut sub);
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
    /// [`LARGE_COLUMNS`] or more columns: see [`blocked`].
    Large(Large),
}

type ProjectedFit = (DVector<f64>, Projection);

#[inline(always)]
pub(crate) fn projected_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    nonlinear: usize,
) -> Option<ProjectedFit> {
    // With few nonlinear parameters there is little to project, so the kernels only pay from
    // twice as many columns.
    let n = a.ncols();
    if n >= 2 * LARGE_COLUMNS || n.min(nonlinear) >= LARGE_COLUMNS {
        if let Some((x, large)) = blocked::fit(a, b) {
            return Some((x, Projection::Large(large)));
        }
        // Large and ill-conditioned: `normal_fit` would form AᵀA again only to reject it.
    } else if let Some((x, chol)) = normal_fit(a, b) {
        return Some((x, Projection::Normal(chol)));
    }
    let fac = factor_with(a, b, true, false)?;
    let mut x = DVector::zeros(a.ncols());
    fac.solve_with_g(&mut x);
    let keep: Vec<_> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
    Some((x, Projection::Svd(fac, keep)))
}

/// Whether a column that is not empty is short enough beside `smax` to be dropped for its size.
#[cfg_attr(target_os = "linux", unsafe(link_section = ".text_scaled"))]
#[inline(never)]
pub(crate) fn short_column(a: &DMatrix<f64>, smax: f64) -> bool {
    let short = f64::MIN_POSITIVE..SCALE_GAP * smax;
    a.column_iter().any(|c| short.contains(&c.norm()))
}

/// [`svd_fit`]'s second try for a projection that dropped a column: the fit on columns at length
/// 1 takes its place if it is clearly better. Out of the way of the code that ordinary fits run.
#[cfg_attr(target_os = "linux", unsafe(link_section = ".text_scaled"))]
#[inline(never)]
pub(crate) fn rescale(a: &DMatrix<f64>, b: &DVector<f64>, fit: &mut ProjectedFit) {
    let (x, Projection::Svd(factor, keep)) = fit else {
        return;
    };
    if keep.len() == a.ncols() || !short_column(a, factor.smax) {
        return;
    }
    // A column of zeros can't help, so an infinite size makes its parameter 0.
    let norm = |j| Some(a.column(j).norm()).filter(|s| *s > 0.0);
    let size = DVector::from_fn(a.ncols(), |j, _| norm(j).unwrap_or(f64::INFINITY));
    let unit = DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] / size[j]);
    let Some(scaled) = factor_with(&unit, b, true, true) else {
        return;
    };
    let mut y = DVector::zeros(a.ncols());
    scaled.solve_with_g(&mut y);
    y.component_div_assign(&size);
    let miss = |x: &DVector<f64>| (a * x - b).norm();
    if miss(&y) < SCALE_GAIN * miss(x) - SCALE_NOISE * b.norm() {
        *keep = (0..scaled.s.len())
            .filter(|&i| scaled.s[i] > scaled.tol)
            .collect();
        (*x, *factor) = (y, scaled);
    }
}

/// Least-squares solution of `a x = b` without the left basis: the same numerical path as
/// [`projected_fit`] for a pure-linear problem. Writes `b − a x` to `residual`.
pub(crate) fn linear_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    residual: &mut DVector<f64>,
) -> Option<DVector<f64>> {
    let x = normal_fit(a, b).map(|(x, _)| x).or_else(|| svd_fit(a, b))?;
    residual.copy_from(b);
    residual.gemv(-1.0, a, &x, 1.0);
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Minimum-norm solution. A column much smaller than the others looks like rank deficiency and is
/// dropped, so then solve again with every column scaled to length 1, and take that answer if it
/// clearly fits better.
fn svd_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>> {
    let (mut x, factor) = (DVector::zeros(a.ncols()), factor(a, b, false)?);
    factor.solve_with_g(&mut x);
    // A column of zeros can't help, so an infinite size makes its parameter 0.
    let norm = |j| Some(a.column(j).norm()).filter(|s| *s > 0.0);
    let size = DVector::from_fn(a.ncols(), |j, _| norm(j).unwrap_or(f64::INFINITY));
    if size.min() < SCALE_GAP * factor.smax {
        let unit = DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] / size[j]);
        let miss = |x: &DVector<f64>| (a * x - b).norm();
        let enough = SCALE_GAIN * miss(&x) - SCALE_NOISE * b.norm();
        let scaled = svd_fit(&unit, b).map(|y| y.component_div(&size));
        return scaled.filter(|y| miss(y) < enough).or(Some(x));
    }
    Some(x)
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

// Scan the Cholesky diagonal in place instead of allocating a pivot vector per fit step.
pub(crate) fn checked_cholesky(gram: DMatrix<f64>, ratio: f64) -> Option<Cholesky<f64, Dyn>> {
    let chol = gram.cholesky()?;
    let l = chol.l_dirty();
    let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
    for i in 0..l.nrows() {
        let pivot = l[(i, i)];
        if !pivot.is_finite() {
            return None;
        }
        lo = lo.min(pivot);
        hi = hi.max(pivot);
    }
    (lo > ratio * hi).then_some(chol)
}

fn normal_fit(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<(DVector<f64>, Cholesky<f64, Dyn>)> {
    if a.ncols() == 0 || a.nrows() <= a.ncols() {
        return None;
    }
    let chol = checked_cholesky(gram(a), NORMAL_PIVOT_RATIO)?;
    let g = a.tr_mul(b);
    let mut x = chol.solve(&g);
    // Refine with the residual of the original (unsquared) system, as the released fitter does.
    let mut dr = a.tr_mul(&(a * &x));
    for (entry, &gradient) in dr.iter_mut().zip(g.iter()) {
        *entry = gradient - *entry;
    }
    chol.solve_mut(&mut dr);
    x += dr;
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some((x, chol))
}

// Imported here, after all production code, so that adding it moves no production line:
// panic locations, and so the build hash, stay unchanged.
use crate::constants::LARGE_COLUMNS;
use crate::constants::{
    FAST_PATH_PIVOT_RATIO, JACOBI_MAX_SWEEPS, JACOBI_ORTHO_EPS, NORMAL_PIVOT_RATIO, RANK_RTOL,
    SCALE_GAIN, SCALE_GAP, SCALE_NOISE, SVD_CHECK_EPS, SVD_EPS, SVD_MAX_ITERS,
};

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
    fn jacobi_works_on_the_rows_that_count_only() {
        // cos(jx) on [0, 1]: nearly dependent columns, on which nalgebra's own SVD is wrong.
        let a = DMatrix::from_fn(400, 99, |i, j| (j as f64 * i as f64 / 399.0).cos());
        let (u, s, v) = jacobi_svd(&a).unwrap();
        assert!(s.len() < 60, "{}", s.len());
        assert!((&u * DMatrix::from_diagonal(&s) * v.transpose() - &a).amax() < 1e-13);
        for basis in [&u, &v] {
            let gram = basis.tr_mul(basis);
            let count = (0..s.len()).filter(|&i| s[i] > 1e-12 * s.max());
            assert!(count
                .into_iter()
                .all(|i| (gram[(i, i)] - 1.0).abs() < 1e-12));
        }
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
    fn damping_matches_the_regularized_solution() {
        let a = DMatrix::from_row_slice(4, 2, &[1.0, 0.2, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
        let b = DVector::from_vec(vec![1.0, 3.0, 2.0, 4.0]);
        let (_, factor) = LmFactor::new(&a, &b, None, false).unwrap();
        assert!(matches!(factor, LmFactor::Normal { .. }));
        let mut step = DVector::zeros(2);
        for lambda in [1e-6, 0.2, 10.0] {
            let pred = factor.step(lambda, &mut step);
            let g = -a.tr_mul(&b);
            let gram = a.tr_mul(&a) + DMatrix::identity(2, 2) * lambda;
            let want = gram.cholesky().unwrap().solve(&g);
            assert!((&step - want).norm() < 1e-12);
            assert!((pred - (b.norm_squared() - (&a * &step + &b).norm_squared())).abs() < 1e-12);
        }
    }

    #[test]
    fn a_rushed_step_on_equal_columns_needs_no_svd() {
        let a = DMatrix::from_fn(40, 3, |i, j| ((j / 2) * i) as f64 + 1.0);
        let b = DVector::from_element(40, 1.0);
        let (_, factor) = LmFactor::new(&a, &b, None, true).unwrap();
        assert!(matches!(factor, LmFactor::Normal { cheap: true, .. }));
        let mut step = DVector::zeros(3);
        assert!(factor.step(0.0, &mut step) > 0.0 && step.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_large_basis_is_given_up_only_when_the_qr_overflows() {
        let a = DMatrix::from_fn(200, 80, |i, j| ((i * j) as f64 / 97.0).sin());
        let b = DVector::from_element(200, 1.0);
        assert!(factor(&(&a * 1e100), &b, false).is_some());
        assert!(factor(&(&a * 1e290), &b, false).is_none());
    }

    #[test]
    fn repeated_columns_go_to_the_svd() {
        let a = DMatrix::from_fn(200, 80, |i, j| ((i * (j % 3 + 1)) as f64 / 200.0).sin());
        let (_, projection) = projected_fit(&a, &DVector::from_element(200, 1.0), 80).unwrap();
        assert!(matches!(projection, Projection::Svd(..)));
    }

    #[test]
    fn large_low_rank_projection_matches_the_svd() {
        // 80 decaying exponentials: numerical rank near ten, far below the column count.
        let a = DMatrix::from_fn(320, 80, |i, j| {
            (-(i as f64 / 319.0) * (1.0 + j as f64 / 16.0)).exp()
        });
        let b = DVector::from_fn(320, |i, _| (i as f64 / 50.0).sin());
        let (x, large) = blocked::fit(&a, &b).unwrap();
        let fac = factor(&a, &b, false).unwrap();
        let mut want = DVector::zeros(80);
        fac.solve_with_g(&mut want);
        assert!(matches!(large, Large::LowRank(ref u) if u.ncols() < 20));
        assert!(((&a * &x - &b).norm() - (&a * &want - &b).norm()).abs() < 1e-9);
        assert!(x.norm() < 2.0 * want.norm());
    }

    #[test]
    fn full_rank_columns_are_not_compressed() {
        let a = DMatrix::from_fn(320, 80, |i, j| if i % 80 == j { 1.0 } else { 0.0 });
        assert!(blocked::compress(&a, 1e-12, 20).is_none());
    }

    #[test]
    fn compressed_basis_stays_orthonormal_at_the_noise_floor() {
        // Exponentials and a constant: pivots near the cut-off are mostly rounding.
        let a = DMatrix::from_fn(1500, 151, |i, j| {
            let x = 1.3 * i as f64 / 1499.0;
            let rate = 0.15 * 60.0_f64.powf((j * 67 % 150) as f64 / 149.0);
            if j == 150 {
                1.0
            } else {
                (-rate * x).exp()
            }
        });
        let (q, _) = blocked::compress(&a, 40.0 * 8.0 * f64::EPSILON, 37).unwrap();
        let gram = q.transpose() * &q;
        assert!((gram - DMatrix::identity(q.ncols(), q.ncols())).amax() < 1e-8);
    }

    #[test]
    fn an_svd_that_cannot_finish_in_time_is_recognised() {
        let minute = crate::tracker::Tracker::new(60_000.0, 1.0);
        let instant = crate::tracker::Tracker::new(5.0, 1.0);
        assert!(blocked::svd_overruns(20_800, 2_600, &minute));
        assert!(!blocked::svd_overruns(8_000, 1_000, &minute));
        assert!(!blocked::svd_overruns(100_000, 200, &instant));
    }
}
