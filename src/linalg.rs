//! Rank-revealing least-squares factorisation: A = U Σ Vᵀ via Householder QR then an
//! SVD of the small triangular factor (tall A), or a direct SVD (wide A).
//!
//! One factorisation serves every damping value λ of a Levenberg–Marquardt iteration
//! (δ(λ) = −V diag(σ/(σ²+λ)) Uᵀb), so rejected steps never refactorise.

use nalgebra::{DMatrix, DVector};

pub struct Factor {
    /// singular values (any order)
    pub s: DVector<f64>,
    /// right singular vectors as columns, n × r
    pub v: DMatrix<f64>,
    /// Uᵀ b
    pub g: DVector<f64>,
    /// left singular vectors, m × r (only if requested)
    pub u: Option<DMatrix<f64>>,
    pub smax: f64,
    /// singular values ≤ tol are treated as zero (rank truncation)
    pub tol: f64,
}

pub fn factor(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool) -> Option<Factor> {
    let (m, n) = a.shape();
    if n == 0 || !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (s, v, g, u) = if m > n {
        let qr = a.clone().qr();
        let r = qr.r();
        let mut qtb = b.clone();
        qr.q_tr_mul(&mut qtb);
        let (ur, s, v) = verified_svd(&r)?;
        let g = ur.tr_mul(&qtb.rows(0, n));
        let u = if want_u { Some(qr.q() * &ur) } else { None };
        (s, v, g, u)
    } else {
        let (u, s, v) = verified_svd(a)?;
        let g = u.tr_mul(b);
        (s, v, g, want_u.then_some(u))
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
        u,
        smax,
        tol,
    })
}

type ThinSvd = (DMatrix<f64>, DVector<f64>, DMatrix<f64>);

fn verified_svd(a: &DMatrix<f64>) -> Option<ThinSvd> {
    if a.shape() == (1, 1) {
        let entry = a[(0, 0)];
        let u = DMatrix::from_element(1, 1, entry.signum());
        let s = DVector::from_element(1, entry.abs());
        return Some((u, s, DMatrix::identity(1, 1)));
    }
    if let Some(svd) = a
        .clone()
        .try_svd_unordered(true, true, f64::EPSILON, 10_000)
    {
        let (u, s, v) = (svd.u?, svd.singular_values, svd.v_t?.transpose());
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

    pub fn rank(&self) -> usize {
        self.s.iter().filter(|&&s| s > self.tol).count()
    }
}

pub(crate) enum LmFactor {
    Normal(DMatrix<f64>, DVector<f64>),
    Qr(DMatrix<f64>, DVector<f64>),
    Svd(Factor),
}

impl LmFactor {
    pub(crate) fn new(
        a: &DMatrix<f64>,
        b: &DVector<f64>,
        gradient: DVector<f64>,
        seed: bool,
    ) -> Option<(f64, Self)> {
        if a.ncols() > 0 && a.nrows() > a.ncols() {
            let mut gram = DMatrix::zeros(a.ncols(), a.ncols());
            gram_into(a, gram.as_mut_slice());
            if let Some(chol) = gram.clone().cholesky() {
                let pivots = chol.l_dirty().diagonal();
                if pivots.max().is_finite() && pivots.min() > 1e-2 * pivots.max() {
                    let scale = gram
                        .row_iter()
                        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
                        .fold(0.0, f64::max)
                        .sqrt();
                    return Some((scale, Self::Normal(gram, gradient)));
                }
            }
        }
        if a.nrows() >= a.ncols() && a.ncols() > 0 {
            let qr = a.clone().qr();
            let r = qr.r();
            let pivots = r.diagonal().abs();
            let largest = pivots.max();
            if largest.is_finite() && pivots.min() > 1e-2 * largest {
                let mut qtb = b.clone();
                qr.q_tr_mul(&mut qtb);
                // Preserve the SVD solver's spectral scale when starting the damping sequence.
                let scale = if seed {
                    let svd = r
                        .clone()
                        .try_svd_unordered(false, false, f64::EPSILON, 10_000)?;
                    svd.singular_values.max()
                } else {
                    largest
                };
                return Some((scale, Self::Qr(r, qtb.rows(0, a.ncols()).into_owned())));
            }
        }
        factor(a, b, false).map(|f| (f.smax, Self::Svd(f)))
    }

    pub(crate) fn step(&self, a: &DMatrix<f64>, lambda: f64, out: &mut DVector<f64>) -> f64 {
        match self {
            Self::Normal(gram, gradient) => {
                let mut damped = gram.clone();
                for i in 0..damped.ncols() {
                    damped[(i, i)] += lambda;
                }
                let Some(chol) = damped.cholesky() else {
                    out.fill(0.0);
                    return 0.0;
                };
                out.copy_from(gradient);
                out.scale_mut(-1.0);
                chol.solve_mut(out);
                if a.ncols() < 4 {
                    let mut correction = -gradient - a.tr_mul(&(a * &*out)) - &*out * lambda;
                    chol.solve_mut(&mut correction);
                    *out += correction;
                }
                -gradient.dot(out) + lambda * out.norm_squared()
            }
            Self::Svd(factor) => factor.step(lambda, out),
            Self::Qr(r, qtb) => {
                qrsolv(r.clone(), qtb, lambda.sqrt(), out);
                let delta = r * &*out;
                -2.0 * delta.dot(qtb) - delta.norm_squared()
            }
        }
    }
}

fn qrsolv(mut r: DMatrix<f64>, qtb: &DVector<f64>, damping: f64, out: &mut DVector<f64>) {
    out.copy_from(qtb);
    out.scale_mut(-1.0);
    let n = r.ncols();
    let mut row = DVector::zeros(n);
    for k in 0..n {
        row.fill(0.0);
        row[k] = damping;
        let mut rhs = 0.0;
        for i in k..n {
            let diagonal = r[(i, i)];
            let norm = diagonal.hypot(row[i]);
            let (c, s) = (diagonal / norm, row[i] / norm);
            for j in i..n {
                (r[(i, j)], row[j]) = (c * r[(i, j)] + s * row[j], c * row[j] - s * r[(i, j)]);
            }
            (out[i], rhs) = (c * out[i] + s * rhs, c * rhs - s * out[i]);
        }
    }
    r.solve_upper_triangular_mut(out);
}

type ProjectedFit = (DVector<f64>, DMatrix<f64>, Option<DMatrix<f64>>);

pub(crate) fn projected_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    residual: &mut DVector<f64>,
) -> Option<ProjectedFit> {
    if let Some((x, u)) = normal_fit(a, b, residual) {
        return Some((x, u, None));
    }
    let mut fac = factor(a, b, true)?;
    let mut x = DVector::zeros(a.ncols());
    fac.solve_with_g(&mut x);
    let u = fac.u.take()?;
    let keep: Vec<_> = (0..fac.s.len()).filter(|&i| fac.s[i] > fac.tol).collect();
    let determined = (keep.len() < a.nrows().min(a.ncols())).then(|| fac.v.select_columns(&keep));
    Some((
        x,
        if keep.len() == u.ncols() {
            u
        } else {
            u.select_columns(&keep)
        },
        determined,
    ))
}

fn gram_into(a: &DMatrix<f64>, gram: &mut [f64]) {
    let n = a.ncols();
    for j in 0..n {
        for i in j..n {
            let value = a.column(i).dot(&a.column(j));
            gram[j * n + i] = value;
            gram[i * n + j] = value;
        }
    }
}

fn normal_fit(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    residual: &mut DVector<f64>,
) -> Option<(DVector<f64>, DMatrix<f64>)> {
    let (m, n) = a.shape();
    if n == 0 || m < 2 * n || n > 16 {
        return None;
    }
    let mut gram = [0.0; 16 * 16];
    gram_into(a, &mut gram);
    let chol = DMatrix::from_column_slice(n, n, &gram[..n * n]).cholesky()?;
    let l = chol.l_dirty();
    let pivots = l.diagonal();
    if !pivots.iter().all(|v| v.is_finite()) || pivots.min() <= 1e-5 * pivots.max() {
        return None;
    }
    let mut x = chol.solve(&a.tr_mul(b));
    residual.copy_from(b);
    residual.gemv(-1.0, a, &x, 1.0);
    x += chol.solve(&a.tr_mul(residual));
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    // U = A L⁻ᵀ, so the existing orthogonal projection can use either factorisation.
    let mut u = a.clone();
    for j in 0..n {
        for k in 0..j {
            let (mut dst, src) = u.columns_range_pair_mut(j, k);
            dst.axpy(-l[(j, k)], &src, 1.0);
        }
        u.column_mut(j).scale_mut(l[(j, j)].recip());
    }
    Some((x, u))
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
        assert_eq!(fac.rank(), 1);
        assert!(((&a * &x - &b).norm_squared() - 4.634146341463414).abs() < 1e-12);
        assert!((x[9] - 2100.0 / (2870.0 * 385.0)).abs() < 1e-13);
    }

    #[test]
    fn guarded_tall_lm_matches_damped_least_squares_and_falls_back() {
        let mut a = DMatrix::from_fn(80, 32, |i, j| {
            if i % 32 == j {
                1.0
            } else {
                0.01 * ((i + j) as f64).sin()
            }
        });
        let b = DVector::from_fn(80, |i, _| (i as f64).cos());
        let (_, normal) = LmFactor::new(&a, &b, a.tr_mul(&b), true).unwrap();
        assert!(matches!(normal, LmFactor::Normal(..)));
        let mut step = DVector::zeros(32);
        for lambda in [1e-6, 0.2, 10.0] {
            let pred = normal.step(&a, lambda, &mut step);
            let expected = factor(&a, &b, false).unwrap();
            let mut reference = DVector::zeros(32);
            expected.step(lambda, &mut reference);
            assert!((&step - reference).norm() < 1e-10);
            assert!((pred - (b.norm_squared() - (&a * &step + &b).norm_squared())).abs() < 1e-10);
        }
        a.set_column(31, &a.column(0).into_owned());
        let (_, rank_deficient) = LmFactor::new(&a, &b, a.tr_mul(&b), true).unwrap();
        assert!(matches!(rank_deficient, LmFactor::Svd(..)));
    }

    #[test]
    fn qr_damping_matches_the_regularized_solution() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.2, 1.0, 2.0]);
        let b = DVector::from_vec(vec![1.0, 3.0]);
        let (_, factor) = LmFactor::new(&a, &b, a.tr_mul(&b), true).unwrap();
        assert!(matches!(factor, LmFactor::Qr(..)));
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
