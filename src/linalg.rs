//! Rank-revealing least-squares factorisation: A = U Σ Vᵀ via Householder QR then an
//! SVD of the small triangular factor (tall A), or a direct SVD (wide A).
//!
//! One factorisation serves every damping value λ of a Levenberg–Marquardt iteration
//! (δ(λ) = −V diag(σ/(σ²+λ)) Uᵀb), so rejected steps never refactorise.

use nalgebra::linalg::{Cholesky, QR};
use nalgebra::{DMatrix, DVector, DVectorView, DVectorViewMut, Dyn};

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
            plain_svd_owned(r)?
        };
        let g = ur.tr_mul(&qtb.rows(0, n));
        let basis = want_u.then_some(Basis::Tall(qr, ur));
        (s, v, g, basis)
    } else {
        let (u, s, v) = if verify {
            verified_svd(a)?
        } else {
            plain_svd_owned(a.clone())?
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
    plain_svd_owned(a.clone())
}

fn plain_svd_owned(a: DMatrix<f64>) -> Option<ThinSvd> {
    let svd = a.try_svd_unordered(true, true, SVD_EPS, SVD_MAX_ITERS)?;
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

    /// Solve (AᵀA + λI) x = rhs spectrally over the kept singular values:
    /// x = V diag(1/(σ²+λ)) Vᵀ rhs. Used as the f32 factor's correction solve
    /// in mixed-precision refinement, where rhs is a parameter-space residual.
    #[cfg(feature = "mixedprec-refine")]
    fn solve_damped(&self, rhs: &DVector<f64>, lambda: f64, out: &mut DVector<f64>) {
        out.fill(0.0);
        for i in 0..self.s.len() {
            let s = self.s[i];
            if s <= self.tol {
                continue;
            }
            let denom = s * s + lambda;
            if !(denom > 0.0 && denom.is_finite()) {
                continue;
            }
            let coef = self.v.column(i).dot(rhs) / denom;
            if coef.is_finite() {
                out.axpy(coef, &self.v.column(i), 1.0);
            }
        }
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

thread_local! {
    /// Recycled `A * x` workspace for refinement residuals (`normal_fit`, Normal
    /// step). The buffer only grows to the largest row count fitted on this
    /// thread. Borrows are never held across a nested fit (no callbacks run
    /// inside the kernels), so a plain `RefCell` suffices.
    static REFINE_TMP: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn with_refine_tmp<R>(m: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    REFINE_TMP.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < m {
            buf.resize(m, 0.0);
        }
        f(&mut buf[..m])
    })
}

/// L-diagonal (min, max) for `n <= 4`, replicating `Cholesky::new`'s in-place
/// column-axpy algorithm on a stack copy: for each column `j`, subtract
/// `A[j,k] * L[:,k]` rows `j..` for `k < j`, then sqrt the diagonal and divide
/// the column below it. Returns `None` exactly where nalgebra's `new` does
/// (diagonal zero, negative, or NaN). Bit-exactness vs nalgebra is unit-tested.
fn small_chol_diag(ata: &DMatrix<f64>) -> Option<(f64, f64)> {
    let n = ata.ncols();
    debug_assert!((1..=4).contains(&n));
    let mut m = [0.0f64; 16];
    m[..n * n].copy_from_slice(ata.as_slice());
    let idx = |i: usize, j: usize| j * n + i;
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for j in 0..n {
        for k in 0..j {
            let factor = -m[idx(j, k)];
            for i in j..n {
                m[idx(i, j)] += factor * m[idx(i, k)];
            }
        }
        let diag = m[idx(j, j)];
        if diag.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let denom = diag.sqrt();
        m[idx(j, j)] = denom;
        for i in (j + 1)..n {
            m[idx(i, j)] /= denom;
        }
        lo = lo.min(denom);
        hi = hi.max(denom);
    }
    Some((lo, hi))
}

/// Reusable work buffers for the Normal step (`step` takes `&self`, hence interior
/// mutability). Seeded once per factor; a trial then allocates nothing.
#[derive(Default)]
pub(crate) struct NormalScratch {
    /// Damped-matrix buffer, recycled through the Cholesky factor's storage.
    damped: DMatrix<f64>,
    /// `A * out` workspace for the refinement residual.
    tmp: DVector<f64>,
    /// `Aᵀ tmp` workspace; after the correction solve it holds the correction.
    r: DVector<f64>,
    /// Gradient storage for the small-`n` variant, where the factor's `g` field
    /// is empty and this buffer holds `Aᵀb` (`n <= 4`, so no allocation).
    gbuf: [f64; 4],
}

pub(crate) enum LmFactor {
    Normal {
        ata: DMatrix<f64>,
        g: DVector<f64>,
        refine: bool,
        scratch: std::cell::RefCell<NormalScratch>,
    },
    /// Mixed-precision normal equations (exploration, `mixedprec` feature):
    /// Gram + Cholesky in f32, gradient kept in f64 for the predicted reduction.
    #[cfg(feature = "mixedprec")]
    Normal32 {
        ata: DMatrix<f32>,
        g: DVector<f64>,
    },
    /// f32 SVD factor carrying the true f64 gradient Aᵀb, for one refinement pass.
    #[cfg(feature = "mixedprec-refine")]
    Svd32 {
        factor: Factor,
        grad: DVector<f64>,
    },
    Svd(Factor),
}

#[cfg(feature = "mixedprec")]
fn gram_f32(a: &DMatrix<f64>) -> DMatrix<f32> {
    let cast = |v: f64| v as f32;
    let mut g = DMatrix::<f32>::zeros(a.ncols(), a.ncols());
    for i in 0..a.ncols() {
        for j in i..a.ncols() {
            let s: f32 = a
                .column(i)
                .iter()
                .zip(a.column(j).iter())
                .map(|(&x, &y)| cast(x) * cast(y))
                .sum();
            g[(i, j)] = s;
            g[(j, i)] = s;
        }
    }
    g
}

#[cfg(feature = "mixedprec")]
fn normal32_try(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    grad: Option<&DVector<f64>>,
) -> Option<(f64, LmFactor)> {
    let ata = gram_f32(a);
    let chol = ata.clone().cholesky()?;
    let pivots = chol.l_dirty().diagonal();
    let (lo, hi) = (
        pivots.iter().cloned().fold(f32::INFINITY, f32::min) as f64,
        pivots.iter().cloned().fold(0.0f32, f32::max) as f64,
    );
    if !(hi.is_finite() && lo > FAST_PATH_PIVOT_RATIO * hi) {
        return None;
    }
    let g = grad.map_or_else(|| a.tr_mul(b), Clone::clone);
    if !g.iter().all(|v| v.is_finite()) {
        return None;
    }
    let smax2 = (0..ata.ncols()).fold(0.0f64, |m, i| {
        m.max((0..ata.ncols()).map(|j| ata[(i, j)].abs() as f64).sum())
    });
    Some((smax2.sqrt(), LmFactor::Normal32 { ata, g }))
}

/// f32 QR -> SVD factorisation for the LM step only (`want_u` false callers).
/// Singular values come back cast to f64; the rank tolerance uses f32::EPSILON
/// because f32 singular values below ~1e-7 * smax are noise.
#[cfg(feature = "mixedprec")]
fn factor32(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<Factor> {
    let (m, n) = a.shape();
    if n == 0 || !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return None;
    }
    let a32 = DMatrix::<f32>::from_fn(m, n, |i, j| a[(i, j)] as f32);
    let b32 = DVector::from_iterator(m, b.iter().map(|&x| x as f32));
    let cast_v =
        |v: &DMatrix<f32>| DMatrix::<f64>::from_fn(v.nrows(), v.ncols(), |i, j| v[(i, j)] as f64);
    let (s32, v32, g32): (DVector<f32>, DMatrix<f32>, DVector<f32>) = if m > n {
        let qr = a32.clone().qr();
        let r = qr.r();
        let svd = r.try_svd_unordered(true, true, f32::EPSILON, SVD_MAX_ITERS)?;
        let (u_r, v_t) = (svd.u?, svd.v_t?);
        let mut qtb = b32.clone();
        qr.q_tr_mul(&mut qtb);
        let g = u_r.tr_mul(&qtb.rows(0, n));
        (svd.singular_values, v_t.transpose(), g)
    } else {
        let svd = a32.try_svd_unordered(true, true, f32::EPSILON, SVD_MAX_ITERS)?;
        let g = svd.u.as_ref()?.tr_mul(&b32);
        (svd.singular_values, svd.v_t?.transpose(), g)
    };
    let s = DVector::from_iterator(s32.len(), s32.iter().map(|&x| x as f64));
    if !s.iter().all(|v| v.is_finite()) {
        return None;
    }
    let smax = s.iter().cloned().fold(0.0, f64::max);
    let tol = smax * (m.max(n) as f64) * (f32::EPSILON as f64);
    Some(Factor {
        s,
        v: cast_v(&v32),
        g: DVector::from_iterator(g32.len(), g32.iter().map(|&x| x as f64)),
        basis: None,
        smax,
        tol,
    })
}

impl LmFactor {
    // Factorisation dispatch (normal fast path, mixed-precision fallbacks, SVD) sharing a/b/grad.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(
        a: &DMatrix<f64>,
        b: &DVector<f64>,
        grad: Option<&DVector<f64>>,
    ) -> Option<(f64, Self)> {
        // Tall, well-conditioned systems take the same normal-equations fast path as the
        // released fitter; square and ill-conditioned systems keep the SVD step.
        // `square-normal` (prototype) additionally tries square systems: the
        // same Gram/Cholesky/pivot guard, falling through to the SVD below on
        // any failure. Square factors keep `refine` set (see the returns
        // below): rank-deficient square systems (Powell-singular class) are
        // exactly where the correction through the original A matters, and
        // its cost is O(n^2) against the O(n^3) factorisation.
        #[cfg(feature = "square-normal")]
        let square = a.nrows() == a.ncols();
        #[cfg(not(feature = "square-normal"))]
        let square = false;
        #[cfg(feature = "mixedprec")]
        if a.nrows() > a.ncols() && a.ncols() > 0 {
            if let Some(v) = normal32_try(a, b, grad) {
                return Some(v);
            }
        }
        if (a.nrows() > a.ncols() || square) && a.ncols() > 0 {
            let ata = gram(a);
            let n = ata.ncols();
            // Pivot-ratio decision. Small systems (the p=3-4 fit class) take the
            // stack Cholesky above (no clone, no nalgebra call) and seed the
            // step scratch lazily; larger systems keep the factored buffer as
            // the step scratch, contents overwritten by copy_from in `step`.
            let (piv, seed) = if n <= 4 {
                (small_chol_diag(&ata), DMatrix::default())
            } else {
                match ata.clone().cholesky() {
                    Some(chol) => {
                        let pivots = chol.l_dirty().diagonal();
                        let pr = (pivots.min(), pivots.max());
                        (Some(pr), chol.unpack_dirty())
                    }
                    None => (None, DMatrix::default()),
                }
            };
            if let Some((lo, hi)) = piv {
                if hi.is_finite() && lo > FAST_PATH_PIVOT_RATIO * hi {
                    let smax2 = (0..ata.ncols()).fold(0.0_f64, |m, i| {
                        m.max((0..ata.ncols()).map(|j| ata[(i, j)].abs()).sum())
                    });
                    if n <= 4 {
                        // Gradient in the scratch stack buffer; the factor's `g`
                        // stays empty, which `step` reads as the small variant.
                        let mut scratch = NormalScratch {
                            damped: seed,
                            ..Default::default()
                        };
                        match grad {
                            Some(g) => scratch.gbuf[..n].copy_from_slice(g.as_slice()),
                            None => {
                                let mut gv = DVectorViewMut::from_slice(&mut scratch.gbuf[..n], n);
                                a.tr_mul_to(b, &mut gv);
                            }
                        }
                        return Some((
                            smax2.sqrt(),
                            Self::Normal {
                                ata,
                                g: DVector::default(),
                                refine: n < 4 || square,
                                scratch: std::cell::RefCell::new(scratch),
                            },
                        ));
                    }
                    let g = grad.map_or_else(|| a.tr_mul(b), Clone::clone);
                    return Some((
                        smax2.sqrt(),
                        Self::Normal {
                            ata,
                            g,
                            refine: n < 4 || square,
                            scratch: std::cell::RefCell::new(NormalScratch {
                                damped: seed,
                                ..Default::default()
                            }),
                        },
                    ));
                }
            }
        }
        #[cfg(feature = "mixedprec")]
        if let Some(f) = factor32(a, b) {
            let smax = f.smax;
            #[cfg(feature = "mixedprec-refine")]
            {
                let g = grad.map_or_else(|| a.tr_mul(b), Clone::clone);
                if g.iter().all(|v| v.is_finite()) {
                    return Some((smax, Self::Svd32 { factor: f, grad: g }));
                }
            }
            return Some((smax, Self::Svd(f)));
        }
        factor_with(a, b, false, false).map(|f| (f.smax, Self::Svd(f)))
    }

    // Per-variant step dispatch mirroring LmFactor variants; the Normal arm is the recycled-buffer solve.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn step(&self, a: &DMatrix<f64>, lambda: f64, out: &mut DVector<f64>) -> f64 {
        match self {
            Self::Svd(factor) => factor.step(lambda, out),
            #[cfg(feature = "mixedprec-refine")]
            Self::Svd32 { factor, grad } => {
                factor.step(lambda, out);
                if a.ncols() == out.len() {
                    // One refinement pass: residual of the damped normal equations in
                    // f64 through the original A and the true gradient, correction
                    // through the same (f32-derived) spectral factor.
                    let mut r = a.tr_mul(&(a * &*out));
                    for ((entry, &gradient), &step) in r.iter_mut().zip(grad.iter()).zip(out.iter())
                    {
                        *entry = (-*entry - gradient) - step * lambda;
                    }
                    let mut corr = DVector::zeros(out.len());
                    factor.solve_damped(&r, lambda, &mut corr);
                    *out += corr;
                }
                let pred = -grad.dot(out) + lambda * out.norm_squared();
                if pred.is_finite() {
                    pred
                } else {
                    out.fill(0.0);
                    0.0
                }
            }
            #[cfg(feature = "mixedprec")]
            Self::Normal32 { ata, g } => {
                let mut damped = ata.clone();
                for i in 0..damped.ncols() {
                    damped[(i, i)] += lambda as f32;
                }
                let Some(chol) = damped.cholesky() else {
                    out.fill(0.0);
                    return 0.0;
                };
                let mut rhs = DVector::from_iterator(g.len(), g.iter().map(|&x| -(x as f32)));
                chol.solve_mut(&mut rhs);
                for i in 0..out.len() {
                    out[i] = rhs[i] as f64;
                }
                #[cfg(feature = "mixedprec-refine")]
                if a.ncols() == out.len() {
                    // One iterative-refinement pass in f64 through the original A,
                    // mirroring the small-fit `refine` below: residual
                    // -g - (AᵀA δ + λδ), correction from the same f32 factor.
                    let mut r = a.tr_mul(&(a * &*out));
                    for ((entry, &gradient), &step) in r.iter_mut().zip(g.iter()).zip(out.iter()) {
                        *entry = (-*entry - gradient) - step * lambda;
                    }
                    let mut r32 = DVector::from_iterator(r.len(), r.iter().map(|&x| x as f32));
                    chol.solve_mut(&mut r32);
                    for i in 0..out.len() {
                        out[i] += r32[i] as f64;
                    }
                }
                let pred = -g.dot(out) + lambda * out.norm_squared();
                if pred.is_finite() {
                    pred
                } else {
                    out.fill(0.0);
                    0.0
                }
            }
            Self::Normal {
                ata,
                g,
                refine,
                scratch,
            } => {
                // Same arithmetic as the allocating version, in recycled buffers:
                // copy ata, add lambda to the diagonal, factor, solve, refine.
                let mut sc = std::mem::take(&mut *scratch.borrow_mut());
                if sc.damped.shape() != ata.shape() {
                    sc.damped = ata.clone();
                } else {
                    sc.damped.copy_from(ata);
                }
                for i in 0..sc.damped.ncols() {
                    sc.damped[(i, i)] += lambda;
                }
                let Some(chol) = std::mem::take(&mut sc.damped).cholesky() else {
                    *scratch.borrow_mut() = sc;
                    out.fill(0.0);
                    return 0.0;
                };
                let n = ata.ncols();
                // Empty `g` marks the small variant: the gradient lives in
                // `sc.gbuf`. Its dot below is a plain sequential sum, which is
                // exactly nalgebra's Dyn `dotx` order for `n < 8` (the eight
                // accumulators stay zero and the tail runs in index order).
                let small_g = g.is_empty() && n <= 4;
                if small_g {
                    out.as_mut_slice().copy_from_slice(&sc.gbuf[..n]);
                } else {
                    out.copy_from(g);
                }
                out.scale_mut(-1.0);
                chol.solve_mut(out);
                if *refine {
                    // Small fits refine through the original A, not the squared system.
                    // mul_to/tr_mul_to are the allocating Mul/tr_mul kernels with the
                    // output storage supplied (beta 0 overwrites; no fill needed).
                    if n <= 16 {
                        let mut rbuf = [0.0f64; 16];
                        let grads: &[f64] = if small_g { &sc.gbuf[..n] } else { g.as_slice() };
                        with_refine_tmp(a.nrows(), |tmp| {
                            let mut tv = DVectorViewMut::from_slice(tmp, a.nrows());
                            a.mul_to(&*out, &mut tv);
                            let mut rv = DVectorViewMut::from_slice(&mut rbuf[..n], n);
                            a.tr_mul_to(&tv, &mut rv);
                            for ((entry, &gradient), &step) in
                                rv.iter_mut().zip(grads.iter()).zip(out.iter())
                            {
                                *entry = (-*entry - gradient) - step * lambda;
                            }
                            chol.solve_mut(&mut rv);
                        });
                        for (entry, &corr) in out.iter_mut().zip(rbuf[..n].iter()) {
                            *entry += corr;
                        }
                    } else {
                        if sc.tmp.len() != a.nrows() {
                            sc.tmp = DVector::zeros(a.nrows());
                        }
                        if sc.r.len() != ata.ncols() {
                            sc.r = DVector::zeros(ata.ncols());
                        }
                        a.mul_to(&*out, &mut sc.tmp);
                        a.tr_mul_to(&sc.tmp, &mut sc.r);
                        for ((entry, &gradient), &step) in
                            sc.r.iter_mut().zip(g.iter()).zip(out.iter())
                        {
                            *entry = (-*entry - gradient) - step * lambda;
                        }
                        chol.solve_mut(&mut sc.r);
                        out.axpy(1.0, &sc.r, 1.0);
                    }
                }
                let gdot = if small_g {
                    let mut s = 0.0f64;
                    for (&gv, &ov) in sc.gbuf[..n].iter().zip(out.iter()) {
                        s += gv * ov;
                    }
                    s
                } else {
                    g.dot(out)
                };
                let pred = -gdot + lambda * out.norm_squared();
                sc.damped = chol.unpack_dirty();
                *scratch.borrow_mut() = sc;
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
    if !pivots.iter().all(|v| v.is_finite()) || pivots.min() <= NORMAL_PIVOT_RATIO * pivots.max() {
        return None;
    }
    let k = a.ncols();
    if k <= 16 {
        // Small-system path: gradient and refinement correction in stack
        // buffers, `A * x` in the recycled thread-local workspace. Every
        // kernel (`tr_mul_to`/`mul_to`/`solve_mut` on views) is the allocating
        // version's kernel with the storage supplied, so the arithmetic order
        // -- and every result bit -- is unchanged.
        let mut gbuf = [0.0f64; 16];
        {
            let mut gv = DVectorViewMut::from_slice(&mut gbuf[..k], k);
            a.tr_mul_to(b, &mut gv);
        }
        let gv = DVectorView::from_slice(&gbuf[..k], k);
        let mut x = chol.solve(&gv);
        let mut drbuf = [0.0f64; 16];
        with_refine_tmp(a.nrows(), |tmp| {
            let mut tv = DVectorViewMut::from_slice(tmp, a.nrows());
            a.mul_to(&x, &mut tv);
            let mut drv = DVectorViewMut::from_slice(&mut drbuf[..k], k);
            a.tr_mul_to(&tv, &mut drv);
            for (entry, &gradient) in drv.iter_mut().zip(gbuf[..k].iter()) {
                *entry = gradient - *entry;
            }
            chol.solve_mut(&mut drv);
        });
        for (entry, &corr) in x.iter_mut().zip(drbuf[..k].iter()) {
            *entry += corr;
        }
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        return Some((x, chol));
    }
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
use crate::constants::{
    FAST_PATH_PIVOT_RATIO, JACOBI_MAX_SWEEPS, JACOBI_ORTHO_EPS, NORMAL_PIVOT_RATIO, RANK_RTOL,
    SVD_CHECK_EPS, SVD_EPS, SVD_MAX_ITERS,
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
        let (_, factor) = LmFactor::new(&a, &b, None).unwrap();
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

    #[test]
    fn small_chol_diag_matches_nalgebra_bit_for_bit() {
        // Deterministic pseudo-random SPD matrices (Gram + jitter), n = 1..4:
        // the stack pivot check must return the identical L diagonal (bits),
        // since it gates the Normal/SVD decision in LmFactor::new.
        for n in 1..=4usize {
            for seed in 0..40u64 {
                let m = 37usize;
                let a = DMatrix::from_fn(m, n, |i, j| {
                    let v = ((i as u64 * 31 + j as u64 * 57 + seed * 101 + 7) % 997) as f64;
                    v * 0.0037 - 1.2
                });
                let mut ata = gram(&a);
                for i in 0..n {
                    ata[(i, i)] += 0.05;
                }
                let want = ata.clone().cholesky().map(|c| {
                    let pv = c.l_dirty().diagonal();
                    (pv.min(), pv.max())
                });
                let got = small_chol_diag(&ata);
                match (want, got) {
                    (Some((lo, hi)), Some((glo, ghi))) => {
                        assert_eq!(lo.to_bits(), glo.to_bits(), "lo n={n} seed={seed}");
                        assert_eq!(hi.to_bits(), ghi.to_bits(), "hi n={n} seed={seed}");
                    }
                    (None, None) => {}
                    other => panic!("decision mismatch n={n} seed={seed}: {other:?}"),
                }
            }
        }
        // Indefinite and zero-diagonal inputs: both fail.
        for bad in [
            DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]),
            DMatrix::from_row_slice(1, 1, &[0.0]),
            DMatrix::from_row_slice(1, 1, &[-4.0]),
            DMatrix::from_row_slice(1, 1, &[f64::NAN]),
        ] {
            assert!(bad.clone().cholesky().is_none());
            assert!(small_chol_diag(&bad).is_none());
        }
    }

    #[cfg(feature = "mixedprec-refine")]
    #[test]
    fn refined_normal32_step_matches_f64_normal_step() {
        // Well-conditioned tall system on the f32 normal-equations path.
        let a = DMatrix::from_row_slice(4, 2, &[1.0, 0.2, 1.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
        let b = DVector::from_vec(vec![1.0, 3.0, 2.0, 4.0]);
        let (_, factor) = LmFactor::new(&a, &b, None).unwrap();
        assert!(matches!(factor, LmFactor::Normal32 { .. }));
        let g = a.tr_mul(&b);
        let ata64 = gram(&a);
        for lambda in [0.0, 1e-6, 0.2, 10.0] {
            let mut refined = DVector::zeros(2);
            factor.step(&a, lambda, &mut refined);
            let mut damped64 = ata64.clone();
            for i in 0..damped64.ncols() {
                damped64[(i, i)] += lambda;
            }
            let neg_g = -&g;
            let want = damped64.cholesky().unwrap().solve(&neg_g);
            // The unrefined f32 step, reproduced directly.
            let mut damped32 = gram_f32(&a);
            for i in 0..damped32.ncols() {
                damped32[(i, i)] += lambda as f32;
            }
            let mut rhs32 = DVector::from_iterator(g.len(), g.iter().map(|&x| -(x as f32)));
            damped32.cholesky().unwrap().solve_mut(&mut rhs32);
            let unrefined = DVector::from_iterator(rhs32.len(), rhs32.iter().map(|&x| x as f64));
            let refined_err = (&refined - &want).norm();
            let unrefined_err = (&unrefined - &want).norm();
            assert!(
                refined_err < 1e-10,
                "refined step err {refined_err:e} at lambda {lambda:e}"
            );
            assert!(
                unrefined_err > 1e-9 && unrefined_err > 10.0 * refined_err,
                "unrefined err {unrefined_err:e} should dwarf refined {refined_err:e}"
            );
        }
    }

    #[cfg(feature = "mixedprec-refine")]
    #[test]
    fn refined_svd32_step_matches_f64_solve() {
        // Disparate column scales: Cholesky pivot ratio fails the normal paths,
        // singular values stay above the f32 rank tolerance, so Svd32 is taken.
        let a = DMatrix::from_row_slice(
            6,
            3,
            &[
                10.0, 0.1, 0.01, 10.0, -0.1, 0.02, 10.0, 0.1, -0.03, 10.0, -0.1, 0.01, 10.0, 0.1,
                -0.02, 10.0, -0.1, 0.01,
            ],
        );
        let b = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let (_, factor) = LmFactor::new(&a, &b, None).unwrap();
        assert!(matches!(factor, LmFactor::Svd32 { .. }));
        let grad = a.tr_mul(&b);
        let ata64 = gram(&a);
        for lambda in [0.0, 0.6, 60.0] {
            let mut refined = DVector::zeros(3);
            factor.step(&a, lambda, &mut refined);
            let mut unrefined = DVector::zeros(3);
            if let LmFactor::Svd32 { factor: f, .. } = &factor {
                f.step(lambda, &mut unrefined);
            }
            let mut damped64 = ata64.clone();
            for i in 0..damped64.ncols() {
                damped64[(i, i)] += lambda;
            }
            let neg_g = -&grad;
            let want = damped64.cholesky().unwrap().solve(&neg_g);
            let refined_err = (&refined - &want).norm();
            let unrefined_err = (&unrefined - &want).norm();
            assert!(
                refined_err < 1e-9,
                "refined svd32 err {refined_err:e} at lambda {lambda:e}"
            );
            assert!(
                unrefined_err > 10.0 * refined_err && unrefined_err > 1e-9,
                "unrefined svd32 err {unrefined_err:e} should dwarf refined {refined_err:e}"
            );
        }
    }

    #[cfg(feature = "square-normal")]
    #[test]
    fn square_well_conditioned_takes_normal_and_matches_svd_step() {
        // Deterministic well-conditioned 6x6 system (diagonal-dominant).
        let n = 6usize;
        let a = DMatrix::from_fn(n, n, |i, j| {
            if i == j {
                2.0
            } else {
                0.1 * (((i * 7 + j * 3) % 5) as f64 - 2.0)
            }
        });
        let b = DVector::from_iterator(n, (0..n).map(|i| 0.7 * (i as f64) - 1.3));
        let (_, lm) = LmFactor::new(&a, &b, None).unwrap();
        assert!(matches!(lm, LmFactor::Normal { .. }), "expected Normal");
        if let LmFactor::Normal { refine, .. } = &lm {
            assert!(*refine, "square factors keep refinement on");
        }
        let svd = factor(&a, &b, false).unwrap();
        for lambda in [0.0, 1e-6, 0.2, 10.0] {
            let mut got = DVector::zeros(n);
            let pred = lm.step(&a, lambda, &mut got);
            let mut want = DVector::zeros(n);
            let pred_want = svd.step(lambda, &mut want);
            assert!(
                (&got - &want).norm() < 1e-10,
                "lambda {lambda:e}: step {got:?} vs SVD {want:?}"
            );
            assert!(
                (pred - pred_want).abs() < 1e-10,
                "lambda {lambda:e}: pred {pred:e} vs SVD {pred_want:e}"
            );
        }
    }

    #[cfg(feature = "square-normal")]
    #[test]
    fn square_rank_deficient_falls_back_to_svd_and_solves() {
        // Last column is the sum of the first two: exactly rank-deficient,
        // so the Gram pivot guard must reject the Normal path.
        let base = DMatrix::from_row_slice(
            4,
            3,
            &[1.0, 0.5, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0, 1.0, 1.0, 1.0, 0.5],
        );
        let mut a = DMatrix::zeros(4, 4);
        a.view_mut((0, 0), (4, 3)).copy_from(&base);
        for i in 0..4 {
            a[(i, 3)] = base[(i, 0)] + base[(i, 1)];
        }
        let b = DVector::from_vec(vec![1.0, -2.0, 0.5, 3.0]);
        let (_, lm) = LmFactor::new(&a, &b, None).unwrap();
        assert!(matches!(lm, LmFactor::Svd(_)), "expected SVD fallback");
        let svd = factor(&a, &b, false).unwrap();
        for lambda in [0.0, 0.2, 10.0] {
            let mut got = DVector::zeros(4);
            lm.step(&a, lambda, &mut got);
            let mut want = DVector::zeros(4);
            svd.step(lambda, &mut want);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "lambda {lambda:e}: {got:?}"
            );
            assert!(
                (&got - &want).norm() < 1e-10,
                "lambda {lambda:e}: step {got:?} vs SVD {want:?}"
            );
        }
    }
}
