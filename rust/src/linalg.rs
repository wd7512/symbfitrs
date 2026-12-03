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
//!
//! The Levenberg–Marquardt loop itself uses [`lm_factor`]: the same normal-equations path, but a
//! plain Householder QR with a Givens solve per λ (MINPACK's `qrsolv`) where [`factor`] would
//! add an SVD of R. Gate-failing *tall* systems above the size thresholds take [`factor`]'s
//! rank-revealing SVD instead, where the extra Givens iterations cost more than one SVD; wide
//! systems keep the QR path.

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

/// The rank-revealing path: QR then an SVD of R (tall), or a direct SVD (wide), both by
/// [`svd`].
fn svd_factor(a: &DMatrix<f64>, b: &DVector<f64>, want_u: bool) -> Option<Factor> {
    let (m, n) = a.shape();
    let (s, v, g, basis) = if m > n {
        let qr = a.clone().qr();
        let r = qr.r();
        let mut qtb = b.clone();
        qr.q_tr_mul(&mut qtb);
        let (ur, s, v) = svd(&r)?;
        let g = ur.tr_mul(&qtb.rows(0, n));
        let basis = if want_u { Some(Basis::Tall(qr, ur)) } else { None };
        (s, v, g, basis)
    } else {
        // Aᵀ = W Σ Zᵀ, so A = Z Σ Wᵀ: U = Z (m × m) and V = W (n × m).
        let (w, s, z) = svd(&a.transpose())?;
        let g = z.tr_mul(b);
        (s, w, g, if want_u { Some(Basis::Wide(z)) } else { None })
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

/// Thin SVD of `a` (m × n, m ≥ n): (U m × n, σ, V n × n) with a = U diag(σ) Vᵀ, singular
/// values unordered.
///
/// nalgebra's Golub–Kahan SVD (0.35) is fast but not reliable on exactly rank-deficient input:
/// on, for example, the triangular factor of a matrix with proportional columns (exact zeros
/// on R's diagonal), its zero-diagonal deflation can return U, σ, V that no longer reconstruct
/// the matrix (‖U Σ Vᵀ − A‖ ≈ ‖A‖, with a wrong largest singular value) while U and V stay
/// orthonormal, so the error is silent, and the least-squares solution built on it is wrong.
/// Rank deficiency is what this path exists for. Its U and V are products of reflections and
/// rotations, hence orthonormal even then, so `A V = U Σ` certifies the decomposition: checked here in one n × n product
/// (a small fraction of the SVD's cost). A result that fails the check — or an SVD that does
/// not converge — is replaced by [`jacobi_svd`], which cannot lose the decomposition. The
/// check also turns away nalgebra's closed-form 2 × 2 SVD where it is inaccurate (backward
/// error ~1e-12‖A‖ at cond ≈ 4e4 on NIST MGH17); Jacobi is accurate there too.
fn svd(a: &DMatrix<f64>) -> Option<(DMatrix<f64>, DVector<f64>, DMatrix<f64>)> {
    let (m, n) = a.shape();
    if let Some(svd) = a.clone().try_svd_unordered(true, true, f64::EPSILON, 10_000) {
        if let (Some(u), Some(vt)) = (svd.u, svd.v_t) {
            let s = svd.singular_values;
            let v = vt.transpose();
            let mut e = a * &v;
            for j in 0..s.len() {
                e.column_mut(j).axpy(-s[j], &u.column(j), 1.0);
            }
            // A correct result is accurate to a few ε‖A‖; the failures are O(‖A‖). The bound
            // is a small multiple of the rank-truncation threshold (σmax·max(m, n)·ε).
            let bound = SVD_CHECK * (m.max(n) as f64) * f64::EPSILON * a.norm();
            if e.norm() <= bound {
                return Some((u, s, v));
            }
        }
    }
    jacobi_svd(a)
}

/// The backward-error multiple (of max(m, n)·ε‖A‖) that [`svd`] accepts from nalgebra's SVD.
const SVD_CHECK: f64 = 64.0;

/// Jacobi sweeps after which [`jacobi_svd`] stops even if some pair is still above its
/// tolerance (it typically needs 5–10; the result is a valid decomposition either way).
const JACOBI_MAX_SWEEPS: usize = 60;

/// Thin SVD of `a` (m × n, m ≥ n expected) by one-sided (Hestenes) Jacobi: returns
/// (U m × n, σ, V n × n) with a = U diag(σ) Vᵀ, singular values unordered. Columns of U whose
/// σ is exactly zero are zero; every other column has unit norm.
///
/// It only applies exact plane rotations to the columns (A V = W holds throughout, σⱼ = ‖Wⱼ‖),
/// so it cannot lose the decomposition, and it resolves small singular values to high relative
/// accuracy. It is 2–3× slower than nalgebra's SVD from n ≈ 7 up, so [`svd`] uses it only
/// where that one fails.
fn jacobi_svd(a: &DMatrix<f64>) -> Option<(DMatrix<f64>, DVector<f64>, DMatrix<f64>)> {
    let (m, n) = a.shape();
    let scale = a.amax();
    if !scale.is_finite() {
        return None;
    }
    // Work on A / max|aᵢⱼ| so that the squared column norms neither overflow nor underflow.
    let mut w = if scale > 0.0 { a / scale } else { a.clone() };
    let mut v = DMatrix::<f64>::identity(n, n);
    let tol = (m.max(1) as f64).sqrt() * f64::EPSILON;
    let col_norm2 = |w: &DMatrix<f64>, j: usize| w.column(j).norm_squared();
    let mut nrm: Vec<f64> = (0..n).map(|j| col_norm2(&w, j)).collect();
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (ap, aq) = (nrm[p], nrm[q]);
                if ap <= 0.0 || aq <= 0.0 {
                    continue;
                }
                let g = w.column(p).dot(&w.column(q));
                if g == 0.0 || g.abs() <= tol * ap.sqrt() * aq.sqrt() {
                    continue;
                }
                rotated = true;
                // The rotation that makes columns p and q orthogonal (the smaller root of
                // t² + 2ζt − 1 = 0, |t| ≤ 1).
                let zeta = (aq - ap) / (2.0 * g);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = c * t;
                rotate_columns(&mut w, p, q, c, s);
                rotate_columns(&mut v, p, q, c, s);
                nrm[p] = (ap - t * g).max(0.0);
                nrm[q] = (aq + t * g).max(0.0);
            }
        }
        if !rotated {
            break;
        }
        // the updated norms drift by round-off; refresh them once per sweep
        for (j, x) in nrm.iter_mut().enumerate() {
            *x = col_norm2(&w, j);
        }
    }
    let mut s = DVector::zeros(n);
    for j in 0..n {
        let sj = w.column(j).norm();
        if !sj.is_finite() {
            return None;
        }
        if sj > 0.0 {
            w.column_mut(j).unscale_mut(sj);
        }
        s[j] = sj * if scale > 0.0 { scale } else { 1.0 };
    }
    Some((w, s, v))
}

/// Columns p < q of `x` ← (c xₚ − s x_q, s xₚ + c x_q).
fn rotate_columns(x: &mut DMatrix<f64>, p: usize, q: usize, c: f64, s: f64) {
    let m = x.nrows();
    let (lo, hi) = x.as_mut_slice().split_at_mut(q * m);
    for (a, b) in lo[p * m..(p + 1) * m].iter_mut().zip(hi[..m].iter_mut()) {
        let (xp, xq) = (*a, *b);
        *a = c * xp - s * xq;
        *b = s * xp + c * xq;
    }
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
        let mut ax = DVector::zeros(a.nrows());
        let mut r = DVector::zeros(out.len());
        self.solve_with_g_into(a, out, &mut ax, &mut r);
    }

    /// As [`Self::solve_with_g`], but with the refinement's two temporaries supplied by the
    /// caller, so repeated projections (variable projection) allocate no scratch per solve.
    pub fn solve_with_g_into(
        &self,
        a: &DMatrix<f64>,
        out: &mut DVector<f64>,
        ax: &mut DVector<f64>,
        r: &mut DVector<f64>,
    ) {
        if let Some(nz) = self.normal.as_ref() {
            out.copy_from(&self.g);
            nz.chol.solve_mut(out);
            // Always refine: these are the linear coefficients behind the reported loss, so
            // the squared condition number of the normal equations must not reach the fit.
            refine_into(&nz.chol, a, 0.0, &self.g, out, ax, r);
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

/// The same iteration as [`refine`], with its two temporaries supplied by the caller.
///
/// nalgebra evaluates `a * x` as a single-column GEMM that dispatches to `gemv`, accumulating
/// `xⱼ · a[:, j]` in column order, and `a.tr_mul(v)` as column `dot`s. `gemv`/`gemv_tr` run those
/// same kernels with the same summation order, so the result is bit-identical (see the test).
fn refine_into(
    chol: &Cholesky<f64, Dyn>,
    a: &DMatrix<f64>,
    lam: f64,
    b: &DVector<f64>,
    x: &mut DVector<f64>,
    ax: &mut DVector<f64>,
    r: &mut DVector<f64>,
) {
    ax.gemv(1.0, a, &*x, 0.0); // a * x
    r.copy_from(b);
    r.gemv_tr(-1.0, a, &*ax, 1.0); // b - aᵀ(ax), one column dot per entry
    r.axpy(-lam, x, 1.0);
    chol.solve_mut(r);
    for (xi, ri) in x.iter_mut().zip(r.iter()) {
        *xi += *ri;
    }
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

/// The factorisation behind one Levenberg–Marquardt Jacobian: every damped step
/// `min ‖A δ + b‖² + λ‖δ‖²` of the iteration is solved from it without refactorising A.
///
/// * Tall A whose normal equations pass the pivot-spread gate: `AᵀA` and `Aᵀb`, with one small
///   Cholesky of `AᵀA + λI` per λ, exactly as [`factor`]'s normal path (same gate, same
///   damping seed, same refinement), but on flat buffers: at the sizes of most LM problems the
///   generic matrix code cost more than the arithmetic.
/// * Otherwise one Householder QR, A = Q R, and per λ a Givens sweep that folds √λ I into R
///   (MINPACK's `qrsolv`). This replaces QR followed by an SVD of R on every Jacobian, which
///   was most of an LM iteration on small or ill-conditioned problems; the LM step never needs
///   singular vectors or a rank-truncated solve, since λ > 0 regularises it.
/// * Tall A whose normal equations fail the gate and which is large enough (see
///   [`SVD_SMALL_MIN`] and [`SVD_LARGE_M`]): [`factor`]'s rank-revealing SVD, so a rejected
///   damping value only costs a diagonal solve. Never used for wide or square A, whose QR path
///   is cheaper.
pub struct LmFactor {
    n: usize,
    kind: LmKind,
    /// An upper bound on σmax(A) (the Gershgorin bound on the normal path, ‖R‖_F on the QR
    /// path, the largest singular value on the SVD path): caps the damping.
    /// [`LmFactor::smax_init`] gives the value that seeds it.
    pub smax: f64,
}

enum LmKind {
    /// `ata`: AᵀA, n × n row-major; `g`: Aᵀb
    Normal { ata: Vec<f64>, g: Vec<f64> },
    /// `rt`: R by rows, row k holding R[k, k..n] at `rt[k n + k..(k + 1) n]`; `qtb`: the first
    /// n entries of Qᵀb
    Qr { rt: Vec<f64>, qtb: Vec<f64> },
    /// [`factor`]'s normal path, for larger n where nalgebra's kernels are faster
    Large(Box<Factor>),
    /// [`factor`]'s rank-revealing path, for tall gate-failing systems
    Svd(Box<Factor>),
}

/// Above this many columns the normal path uses [`factor`]'s (nalgebra) kernels.
const FLAT_NORMAL_MAX: usize = 16;

/// See [`LmFactor`]. `None` if A or b is not finite (or n = 0).
pub fn lm_factor(a: &DMatrix<f64>, b: &DVector<f64>, min_spread: f64) -> Option<LmFactor> {
    let (m, n) = a.shape();
    if n == 0 {
        return None;
    }
    if m > n {
        if n > FLAT_NORMAL_MAX {
            if let Some(f) = normal_factor(a, b, min_spread) {
                return Some(LmFactor { n, smax: f.smax, kind: LmKind::Large(Box::new(f)) });
            }
        } else if let Some(f) = lm_normal(a, b, min_spread) {
            return Some(f);
        }
        // Only tall systems whose gate failed reach here. At these sizes the extra Givens
        // iterations of the QR path cost more than the one-off SVD; short and narrow ones
        // converge in fewer iterations on QR.
        if n >= SVD_SMALL_MIN || (n >= 4 && m >= SVD_LARGE_M) {
            if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
                return None;
            }
            let f = svd_factor(a, b, false)?;
            return Some(LmFactor { n, smax: f.smax, kind: LmKind::Svd(Box::new(f)) });
        }
    }
    lm_qr(a, b)
}

/// Gate-failing tall systems with at least this many columns take the rank-revealing SVD path.
/// Narrower ones (many MGH cases) converge in fewer iterations on QR.
const SVD_SMALL_MIN: usize = 8;

/// Long, narrow gate-failing systems also take SVD: at these row counts the per-iteration QR
/// saving does not pay for the extra iterations. The 1,024-row threshold keeps shorter spectra
/// on QR.
const SVD_LARGE_M: usize = 1024;

/// x · y with four independent partial sums, so the compiler can vectorise it (a single
/// running sum is an ordered reduction it must keep scalar).
#[inline]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let mut acc = [0.0f64; 4];
    let (xc, yc) = (x.chunks_exact(4), y.chunks_exact(4));
    let (xr, yr) = (xc.remainder(), yc.remainder());
    for (a, b) in xc.zip(yc) {
        for k in 0..4 {
            acc[k] += a[k] * b[k];
        }
    }
    let tail: f64 = xr.iter().zip(yr).map(|(a, b)| a * b).sum();
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// In-place Cholesky of the symmetric row-major n × n `s` (lower triangle ← L). False unless
/// every pivot is positive (NaN included).
fn cholesky_flat(s: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let rowj = &mut s[j * n..(j + 1) * n];
        let d = rowj[j] - dot(&rowj[..j], &rowj[..j]);
        if !(d > 0.0) {
            return false;
        }
        let ljj = d.sqrt();
        rowj[j] = ljj;
        for i in j + 1..n {
            let (upper, lower) = s.split_at_mut(i * n);
            let lj = &upper[j * n..j * n + j];
            let ri = &mut lower[..n];
            let v = ri[j] - dot(&ri[..j], lj);
            ri[j] = v / ljj;
        }
    }
    true
}

/// Solve L Lᵀ x = x for the factor left by [`cholesky_flat`].
fn cholesky_solve_flat(l: &[f64], n: usize, x: &mut [f64]) {
    for i in 0..n {
        let row = &l[i * n..i * n + i];
        let v = x[i] - dot(row, &x[..i]);
        x[i] = v / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut v = x[i];
        for k in i + 1..n {
            v -= l[k * n + i] * x[k];
        }
        x[i] = v / l[i * n + i];
    }
}

fn lm_normal(a: &DMatrix<f64>, b: &DVector<f64>, min_spread: f64) -> Option<LmFactor> {
    let (m, n) = a.shape();
    let cols = a.as_slice();
    let col = |j: usize| &cols[j * m..(j + 1) * m];
    let mut ata = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let v = dot(col(i), col(j));
            ata[i * n + j] = v;
            ata[j * n + i] = v;
        }
    }
    // the gate: pivots of the undamped factor (a non-finite AᵀA fails here, NaN compares false)
    let mut l = ata.clone();
    if !cholesky_flat(&mut l, n) {
        return None;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        lo = lo.min(l[i * n + i]);
        hi = hi.max(l[i * n + i]);
    }
    if !(lo > hi * min_spread && hi.is_finite()) {
        return None;
    }
    let bs = b.as_slice();
    let g: Vec<f64> = (0..n).map(|j| dot(col(j), bs)).collect();
    if !g.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Gershgorin: smax² = λmax(AᵀA) ≤ max row sum
    let mut smax2 = 0.0_f64;
    for i in 0..n {
        smax2 = smax2.max(ata[i * n..(i + 1) * n].iter().map(|v| v.abs()).sum::<f64>());
    }
    let smax = smax2.sqrt();
    if !smax.is_finite() {
        return None;
    }
    Some(LmFactor { n, kind: LmKind::Normal { ata, g }, smax })
}

/// Householder QR of A (zero-padded to n rows when A is wide), with Qᵀb.
fn lm_qr(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<LmFactor> {
    let (m, n) = a.shape();
    let rows = m.max(n);
    // column-major working copy, column j at w[j rows..]
    let mut w = vec![0.0; rows * n];
    for j in 0..n {
        w[j * rows..j * rows + m].copy_from_slice(&a.as_slice()[j * m..(j + 1) * m]);
    }
    let mut tb = vec![0.0; rows];
    tb[..m].copy_from_slice(b.as_slice());
    let mut v = vec![0.0; rows];
    let mut rt = vec![0.0; n * n];
    for k in 0..n {
        let (done, rest) = w.split_at_mut((k + 1) * rows);
        let colk = &mut done[k * rows + k..];
        let norm = dot(colk, colk).sqrt();
        if norm > 0.0 {
            let x0 = colk[0];
            let alpha = if x0 > 0.0 { -norm } else { norm };
            // reflector v = x − α e₁ over rows k..; H = I − 2 v vᵀ / vᵀv, vᵀv = 2 (‖x‖² − α x₀)
            let v = &mut v[..rows - k];
            v.copy_from_slice(colk);
            v[0] = x0 - alpha;
            let scale = 1.0 / (norm * norm - alpha * x0);
            let reflect = |c: &mut [f64]| {
                let s = scale * dot(v, c);
                for (ci, vi) in c.iter_mut().zip(v.iter()) {
                    *ci -= s * vi;
                }
            };
            for j in 0..n - k - 1 {
                reflect(&mut rest[j * rows + k..(j + 1) * rows]);
            }
            reflect(&mut tb[k..]);
            colk[0] = alpha;
        }
        // row k of R is final once column k has been reflected
        rt[k * n + k] = colk[0];
        for j in k + 1..n {
            rt[k * n + j] = rest[(j - k - 1) * rows + k];
        }
    }
    tb.truncate(n);
    if !rt.iter().chain(tb.iter()).all(|x| x.is_finite()) {
        return None;
    }
    let smax = rt.iter().map(|x| x * x).sum::<f64>().sqrt();
    Some(LmFactor { n, kind: LmKind::Qr { rt, qtb: tb }, smax })
}

/// R x for R stored by rows (see [`LmKind::Qr`]).
fn r_mul(rt: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    for k in 0..n {
        out[k] = dot(&rt[k * n + k..(k + 1) * n], &x[k..]);
    }
}

/// Work buffers for [`LmFactor::step_into`], owned by the caller so one factorisation can serve
/// every damping value of an LM retry sequence without allocating per λ. Only the buffers the
/// factor's kind uses are sized; each is fully overwritten at the start of a step.
pub(crate) struct LmStepScratch {
    // Flat normal path: AᵀA + λI factor, damped solution, and (for n < REFINE_BELOW) the
    // refinement's A d and residual. The three vectors stay DVectors so refinement calls the
    // same gemv/gemv_tr kernels as the allocating path (bit-identical; see `refine_into`).
    l: Vec<f64>,
    d: DVector<f64>,
    ad: DVector<f64>,
    r: DVector<f64>,
    // QR path: Givens workspace S and z, and the appended √λ row (reused as R z afterwards).
    s: Vec<f64>,
    z: Vec<f64>,
    row: Vec<f64>,
}

impl LmStepScratch {
    fn empty() -> Self {
        Self {
            l: Vec::new(),
            d: DVector::zeros(0),
            ad: DVector::zeros(0),
            r: DVector::zeros(0),
            s: Vec::new(),
            z: Vec::new(),
            row: Vec::new(),
        }
    }

    fn normal(n: usize, m: usize) -> Self {
        // Refinement only runs for n < REFINE_BELOW; do not size its buffers otherwise.
        let refine = n < REFINE_BELOW;
        Self {
            l: vec![0.0; n * n],
            d: DVector::zeros(n),
            ad: DVector::zeros(if refine { m } else { 0 }),
            r: DVector::zeros(if refine { n } else { 0 }),
            ..Self::empty()
        }
    }

    fn qr(n: usize) -> Self {
        Self { s: vec![0.0; n * n], z: vec![0.0; n], row: vec![0.0; n], ..Self::empty() }
    }
}

impl LmFactor {
    /// True on the normal-equations path.
    pub fn is_normal(&self) -> bool {
        matches!(self.kind, LmKind::Normal { .. } | LmKind::Large(_))
    }

    /// σmax(A) to seed the damping: the Gershgorin bound on the normal path (as [`factor`]),
    /// σmax(R) from its singular values on the QR path (as the QR→SVD path this replaces had
    /// them), and the largest singular value on the SVD path. The LM loop asks only once per fit.
    /// (An approximate value — power iteration to
    /// 1e-10 — sent NIST MGH10 from start 1 to a different local minimum: that fit's outcome
    /// depends on the damping seed to the last digits.)
    pub fn smax_init(&self) -> f64 {
        let LmKind::Qr { rt, .. } = &self.kind else { return self.smax };
        let n = self.n;
        let r = DMatrix::from_fn(n, n, |i, j| if j >= i { rt[i * n + j] } else { 0.0 });
        match svd(&r) {
            Some((_, s, _)) => s.iter().fold(0.0, |a: f64, &b| a.max(b)),
            None => self.smax,
        }
    }

    /// The damped step δ for λ ≥ 0 into `out`; returns the predicted reduction
    /// ‖b‖² − ‖b + A δ‖² (0, with δ = 0, if the solve broke down). `a` is the factored A
    /// (used by the refinement of very small normal-path solves).
    ///
    /// Allocates its work buffers and delegates to [`Self::step_into`]; callers running an LM
    /// retry sequence should build one scratch with [`Self::scratch`] and call `step_into`
    /// directly so no work array is allocated per damping value.
    pub fn step(&self, a: &DMatrix<f64>, lam: f64, out: &mut DVector<f64>) -> f64 {
        let mut scratch = self.scratch(a.nrows());
        self.step_into(a, lam, out, &mut scratch)
    }

    /// Buffers for [`Self::step_into`], sized for this factor and `a`'s row count. Build one
    /// after factorising and reuse it for every λ the LM loop tries.
    pub(crate) fn scratch(&self, m: usize) -> LmStepScratch {
        let n = self.n;
        match &self.kind {
            LmKind::Normal { .. } => LmStepScratch::normal(n, m),
            LmKind::Qr { .. } => LmStepScratch::qr(n),
            // The boxed factors keep their existing solve, which needs no scratch from here.
            LmKind::Large(_) | LmKind::Svd(_) => LmStepScratch::empty(),
        }
    }

    /// The single production implementation of the damped step, with per-λ work buffers supplied
    /// by the caller: zero allocations per damping value on the flat normal and QR paths. The
    /// boxed large/SVD factors keep their existing solve. See the tests for parity with the
    /// original allocating arithmetic, kept verbatim as a test-only `step_reference`.
    pub(crate) fn step_into(
        &self,
        a: &DMatrix<f64>,
        lam: f64,
        out: &mut DVector<f64>,
        scratch: &mut LmStepScratch,
    ) -> f64 {
        let n = self.n;
        let pred = match &self.kind {
            LmKind::Large(f) | LmKind::Svd(f) => f.step(a, lam, out),
            LmKind::Normal { ata, g } => {
                let LmStepScratch { l, d, ad, r, .. } = scratch;
                l.copy_from_slice(ata);
                for i in 0..n {
                    l[i * n + i] += lam;
                }
                if !cholesky_flat(l, n) {
                    out.fill(0.0);
                    return 0.0;
                }
                for (di, gi) in d.as_mut_slice().iter_mut().zip(g.iter()) {
                    *di = -*gi;
                }
                cholesky_solve_flat(l, n, d.as_mut_slice());
                if n < REFINE_BELOW {
                    // r = −g − Aᵀ(A d) − λ d. gemv/gemv_tr run the same kernels with the same
                    // column/summation order as `a * d` and `a.column(j).dot(&ad)` in the
                    // test-only reference.
                    ad.gemv(1.0, a, &*d, 0.0);
                    for (ri, gi) in r.as_mut_slice().iter_mut().zip(g.iter()) {
                        *ri = -*gi;
                    }
                    r.gemv_tr(-1.0, a, &*ad, 1.0);
                    r.axpy(-lam, &*d, 1.0);
                    cholesky_solve_flat(l, n, r.as_mut_slice());
                    for (x, e) in d.as_mut_slice().iter_mut().zip(r.iter()) {
                        *x += *e;
                    }
                }
                let pred = -g.iter().zip(d.iter()).map(|(p, q)| p * q).sum::<f64>()
                    + lam * d.iter().map(|v| v * v).sum::<f64>();
                out.as_mut_slice().copy_from_slice(d.as_slice());
                pred
            }
            LmKind::Qr { rt, qtb } => {
                let LmStepScratch { s, z, row, .. } = scratch;
                s.copy_from_slice(rt);
                z.copy_from_slice(qtb);
                let sl = lam.max(0.0).sqrt();
                if sl > 0.0 {
                    for j in 0..n {
                        // eliminate the appended row √λ e_j against rows j.. of S
                        row[j..].fill(0.0);
                        row[j] = sl;
                        let mut extra = 0.0; // the appended row's right-hand side
                        for k in j..n {
                            if row[k] == 0.0 {
                                continue;
                            }
                            let skk = s[k * n + k];
                            let (c, sn) = if skk.abs() < row[k].abs() {
                                let cot = skk / row[k];
                                let sn = 1.0 / (1.0 + cot * cot).sqrt();
                                (sn * cot, sn)
                            } else {
                                let tan = row[k] / skk;
                                let c = 1.0 / (1.0 + tan * tan).sqrt();
                                (c, c * tan)
                            };
                            s[k * n + k] = c * skk + sn * row[k];
                            let t = c * z[k] + sn * extra;
                            extra = -sn * z[k] + c * extra;
                            z[k] = t;
                            let srow = &mut s[k * n + k + 1..(k + 1) * n];
                            for (sv, rv) in srow.iter_mut().zip(row[k + 1..].iter_mut()) {
                                let t = c * *sv + sn * *rv;
                                *rv = -sn * *sv + c * *rv;
                                *sv = t;
                            }
                        }
                    }
                }
                // back substitution S z = z; a zero pivot (singular R, λ = 0) leaves that entry 0
                for k in (0..n).rev() {
                    let acc = z[k] - dot(&s[k * n + k + 1..(k + 1) * n], &z[k + 1..]);
                    let dk = s[k * n + k];
                    z[k] = if dk != 0.0 { acc / dk } else { 0.0 };
                }
                // δ = −z: ‖Qᵀb‖² − ‖Qᵀb − R z‖² = Σ (2 Qᵀb − R z)(R z)
                r_mul(rt, n, z, row);
                let pred: f64 = qtb.iter().zip(row.iter()).map(|(q, r)| (2.0 * q - r) * r).sum();
                for v in z.iter_mut() {
                    *v = -*v;
                }
                out.as_mut_slice().copy_from_slice(z);
                pred
            }
        };
        if !pred.is_finite() || !out.as_slice().iter().all(|v| v.is_finite()) {
            out.fill(0.0);
            return 0.0;
        }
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
    fn refine_into_matches_refine_bit_for_bit() {
        // Guards the summation order relied on by the caller-owned refinement buffers.
        let (m, n) = (17, 5);
        let a = tall(m, n);
        let ata = a.tr_mul(&a) + DMatrix::identity(n, n) * 0.25;
        let chol = Cholesky::new(ata).unwrap();
        let b = DVector::from_iterator(n, (0..n).map(|j| (j as f64 * 0.37).sin()));
        for lam in [0.0, 1e-6, 0.37] {
            let x0 = DVector::from_iterator(n, (0..n).map(|j| 0.1 * j as f64 - 0.2));
            let mut x = x0.clone();
            let mut x_scratch = x0;
            let mut ax = DVector::zeros(m);
            let mut r = DVector::zeros(n);
            refine(&chol, &a, lam, &b, &mut x);
            refine_into(&chol, &a, lam, &b, &mut x_scratch, &mut ax, &mut r);
            for (i, (p, q)) in x.iter().zip(&x_scratch).enumerate() {
                assert_eq!(p.to_bits(), q.to_bits(), "lam={lam}, entry {i}");
            }
        }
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

    /// Rank-1 A with proportional integer columns, Aᵢⱼ = (i+1)(j+1): its QR factor R has exact
    /// zeros on the diagonal, on which nalgebra's SVD returned a non-decomposition (largest
    /// σ 1509 instead of 1051 for n = 10), giving a wrong least-squares solution.
    fn proportional(m: usize, n: usize) -> DMatrix<f64> {
        DMatrix::from_fn(m, n, |i, j| ((i + 1) * (j + 1)) as f64)
    }

    #[test]
    fn rank_one_proportional_columns_give_the_min_norm_solution() {
        let m = 20;
        let b = DVector::from_element(m, 1.0);
        for n in 1..=12 {
            let a = proportional(m, n);
            let f = factor(&a, &b, true, VARPRO_PIVOT_SPREAD).unwrap();
            assert_eq!(f.rank(), 1, "n={n}");
            let mut x = DVector::zeros(n);
            f.solve_with_g(&a, &mut x);
            // A = u vᵀ (u = 1..m, v = 1..n): the min-norm solution is v (uᵀb) / (‖u‖² ‖v‖²)
            let u = DVector::from_fn(m, |i, _| (i + 1) as f64);
            let v = DVector::from_fn(n, |j, _| (j + 1) as f64);
            let xexp = &v * (u.dot(&b) / (u.norm_squared() * v.norm_squared()));
            assert!((&x - &xexp).norm() <= 1e-12 * xexp.norm(), "n={n}: x = {x}");
            let sse = (&a * &x - &b).norm_squared();
            let sse_exp = b.norm_squared() - u.dot(&b).powi(2) / u.norm_squared();
            assert!((sse - sse_exp).abs() <= 1e-12 * sse_exp, "n={n}: sse {sse} vs {sse_exp}");
            // the Gauss–Newton step solves the same problem (min ‖A δ + b‖)
            let mut d = DVector::zeros(n);
            f.step(&a, 0.0, &mut d);
            assert!((&d + &xexp).norm() <= 1e-12 * xexp.norm(), "n={n}: step");
        }
    }

    #[test]
    fn svd_reconstructs_rank_deficient_matrices() {
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..600 {
            let m = 2 + (rnd() % 30) as usize;
            let n = 1 + (rnd() % 14) as usize;
            let rank = 1 + (rnd() % n as u64) as usize;
            let a = match case % 3 {
                // exact low rank with small integer factors
                0 => {
                    let l = DMatrix::from_fn(m, rank, |_, _| (rnd() % 7) as f64 - 3.0);
                    let r = DMatrix::from_fn(rank, n, |_, _| (rnd() % 7) as f64 - 3.0);
                    l * r
                }
                1 => {
                    let l = DMatrix::from_fn(m, rank, |_, _| (rnd() % 1000) as f64 / 333.0 - 1.5);
                    let r = DMatrix::from_fn(rank, n, |_, _| (rnd() % 1000) as f64 / 333.0 - 1.5);
                    l * r
                }
                // proportional columns, some of them zeroed
                _ => {
                    let mut a = proportional(m, n);
                    for j in 0..n {
                        if rnd() % 3 == 0 {
                            a.column_mut(j).fill(0.0);
                        }
                    }
                    a
                }
            };
            let mut mats = vec![a.clone(), a.transpose()];
            if m > n {
                mats.push(a.clone().qr().r());
            }
            type Svd = fn(&DMatrix<f64>) -> Option<(DMatrix<f64>, DVector<f64>, DMatrix<f64>)>;
            for (x, f) in mats.iter().flat_map(|x| [(x, svd as Svd), (x, jacobi_svd as Svd)]) {
                let (u, s, v) = f(x).unwrap();
                let err = (&u * DMatrix::from_diagonal(&s) * v.transpose() - x).norm();
                let bound = SVD_CHECK * (x.nrows().max(x.ncols()) as f64) * f64::EPSILON * x.norm();
                assert!(err <= bound, "case {case}: ‖UΣVᵀ − A‖ = {err:e}");
                let k = v.ncols();
                assert!((v.tr_mul(&v) - DMatrix::<f64>::identity(k, k)).norm() < 1e-13, "case {case}: V");
                let keep: Vec<usize> = (0..k).filter(|&i| s[i] > 1e-12 * s.max()).collect();
                let uk = u.select_columns(&keep);
                let kk = keep.len();
                assert!((uk.tr_mul(&uk) - DMatrix::<f64>::identity(kk, kk)).norm() < 1e-12, "case {case}: U");
                // the factor sees the true rank
                if x.nrows() >= x.ncols() && rank < x.ncols().min(x.nrows()) && case % 3 != 2 {
                    let f = factor(x, &DVector::zeros(x.nrows()), false, VARPRO_PIVOT_SPREAD).unwrap();
                    assert!(f.rank() <= rank, "case {case}: rank {} > {rank}", f.rank());
                }
            }
        }
    }

    /// ‖b‖² − ‖b + A δ‖², computed directly.
    fn reduction(a: &DMatrix<f64>, b: &DVector<f64>, d: &DVector<f64>) -> f64 {
        b.norm_squared() - (b + a * d).norm_squared()
    }

    /// The damped least-squares step min ‖A δ + b‖² + λ‖δ‖², from an SVD of A.
    fn damped_reference(a: &DMatrix<f64>, b: &DVector<f64>, lam: f64) -> DVector<f64> {
        let svd = a.clone().svd(true, true);
        let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
        let mut d = DVector::zeros(a.ncols());
        for (i, &s) in svd.singular_values.iter().enumerate() {
            let coef = s / (s * s + lam) * u.column(i).dot(b);
            d.axpy(-coef, &vt.row(i).transpose(), 1.0);
        }
        d
    }

    #[test]
    fn lm_normal_path_matches_the_normal_factor() {
        let (m, n) = (60, 5);
        let a = tall(m, n);
        let b = DVector::from_iterator(m, (0..m).map(|i| (0.7 * i as f64).sin()));
        let f = lm_factor(&a, &b, LM_PIVOT_SPREAD).unwrap();
        assert!(f.is_normal());
        let g = factor(&a, &b, false, LM_PIVOT_SPREAD).unwrap();
        assert!(g.is_normal());
        assert!((f.smax_init() - g.smax).abs() <= 1e-12 * g.smax);
        for lam in [0.0, 1e-6, 0.37, 50.0] {
            let (mut d1, mut d2) = (DVector::zeros(n), DVector::zeros(n));
            let p1 = f.step(&a, lam, &mut d1);
            let p2 = g.step(&a, lam, &mut d2);
            assert!((&d1 - &d2).norm() <= 1e-12 * (1.0 + d2.norm()), "lam={lam}");
            assert!((p1 - p2).abs() <= 1e-10 * p2.abs().max(1.0), "lam={lam}");
        }
    }

    #[test]
    fn lm_qr_path_solves_the_damped_problem() {
        // square, ill-conditioned, rank-deficient and wide matrices all take the QR path
        let mut cases = vec![];
        let sq = DMatrix::from_fn(6, 6, |i, j| 1.0 / (i + j + 1) as f64); // Hilbert, cond ≈ 1.5e7
        cases.push(sq);
        let mut rd = tall(30, 4);
        for i in 0..30 {
            rd[(i, 3)] = 2.0 * rd[(i, 1)];
        }
        cases.push(rd);
        cases.push(DMatrix::from_fn(3, 5, |i, j| ((i * 5 + j) as f64 * 0.37).sin()));
        cases.push(DMatrix::from_fn(12, 3, |i, j| {
            let x = i as f64 / 12.0;
            [1.0 + x, x, x + 1e-7 * x * x][j]
        }));
        for (k, a) in cases.iter().enumerate() {
            let (m, n) = a.shape();
            let b = DVector::from_iterator(m, (0..m).map(|i| (0.3 * i as f64 + 0.1).cos()));
            let f = lm_factor(a, &b, LM_PIVOT_SPREAD).unwrap();
            assert!(!f.is_normal(), "case {k}");
            let smax = a.singular_values().max();
            assert!(f.smax_init() <= smax * (1.0 + 1e-12) && f.smax_init() >= 0.9 * smax, "case {k}");
            assert!(f.smax >= smax * (1.0 - 1e-12), "case {k}: the cap must bound σmax");
            for lam in [1e-8, 1e-3, 1.0, 1e3] {
                let mut d = DVector::zeros(n);
                let pred = f.step(a, lam, &mut d);
                let dref = damped_reference(a, &b, lam);
                assert!((&d - &dref).norm() <= 1e-6 * (1.0 + dref.norm()), "case {k} lam={lam}: {d} vs {dref}");
                let red = reduction(a, &b, &d);
                assert!((pred - red).abs() <= 1e-10 * b.norm_squared(), "case {k} lam={lam}: {pred} vs {red}");
            }
        }
    }

    #[test]
    fn lm_factor_rejects_non_finite_input() {
        let mut a = tall(10, 3);
        let b = DVector::from_element(10, 1.0);
        a[(2, 1)] = f64::NAN;
        assert!(lm_factor(&a, &b, LM_PIVOT_SPREAD).is_none());
        let a = tall(10, 3);
        let mut b2 = b.clone();
        b2[4] = f64::INFINITY;
        assert!(lm_factor(&a, &b2, LM_PIVOT_SPREAD).is_none());
    }

    /// A near-duplicate column: cond ≳ 1e3, so the LM pivot-spread gate fails, but every
    /// singular value stays far above the rank-truncation tolerance. The perturbation is a
    /// frequency outside the first `n` cosine columns, so the matrix is full rank (unlike an
    /// exact duplicate) and an independent SVD can serve as the reference.
    fn gate_failing_tall(m: usize, n: usize) -> DMatrix<f64> {
        let mut a = tall(m, n);
        let extra = tall(m, n + 1);
        for i in 0..m {
            a[(i, n - 1)] = a[(i, 0)] + 1e-3 * extra[(i, n)];
        }
        a
    }

    #[test]
    fn lm_svd_path_solves_the_damped_problem() {
        let (m, n) = (64, 8);
        let a = gate_failing_tall(m, n);
        let b = DVector::from_iterator(m, (0..m).map(|i| (0.3 * i as f64).cos()));
        let f = lm_factor(&a, &b, LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Svd(_)), "gate failure at n=8 must use SVD");
        let smax = a.singular_values().max();
        assert!(f.smax_init() <= smax * (1.0 + 1e-12) && f.smax_init() >= 0.9 * smax);
        assert!(f.smax >= smax * (1.0 - 1e-12), "the damping cap must bound σmax");
        for lam in [0.0, 1e-6, 1e-3, 0.37, 50.0] {
            let mut d = DVector::zeros(n);
            let pred = f.step(&a, lam, &mut d);
            let dref = damped_reference(&a, &b, lam);
            assert!((&d - &dref).norm() <= 1e-7 * (1.0 + dref.norm()), "lam={lam}: {d} vs {dref}");
            let red = reduction(&a, &b, &d);
            assert!((pred - red).abs() <= 1e-9 * b.norm_squared(), "lam={lam}: {pred} vs {red}");
        }
    }

    #[test]
    fn lm_svd_path_handles_rank_deficiency_and_zero_columns() {
        let (m, n) = (64, 8);
        let mut a = tall(m, n);
        for i in 0..m {
            a[(i, n - 1)] = a[(i, 0)]; // exactly duplicate column
            a[(i, 3)] = 0.0; // zero column
        }
        let b = DVector::from_iterator(m, (0..m).map(|i| (0.1 * i as f64).sin()));
        let f = lm_factor(&a, &b, LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Svd(_)));
        for lam in [0.0, 1e-8, 0.37] {
            let mut d = DVector::zeros(n);
            let pred = f.step(&a, lam, &mut d);
            assert!(pred.is_finite() && d.iter().all(|v| v.is_finite()), "lam={lam}");
            assert!(reduction(&a, &b, &d) >= -1e-10 * b.norm_squared(), "lam={lam}: step increases the residual");
            if lam == 0.0 {
                // λ = 0 is the rank-truncated Gauss–Newton step: its predicted reduction is
                // the reduction measured on the original A, including the zero singular values.
                assert!((pred - reduction(&a, &b, &d)).abs() <= 1e-9 * b.norm_squared());
            }
        }
    }

    #[test]
    fn lm_svd_path_rejects_non_finite_input() {
        let (m, n) = (64, 8);
        let mut a = gate_failing_tall(m, n);
        let b = DVector::from_element(m, 1.0);
        a[(2, 1)] = f64::NAN;
        assert!(lm_factor(&a, &b, LM_PIVOT_SPREAD).is_none());
        let a = gate_failing_tall(m, n);
        let mut b2 = b.clone();
        b2[4] = f64::INFINITY;
        assert!(lm_factor(&a, &b2, LM_PIVOT_SPREAD).is_none());
    }

    #[test]
    fn lm_factor_keeps_the_cheap_path_for_well_conditioned_and_non_tall_systems() {
        let b = DVector::from_iterator(64, (0..64).map(|i| (0.1 * i as f64).sin()));
        let f = lm_factor(&tall(64, 8), &b, LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Normal { .. }), "well-conditioned n=8 stays flat");
        let f = lm_factor(&tall(64, 17), &b, LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Large(_)), "well-conditioned n=17 stays on the normal path");
        // Wide and square systems are never normal-equations candidates; they must keep QR.
        let wide = tall(8, 6).transpose();
        let f = lm_factor(&wide, &DVector::from_element(6, 1.0), LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Qr { .. }), "wide n=8 stays on QR");
        let f = lm_factor(&tall(8, 8), &DVector::from_element(8, 1.0), LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Qr { .. }), "square n=8 stays on QR");
    }

    #[test]
    fn gate_failure_svd_path_depends_on_size_and_shape() {
        for (m, n, svd) in [(64, 4, false), (64, 6, false), (64, 8, true), (1100, 6, true)] {
            let mut a = tall(m, n);
            for i in 0..m {
                a[(i, n - 1)] = a[(i, 0)];
            }
            let b = DVector::from_iterator(m, (0..m).map(|i| (0.3 * i as f64).cos()));
            let f = lm_factor(&a, &b, LM_PIVOT_SPREAD).unwrap();
            match (&f.kind, svd) {
                (LmKind::Svd(_), true) | (LmKind::Qr { .. }, false) => {}
                _ => panic!("m={m} n={n}: unexpected factor kind"),
            }
        }
        // A wide gate-failing system still stays on QR.
        let mut wide = tall(8, 6).transpose();
        for i in 0..6 {
            wide[(i, 7)] = wide[(i, 0)];
        }
        let f = lm_factor(&wide, &DVector::from_element(6, 1.0), LM_PIVOT_SPREAD).unwrap();
        assert!(matches!(f.kind, LmKind::Qr { .. }));
    }

    /// The original allocating body, kept verbatim under `cfg(test)` so the parity tests compare
    /// the production scratch path against the original arithmetic rather than against itself.
    impl LmFactor {
        fn step_reference(&self, a: &DMatrix<f64>, lam: f64, out: &mut DVector<f64>) -> f64 {
            let n = self.n;
            // Every arm writes its step into `out` and returns the predicted reduction; the
            // finiteness fallback below therefore applies to the boxed factors too.
            let pred = match &self.kind {
                LmKind::Large(f) | LmKind::Svd(f) => f.step(a, lam, out),
                LmKind::Normal { ata, g } => {
                    let mut l = ata.clone();
                    for i in 0..n {
                        l[i * n + i] += lam;
                    }
                    if !cholesky_flat(&mut l, n) {
                        out.fill(0.0);
                        return 0.0;
                    }
                    let mut d: Vec<f64> = g.iter().map(|v| -v).collect();
                    cholesky_solve_flat(&l, n, &mut d);
                    if n < REFINE_BELOW {
                        // one step of iterative refinement against A itself:
                        // r = −g − Aᵀ(A d) − λ d
                        let ad = a * DVector::from_column_slice(&d);
                        let mut r: Vec<f64> = (0..n)
                            .map(|j| -g[j] - a.column(j).dot(&ad) - lam * d[j])
                            .collect();
                        cholesky_solve_flat(&l, n, &mut r);
                        d.iter_mut().zip(&r).for_each(|(x, e)| *x += e);
                    }
                    let pred = -g.iter().zip(&d).map(|(p, q)| p * q).sum::<f64>()
                        + lam * d.iter().map(|v| v * v).sum::<f64>();
                    out.as_mut_slice().copy_from_slice(&d);
                    pred
                }
                LmKind::Qr { rt, qtb } => {
                    let mut s = rt.clone();
                    let mut z = qtb.clone();
                    let sl = lam.max(0.0).sqrt();
                    let mut row = vec![0.0; n];
                    if sl > 0.0 {
                        for j in 0..n {
                            // eliminate the appended row √λ e_j against rows j.. of S
                            row[j..].fill(0.0);
                            row[j] = sl;
                            let mut extra = 0.0; // the appended row's right-hand side
                            for k in j..n {
                                if row[k] == 0.0 {
                                    continue;
                                }
                                let skk = s[k * n + k];
                                let (c, sn) = if skk.abs() < row[k].abs() {
                                    let cot = skk / row[k];
                                    let sn = 1.0 / (1.0 + cot * cot).sqrt();
                                    (sn * cot, sn)
                                } else {
                                    let tan = row[k] / skk;
                                    let c = 1.0 / (1.0 + tan * tan).sqrt();
                                    (c, c * tan)
                                };
                                s[k * n + k] = c * skk + sn * row[k];
                                let t = c * z[k] + sn * extra;
                                extra = -sn * z[k] + c * extra;
                                z[k] = t;
                                let srow = &mut s[k * n + k + 1..(k + 1) * n];
                                for (sv, rv) in srow.iter_mut().zip(row[k + 1..].iter_mut()) {
                                    let t = c * *sv + sn * *rv;
                                    *rv = -sn * *sv + c * *rv;
                                    *sv = t;
                                }
                            }
                        }
                    }
                    // back substitution S z = z; a zero pivot (singular R, λ = 0) leaves that entry 0
                    for k in (0..n).rev() {
                        let acc = z[k]
                            - dot(&s[k * n + k + 1..(k + 1) * n], &z[k + 1..]);
                        let dk = s[k * n + k];
                        z[k] = if dk != 0.0 { acc / dk } else { 0.0 };
                    }
                    // δ = −z: ‖Qᵀb‖² − ‖Qᵀb − R z‖² = Σ (2 Qᵀb − R z)(R z)
                    let mut rz = row;
                    r_mul(rt, n, &z, &mut rz);
                    let pred: f64 = qtb.iter().zip(&rz).map(|(q, r)| (2.0 * q - r) * r).sum();
                    z.iter_mut().for_each(|v| *v = -*v);
                    out.as_mut_slice().copy_from_slice(&z);
                    pred
                }
            };
            if !pred.is_finite() || !out.as_slice().iter().all(|v| v.is_finite()) {
                out.fill(0.0);
                return 0.0;
            }
            pred
        }
    }

    /// Compare the production scratch path against the original allocating arithmetic, bit for
    /// bit. λ is repeated so stale Cholesky/Givens buffers would be caught; the public wrapper is
    /// checked too, so its delegation cannot drift from the reference.
    fn assert_step_parity(f: &LmFactor, a: &DMatrix<f64>, lams: &[f64], tag: &str) {
        let n = a.ncols();
        let mut scratch = f.scratch(a.nrows());
        for &lam in lams {
            let (mut dr, mut di, mut dp) = (DVector::zeros(n), DVector::zeros(n), DVector::zeros(n));
            let pr = f.step_reference(a, lam, &mut dr);
            let pi = f.step_into(a, lam, &mut di, &mut scratch);
            let pp = f.step(a, lam, &mut dp);
            assert_eq!(pr.to_bits(), pi.to_bits(), "{tag}: lam={lam}: scratch predicted reduction");
            assert_eq!(pr.to_bits(), pp.to_bits(), "{tag}: lam={lam}: public predicted reduction");
            for (i, ((x, y), p)) in dr.iter().zip(&di).zip(&dp).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{tag}: lam={lam}: scratch entry {i}");
                assert_eq!(x.to_bits(), p.to_bits(), "{tag}: lam={lam}: public entry {i}");
            }
        }
    }

    #[test]
    fn lm_step_into_is_bit_identical_across_repeated_lambdas() {
        // repeats, zero, tiny/large damping and the non-finite fallback all use the same buffers
        let lams = [0.0, 1e-8, 1e-6, 0.37, 0.37, 50.0, 0.0, 1e-8, 1e3, 1e-6, f64::INFINITY];
        // flat normal, on both sides of the refinement cutoff (REFINE_BELOW = 4)
        for n in [1, 2, 3, 4, 8] {
            let a = tall(64, n);
            let b = DVector::from_iterator(64, (0..64).map(|i| (0.7 * i as f64).sin()));
            let f = lm_factor(&a, &b, LM_PIVOT_SPREAD).unwrap();
            assert!(matches!(f.kind, LmKind::Normal { .. }), "n={n}");
            assert_step_parity(&f, &a, &lams, &format!("normal n={n}"));
        }
        // QR: square/ill-conditioned, rank-deficient tall, wide, and small ill-conditioned tall
        let mut cases = vec![];
        cases.push(DMatrix::from_fn(6, 6, |i, j| 1.0 / (i + j + 1) as f64));
        let mut rd = tall(30, 4);
        for i in 0..30 {
            rd[(i, 3)] = 2.0 * rd[(i, 1)];
        }
        cases.push(rd);
        cases.push(DMatrix::from_fn(3, 5, |i, j| ((i * 5 + j) as f64 * 0.37).sin()));
        cases.push(DMatrix::from_fn(12, 3, |i, j| {
            let x = i as f64 / 12.0;
            [1.0 + x, x, x + 1e-7 * x * x][j]
        }));
        for (k, a) in cases.iter().enumerate() {
            let (m, _) = a.shape();
            let b = DVector::from_iterator(m, (0..m).map(|i| (0.3 * i as f64 + 0.1).cos()));
            let f = lm_factor(a, &b, LM_PIVOT_SPREAD).unwrap();
            assert!(matches!(f.kind, LmKind::Qr { .. }), "case {k}");
            assert_step_parity(&f, a, &lams, &format!("qr case {k}"));
        }
    }
}
