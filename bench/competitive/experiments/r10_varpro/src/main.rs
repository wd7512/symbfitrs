//! One native fit of a mixture model for experiment R10. Bases and derivatives are closed form,
//! so nothing here goes through symbfitrs.
//!
//!   r10-varpro <exp|sin|lorentz> <varpro_rs|vp_lapack|minpack_rs> <cap_s>  < case.bin
//!
//! * `varpro_rs`: the `varpro` crate, column-pivoted QR on OpenBLAS. Its interface takes each
//!   ∂Φ/∂β_j as a dense n x K matrix (one column is nonzero), so its Jacobian costs O(n K³).
//! * `vp_lapack`: variable projection written for this structure: column-pivoted QR, Kaufman
//!   Jacobian from the nonzero columns only, BLAS-3 normal equations, Cholesky, LM damping.
//! * `minpack_rs`: MINPACK's LM (the `levenberg-marquardt` crate) on all parameters.
//!
//! stdin is little-endian FP64: n, K, x[n], y[n], then the start [a, β], where β is [b] for
//! `exp` and `sin` and [c, w] for `lorentz`. Stdout: `h <ms> <mse>` at every new best loss, so
//! that a killed process keeps its history, then `theta ...` and `end <ms> <peak_rss_kib>`.

use std::cell::Cell;
use std::io::{Read, Write};
use std::time::Instant;

use levenberg_marquardt::{LeastSquaresProblem, LevenbergMarquardt};
use nalgebra::{DMatrix, DVector, Dyn, Owned};
use varpro::model::SeparableNonlinearModel;
use varpro::problem::SeparableProblemBuilder;
use varpro::solvers::levmar::LevMarProblemCpQr;

#[derive(Clone, Copy, PartialEq)]
enum Family {
    Exp,
    Sin,
    Lorentz,
}

#[derive(Debug)]
struct Late;
impl std::fmt::Display for Late {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cap exceeded")
    }
}
impl std::error::Error for Late {}

struct Clock {
    t0: Instant,
    cap_s: f64,
    best: Cell<f64>,
}

impl Clock {
    fn late(&self) -> bool {
        self.t0.elapsed().as_secs_f64() > self.cap_s
    }

    fn record(&self, mse: f64) {
        if mse < self.best.get() {
            self.best.set(mse);
            println!("h {:.6} {mse:e}", self.t0.elapsed().as_secs_f64() * 1e3);
            std::io::stdout().flush().ok();
        }
    }
}

struct Mix {
    family: Family,
    x: Vec<f64>,
    y: Vec<f64>,
    k: usize,
}

impl Mix {
    /// Column `j` of the basis.
    fn basis(&self, beta: &[f64], j: usize, out: &mut [f64]) {
        let k = self.k;
        for (o, &x) in out.iter_mut().zip(&self.x) {
            *o = match self.family {
                Family::Exp => (-beta[j] * x).exp(),
                Family::Sin => (beta[j] * x).sin(),
                Family::Lorentz => 1.0 / (1.0 + ((x - beta[j]) / beta[k + j]).powi(2)),
            };
        }
    }

    /// The nonzero column of ∂Φ/∂β_i: that of term `i % K`.
    fn deriv(&self, beta: &[f64], i: usize, out: &mut [f64]) {
        let (k, j) = (self.k, i % self.k);
        for (o, &x) in out.iter_mut().zip(&self.x) {
            *o = match self.family {
                Family::Exp => -x * (-beta[j] * x).exp(),
                Family::Sin => x * (beta[j] * x).cos(),
                Family::Lorentz => {
                    let (w, z) = (beta[k + j], (x - beta[j]) / beta[k + j]);
                    let g = 2.0 * z / (w * (1.0 + z * z).powi(2));
                    if i < k { g } else { g * z }
                }
            };
        }
    }
}

// ---- the varpro crate ---------------------------------------------------------------------

struct Crate<'a> {
    mix: &'a Mix,
    clock: &'a Clock,
    beta: DVector<f64>,
}

impl SeparableNonlinearModel for Crate<'_> {
    type ScalarType = f64;
    type Error = Late;

    fn parameter_count(&self) -> usize {
        self.beta.len()
    }

    fn base_function_count(&self) -> usize {
        self.mix.k
    }

    fn output_len(&self) -> usize {
        self.mix.x.len()
    }

    fn set_params(&mut self, beta: DVector<f64>) -> Result<(), Late> {
        self.beta = beta;
        Ok(())
    }

    fn params(&self) -> DVector<f64> {
        self.beta.clone()
    }

    fn eval(&self) -> Result<DMatrix<f64>, Late> {
        if self.clock.late() {
            return Err(Late);
        }
        let n = self.mix.x.len();
        let mut phi = DMatrix::zeros(n, self.mix.k);
        for (j, col) in phi.as_mut_slice().chunks_mut(n).enumerate() {
            self.mix.basis(self.beta.as_slice(), j, col);
        }
        // the crate's QR must not see NaN or infinity
        if phi.iter().all(|v| v.is_finite()) {
            Ok(phi)
        } else {
            Err(Late)
        }
    }

    fn eval_partial_deriv(&self, i: usize) -> Result<DMatrix<f64>, Late> {
        if self.clock.late() {
            return Err(Late);
        }
        let n = self.mix.x.len();
        let mut d = DMatrix::zeros(n, self.mix.k);
        let j = i % self.mix.k;
        self.mix.deriv(self.beta.as_slice(), i, &mut d.as_mut_slice()[j * n..(j + 1) * n]);
        Ok(d)
    }
}

/// Records the loss of every residual evaluation and stops the solve at the cap.
struct Recorded<'a, P> {
    inner: P,
    clock: &'a Clock,
}

impl<P> LeastSquaresProblem<f64, Dyn, Dyn> for Recorded<'_, P>
where
    P: LeastSquaresProblem<
        f64,
        Dyn,
        Dyn,
        ResidualStorage = Owned<f64, Dyn>,
        JacobianStorage = Owned<f64, Dyn, Dyn>,
        ParameterStorage = Owned<f64, Dyn>,
    >,
{
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    fn set_params(&mut self, x: &DVector<f64>) {
        self.inner.set_params(x);
    }

    fn params(&self) -> DVector<f64> {
        self.inner.params()
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let r = self.inner.residuals()?;
        self.clock.record(r.norm_squared() / r.len() as f64);
        (!self.clock.late()).then_some(r)
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        self.inner.jacobian()
    }
}

fn varpro_crate(mix: &Mix, clock: &Clock, start: &[f64]) -> Option<Vec<f64>> {
    let model = Crate { mix, clock, beta: DVector::from_column_slice(&start[mix.k..]) };
    let y = DVector::from_column_slice(&mix.y);
    let problem = SeparableProblemBuilder::new(model).observations(y).build().ok()?;
    let problem = Recorded { inner: LevMarProblemCpQr::from(problem), clock };
    let (done, _) = LevenbergMarquardt::new().minimize(problem);
    let beta = done.params();
    // the linear coefficients at the returned β
    let p = Projection::new(mix, beta.as_slice())?;
    Some(p.a.iter().chain(beta.iter()).copied().collect())
}

// ---- variable projection for this structure -----------------------------------------------

/// Φ P = Q R at one β, the linear coefficients and the projected residual Q₂ᵀ y.
struct Projection {
    qr: Vec<f64>,
    tau: Vec<f64>,
    n: usize,
    rank: usize,
    a: Vec<f64>,
    qty: Vec<f64>,
}

/// Qᵀ C in place, C being n x `cols`.
fn apply_qt(qr: &[f64], tau: &[f64], n: usize, c: &mut [f64], cols: usize) {
    let (m, k, mut info, mut query) = (n as i32, tau.len() as i32, 0, [0.0]);
    // SAFETY: the buffers have the LAPACK dimensions passed with them.
    unsafe {
        lapack::dormqr(b'L', b'T', m, cols as i32, k, qr, m, tau, c, m, &mut query, -1, &mut info);
        let mut work = vec![0.0; query[0] as usize];
        let len = work.len() as i32;
        lapack::dormqr(b'L', b'T', m, cols as i32, k, qr, m, tau, c, m, &mut work, len, &mut info);
    }
    assert_eq!(info, 0, "dormqr");
}

impl Projection {
    fn new(mix: &Mix, beta: &[f64]) -> Option<Self> {
        let (n, k) = (mix.x.len(), mix.k);
        let mut qr = vec![0.0; n * k];
        for (j, col) in qr.chunks_mut(n).enumerate() {
            mix.basis(beta, j, col);
        }
        if !qr.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (mut jpvt, mut tau, mut info, mut query) = (vec![0; k], vec![0.0; k], 0, [0.0]);
        // SAFETY: as above.
        unsafe {
            lapack::dgeqp3(n as i32, k as i32, &mut qr, n as i32, &mut jpvt, &mut tau, &mut query, -1, &mut info);
            let mut work = vec![0.0; query[0] as usize];
            let len = work.len() as i32;
            lapack::dgeqp3(n as i32, k as i32, &mut qr, n as i32, &mut jpvt, &mut tau, &mut work, len, &mut info);
        }
        assert_eq!(info, 0, "dgeqp3");
        let tol = qr[0].abs() * n as f64 * f64::EPSILON;
        let rank = (0..k).take_while(|&i| qr[i * n + i].abs() > tol).count();
        let mut qty = mix.y.clone();
        apply_qt(&qr, &tau, n, &mut qty, 1);
        let mut z = qty[..rank].to_vec();
        if rank > 0 {
            // SAFETY: the leading rank x rank triangle of R.
            unsafe {
                lapack::dtrtrs(b'U', b'N', b'N', rank as i32, 1, &qr, n as i32, &mut z, rank as i32, &mut info);
            }
        }
        let mut a = vec![0.0; k];
        for (i, v) in z.into_iter().enumerate() {
            a[jpvt[i] as usize - 1] = v;
        }
        qty[..rank].fill(0.0);
        Some(Self { qr, tau, n, rank, a, qty })
    }

    fn sse(&self) -> f64 {
        self.qty.iter().map(|v| v * v).sum()
    }

    /// The Kaufman Jacobian of Q₂ᵀ y: -Q₂ᵀ [∂φ_j a_j].
    fn jacobian(&self, mix: &Mix, beta: &[f64]) -> Vec<f64> {
        let (n, q) = (self.n, beta.len());
        let mut d = vec![0.0; n * q];
        for (i, col) in d.chunks_mut(n).enumerate() {
            mix.deriv(beta, i, col);
            let a = -self.a[i % mix.k];
            col.iter_mut().for_each(|v| *v *= a);
        }
        apply_qt(&self.qr, &self.tau, n, &mut d, q);
        d.chunks_mut(n).for_each(|col| col[..self.rank].fill(0.0));
        d
    }
}

fn vp_lapack(mix: &Mix, clock: &Clock, start: &[f64]) -> Option<Vec<f64>> {
    let n = mix.x.len();
    let mut beta = start[mix.k..].to_vec();
    let q = beta.len();
    let mut now = Projection::new(mix, &beta)?;
    let mut sse = now.sse();
    clock.record(sse / n as f64);
    let (mut lambda, mut grow) = (1e-3, 2.0);
    let mut scale = vec![0.0f64; q];
    'outer: for _ in 0..500 {
        if clock.late() || sse == 0.0 {
            break;
        }
        let j = now.jacobian(mix, &beta);
        let mut jtj = vec![0.0; q * q];
        let mut g = vec![0.0; q];
        // SAFETY: J is n x q, JᵀJ q x q and g has q entries.
        unsafe {
            blas::dsyrk(b'U', b'T', q as i32, n as i32, 1.0, &j, n as i32, 0.0, &mut jtj, q as i32);
            blas::dgemv(b'T', n as i32, q as i32, 1.0, &j, n as i32, &now.qty, 1, 0.0, &mut g, 1);
        }
        for i in 0..q {
            scale[i] = scale[i].max(jtj[i * q + i]).max(f64::MIN_POSITIVE);
        }
        loop {
            if clock.late() || lambda > 1e16 {
                break 'outer;
            }
            let mut a = jtj.clone();
            for i in 0..q {
                a[i * q + i] += lambda * scale[i];
            }
            let mut step: Vec<f64> = g.iter().map(|v| -v).collect();
            let mut info = 0;
            // SAFETY: a is q x q and step has q entries.
            unsafe { lapack::dposv(b'U', q as i32, 1, &mut a, q as i32, &mut step, q as i32, &mut info) };
            let trial: Vec<f64> = beta.iter().zip(&step).map(|(b, s)| b + s).collect();
            let next = (info == 0).then(|| Projection::new(mix, &trial)).flatten();
            match next {
                Some(next) if next.sse() < sse => {
                    let done = sse - next.sse() <= 1e-15 * sse
                        || step.iter().zip(&beta).all(|(s, b)| s.abs() <= 1e-15 * (1.0 + b.abs()));
                    (beta, now) = (trial, next);
                    sse = now.sse();
                    clock.record(sse / n as f64);
                    (lambda, grow) = ((lambda / 3.0).max(1e-15), 2.0);
                    if done {
                        break 'outer;
                    }
                    break;
                }
                _ => (lambda, grow) = (lambda * grow, grow * 2.0),
            }
        }
    }
    Some(now.a.iter().chain(&beta).copied().collect())
}

// ---- MINPACK on all parameters -------------------------------------------------------------

struct Full<'a> {
    mix: &'a Mix,
    clock: &'a Clock,
    theta: DVector<f64>,
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for Full<'_> {
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    fn set_params(&mut self, x: &DVector<f64>) {
        self.theta.copy_from(x);
    }

    fn params(&self) -> DVector<f64> {
        self.theta.clone()
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        let (n, k) = (self.mix.x.len(), self.mix.k);
        let (a, beta) = self.theta.as_slice().split_at(k);
        let mut r: Vec<f64> = self.mix.y.iter().map(|y| -y).collect();
        let mut col = vec![0.0; n];
        for (j, &a) in a.iter().enumerate() {
            self.mix.basis(beta, j, &mut col);
            r.iter_mut().zip(&col).for_each(|(r, c)| *r += a * c);
        }
        let mse = r.iter().map(|v| v * v).sum::<f64>() / n as f64;
        self.clock.record(mse);
        (mse.is_finite() && !self.clock.late()).then(|| DVector::from_vec(r))
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        let (n, k) = (self.mix.x.len(), self.mix.k);
        let (a, beta) = self.theta.as_slice().split_at(k);
        let mut jac = DMatrix::zeros(n, self.theta.len());
        for (i, col) in jac.as_mut_slice().chunks_mut(n).enumerate() {
            if i < k {
                self.mix.basis(beta, i, col);
            } else {
                self.mix.deriv(beta, i - k, col);
                col.iter_mut().for_each(|v| *v *= a[(i - k) % k]);
            }
        }
        (jac.iter().all(|v| v.is_finite()) && !self.clock.late()).then_some(jac)
    }
}

fn minpack(mix: &Mix, clock: &Clock, start: &[f64]) -> Option<Vec<f64>> {
    let problem = Full { mix, clock, theta: DVector::from_column_slice(start) };
    let (done, _) = LevenbergMarquardt::new().minimize(problem);
    Some(done.theta.as_slice().to_vec())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [family, solver, cap] = args.as_slice() else {
        panic!("usage: r10-varpro <exp|sin|lorentz> <varpro_rs|vp_lapack|minpack_rs> <cap_s>");
    };
    let family = match family.as_str() {
        "exp" => Family::Exp,
        "sin" => Family::Sin,
        "lorentz" => Family::Lorentz,
        other => panic!("unknown family {other}"),
    };
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).expect("stdin");
    let v: Vec<f64> = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let (n, k) = (v[0] as usize, v[1] as usize);
    let (x, rest) = v[2..].split_at(n);
    let (y, start) = rest.split_at(n);
    assert_eq!(start.len(), if family == Family::Lorentz { 3 * k } else { 2 * k });
    let mix = Mix { family, x: x.to_vec(), y: y.to_vec(), k };
    let cap_s = cap.parse().expect("cap_s");
    let clock = Clock { t0: Instant::now(), cap_s, best: Cell::new(f64::INFINITY) };
    let theta = match solver.as_str() {
        "varpro_rs" => varpro_crate(&mix, &clock, start),
        "vp_lapack" => vp_lapack(&mix, &clock, start),
        "minpack_rs" => minpack(&mix, &clock, start),
        other => panic!("unknown solver {other}"),
    };
    let elapsed = clock.t0.elapsed().as_secs_f64() * 1e3;
    if let Some(theta) = theta {
        let theta: Vec<String> = theta.iter().map(|t| format!("{t:e}")).collect();
        println!("theta {}", theta.join(" "));
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let rss = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:")?.split_whitespace().next()?.parse::<u64>().ok())
        .unwrap_or(0);
    println!("end {elapsed} {rss}");
}
