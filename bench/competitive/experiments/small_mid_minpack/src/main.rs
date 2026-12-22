//! MINPACK LM on closed-form residuals: `small-mid-minpack < jobs.json > results.json`.
//!
//! Input: `{"jobs": [{"kind", "columns", "y", "w", "start", "budget_ms"}]}`. `columns` are the
//! data each family needs: A for `tanh_sin` and `rational`, the constant basis for `linear`,
//! and (x, u, v) for `voigt`. Output: per job the final parameters, elapsed time and status.

use std::cell::Cell;
use std::io::Read;
use std::time::Instant;

use levenberg_marquardt::{LeastSquaresProblem, LevenbergMarquardt};
use nalgebra::{storage::Owned, DMatrix, DVector, Dyn};
use serde_json::{json, Value};

struct Fit {
    kind: String,
    a: DMatrix<f64>,
    y: DVector<f64>,
    w: DVector<f64>,
    theta: DVector<f64>,
    t0: Instant,
    budget_ms: f64,
    late: Cell<bool>,
}

impl Fit {
    fn late(&self) -> bool {
        let late = self.t0.elapsed().as_secs_f64() * 1e3 >= self.budget_ms;
        self.late.set(self.late.get() || late);
        late
    }

    /// Unweighted model values and, when `jac` is given, their derivatives.
    fn model(&self, f: &mut DVector<f64>, mut jac: Option<&mut DMatrix<f64>>) {
        let (m, p) = (self.y.len(), self.theta.len());
        let t = &self.theta;
        match self.kind.as_str() {
            "linear" => {
                f.gemv(1.0, &self.a, t, 0.0);
                if let Some(j) = jac {
                    j.copy_from(&self.a);
                }
            }
            "tanh_sin" => {
                f.gemv(1.0, &self.a, t, 0.0);
                for i in 0..m {
                    let z = f[i];
                    let h = z.tanh();
                    f[i] = h + 0.1 * z.sin();
                    if let Some(j) = jac.as_deref_mut() {
                        let d = 1.0 - h * h + 0.1 * z.cos();
                        for k in 0..p {
                            j[(i, k)] = d * self.a[(i, k)];
                        }
                    }
                }
            }
            "rational" => {
                let h = p / 2;
                let z1 = &self.a * t.rows(0, h);
                let z2 = &self.a * t.rows(h, h);
                for i in 0..m {
                    let d = 1.0 + z2[i] * z2[i];
                    f[i] = z1[i] / d;
                    if let Some(j) = jac.as_deref_mut() {
                        for k in 0..h {
                            j[(i, k)] = self.a[(i, k)] / d;
                            j[(i, h + k)] = -2.0 * z1[i] * z2[i] / (d * d) * self.a[(i, k)];
                        }
                    }
                }
            }
            // r0, ell, a_0..a_{k-1}, t_0..t_{k-1}
            "voigt" => {
                let k = (p - 2) / 2;
                let e: Vec<f64> = (0..k).map(|n| t[2 + k + n].exp()).collect();
                for i in 0..m {
                    let (x, u, v) = (self.a[(i, 0)], self.a[(i, 1)], self.a[(i, 2)]);
                    let mut sum = u * t[0] + v * x * t[1];
                    if let Some(j) = jac.as_deref_mut() {
                        j[(i, 0)] = u;
                        j[(i, 1)] = v * x;
                    }
                    for n in 0..k {
                        let q = x * e[n];
                        let d = 1.0 + q * q;
                        let basis = (u - v * q) / d;
                        sum += t[2 + n] * basis;
                        if let Some(j) = jac.as_deref_mut() {
                            j[(i, 2 + n)] = basis;
                            // d/dt = q d/dq of (u - v q) / (1 + q^2)
                            j[(i, 2 + k + n)] = t[2 + n] * q * (-v * d - (u - v * q) * 2.0 * q) / (d * d);
                        }
                    }
                    f[i] = sum;
                }
            }
            other => panic!("unknown kind {other}"),
        }
    }
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for Fit {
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
        if self.late() {
            return None;
        }
        let mut f = DVector::zeros(self.y.len());
        self.model(&mut f, None);
        for i in 0..f.len() {
            f[i] = self.w[i] * (f[i] - self.y[i]);
        }
        f.iter().all(|v| v.is_finite()).then_some(f)
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        if self.late() {
            return None;
        }
        let (m, p) = (self.y.len(), self.theta.len());
        let mut f = DVector::zeros(m);
        let mut j = DMatrix::zeros(m, p);
        self.model(&mut f, Some(&mut j));
        for k in 0..p {
            for i in 0..m {
                j[(i, k)] *= self.w[i];
            }
        }
        j.iter().all(|v| v.is_finite()).then_some(j)
    }
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().expect("list").iter().map(|x| x.as_f64().expect("number")).collect()
}

fn run(job: &Value) -> Value {
    let y = DVector::from_vec(numbers(&job["y"]));
    let columns: Vec<DVector<f64>> = job["columns"]
        .as_array()
        .expect("columns")
        .iter()
        .map(|c| DVector::from_vec(numbers(c)))
        .collect();
    let fit = Fit {
        kind: job["kind"].as_str().expect("kind").into(),
        a: DMatrix::from_columns(&columns),
        w: DVector::from_vec(numbers(&job["w"])),
        y,
        theta: DVector::from_vec(numbers(&job["start"])),
        budget_ms: job["budget_ms"].as_f64().expect("budget"),
        t0: Instant::now(),
        late: Cell::new(false),
    };
    let fit = Fit { t0: Instant::now(), ..fit };
    let (fit, report) = LevenbergMarquardt::new().minimize(fit);
    let elapsed_ms = fit.t0.elapsed().as_secs_f64() * 1e3;
    let status = if fit.late.get() {
        "deadline"
    } else if report.termination.was_successful() {
        "converged"
    } else {
        "stalled"
    };
    json!({"theta": fit.theta.as_slice(), "elapsed_ms": elapsed_ms, "status": status, "nfev": report.number_of_evaluations})
}

fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).expect("stdin");
    let doc: Value = serde_json::from_str(&text).expect("json");
    let jobs = doc["jobs"].as_array().expect("jobs");
    run(&jobs[0]); // warm-up
    println!("{}", Value::Array(jobs.iter().map(run).collect()));
}
