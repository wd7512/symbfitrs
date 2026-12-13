//! Small-fit profile: gate-synthetic class (p=3-4, m in the gate grid).
//!
//! Mirrors the gate timing boundary (`bench/gate/worker.py` `time`): the model is
//! compiled once, then each timed call is a fresh `Model.fit` (fresh `Problem::new`
//! with its lazy tape binds on first eval, fresh `Tracker`, first residual included).
//! The Data clone fed to `fit` is inside the timed region (the gate times the numpy
//! conversion the same way) and is also measured separately so it can be subtracted.
//!
//! Per (family, m) it reports the median fit time + steps/nfev/loss/params at full
//! precision (the bit-identity evidence across builds), and a breakdown:
//! clone, Problem::new (net of clone), cold first-eval excess per tape (Bound::new
//! on first separable / jacobian_nonlinear / residual call, minus steady cost),
//! steady tape costs (separable, residual, full jacobian, nonlinear jacobian),
//! a `linear_fit` proxy for the per-residual `projected_fit` normal-equations core
//! (`projected_fit` is pub(crate); `linear_fit` runs the identical `normal_fit`
//! gram/cholesky/refine core on the same phi), and the inferred remainder
//! (fit minus the above): LmFactor::new/step, VarPro jacobian projection algebra,
//! core scaling, driver/tracker overhead. Route counts: Linear = 1 separable +
//! 1 linear_fit; Separable = nfev separable + nfev projected_fit + (steps+1)
//! jacobian_nonlinear, trials = nfev-1.

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

// Counting allocator (count mode only; disabled during timing runs by one
// relaxed load per call). Buckets by requested size.
struct CountingAlloc;
static COUNT_ON: AtomicBool = AtomicBool::new(false);
static ALLOC_N: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static FREE_N: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

fn bucket(size: usize) -> usize {
    match size {
        0..=16 => 0,
        17..=32 => 1,
        33..=64 => 2,
        65..=128 => 3,
        129..=256 => 4,
        257..=1024 => 5,
        1025..=4096 => 6,
        _ => 7,
    }
}

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if COUNT_ON.load(AtomicOrdering::Relaxed) {
            ALLOC_N[bucket(layout.size())].fetch_add(1, AtomicOrdering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, AtomicOrdering::Relaxed);
        }
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        if COUNT_ON.load(AtomicOrdering::Relaxed) {
            FREE_N[bucket(layout.size())].fetch_add(1, AtomicOrdering::Relaxed);
        }
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_mode() {
    let families = ["linear", "exp", "gaussian", "rational", "damped", "sigmoid", "power"];
    let sizes = [20usize, 128, 512];
    println!("# alloccount: per-fit allocs/free/bytes (model.fit, fresh Problem per fit)");
    println!("# family\tm\tsteps\tnfev\tallocs/fit\tfrees/fit\tbytes/fit\tbuckets(<=16,32,64,128,256,1k,4k,>4k) allocs\tfrees");
    for family in families {
        for &m in &sizes {
            let case = make_case(family, m);
            let model = compile(case.expr, &["x".to_string()], None).unwrap();
            let opts = FitOptions {
                budget_ms: 25.0,
                record_history: false,
                lower: None,
                upper: None,
            };
            let data = || Data {
                x: vec![case.x.clone()],
                y: case.y.clone(),
                w: None,
                p0: Some(case.p0.clone()),
            };
            let probe = model.fit(data(), &opts).unwrap();
            for _ in 0..20 {
                black_box(model.fit(data(), &opts).unwrap());
            }
            let reps = 2000usize;
            let snap = |arr: &[AtomicU64; 8]| -> [u64; 8] {
                std::array::from_fn(|i| arr[i].load(AtomicOrdering::Relaxed))
            };
            let (a0, f0, b0) = (
                snap(&ALLOC_N),
                snap(&FREE_N),
                ALLOC_BYTES.load(AtomicOrdering::Relaxed),
            );
            COUNT_ON.store(true, AtomicOrdering::Relaxed);
            for _ in 0..reps {
                black_box(model.fit(data(), &opts).unwrap());
            }
            COUNT_ON.store(false, AtomicOrdering::Relaxed);
            let (a1, f1, b1) = (
                snap(&ALLOC_N),
                snap(&FREE_N),
                ALLOC_BYTES.load(AtomicOrdering::Relaxed),
            );
            let da: Vec<u64> = a1.iter().zip(&a0).map(|(x, y)| (x - y) / reps as u64).collect();
            let df: Vec<u64> = f1.iter().zip(&f0).map(|(x, y)| (x - y) / reps as u64).collect();
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{:?}",
                family,
                m,
                probe.steps,
                probe.nfev,
                da.iter().sum::<u64>(),
                df.iter().sum::<u64>(),
                (b1 - b0) / reps as u64,
                da,
                df
            );
        }
    }
}

use nalgebra::{DMatrix, DVector};
use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

struct Case {
    expr: &'static str,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    if n == 1 {
        return vec![lo];
    }
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

/// Same shapes as bench/gate/workload.py _synthetic: x = linspace(0.05, 2, m),
/// truth ~ U[0.3, 1.7]^4, p0 = truth * U[0.87, 1.13]^4, parameters trimmed to the
/// family's count. (Own RNG stream; shapes/counts identical, draws are not numpy's.)
fn make_case(family: &str, m: usize) -> Case {
    let seed = 57_013u64
        ^ (family.bytes().fold(0u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64)) << 8)
        ^ m as u64;
    let mut rng = Rng(seed.max(1));
    let truth: Vec<f64> = (0..4).map(|_| rng.range(0.3, 1.7)).collect();
    let factors: Vec<f64> = (0..4).map(|_| rng.range(0.87, 1.13)).collect();
    let (a, b, c, d) = (truth[0], truth[1], truth[2], truth[3]);
    let (expr, count): (&'static str, usize) = match family {
        "linear" => ("a*x + b*x^2 + c", 3),
        "exp" => ("a*exp(-b*x) + c", 3),
        "gaussian" => ("a*exp(-b*(x-c)^2) + d", 4),
        "rational" => ("a/(1+b*x) + c", 3),
        "damped" => ("a*exp(-b*x)*sin(c*x) + d", 4),
        "sigmoid" => ("a/(1+exp(-b*(x-c))) + d", 4),
        "power" => ("a*x^b + c", 3),
        other => panic!("unknown family {other}"),
    };
    let x = linspace(m, 0.05, 2.0);
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| match family {
            "linear" => a * xi + b * xi * xi + c,
            "exp" => a * (-b * xi).exp() + c,
            "gaussian" => a * (-b * (xi - c).powi(2)).exp() + d,
            "rational" => a / (1.0 + b * xi) + c,
            "damped" => a * (-b * xi).exp() * (c * xi).sin() + d,
            "sigmoid" => a / (1.0 + (-b * (xi - c)).exp()) + d,
            "power" => a * xi.powf(b) + c,
            _ => unreachable!(),
        })
        .collect();
    let p0: Vec<f64> = truth
        .iter()
        .zip(&factors)
        .take(count)
        .map(|(t, f)| t * f)
        .collect();
    Case {
        expr,
        x,
        y,
        p0,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Median per-call nanoseconds over `reps` single calls.
fn med_ns(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut ts = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1e9);
    }
    median(ts)
}

/// Best per-call nanoseconds: min over batches of (batch_time / batch_calls).
fn best_ns(calls: usize, batches: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..calls {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / calls as f64);
    }
    best
}

fn batch_calls(m: usize) -> usize {
    (200_000 / m.max(1)).clamp(50, 20_000)
}

/// Kernel micro for the refine matvecs: Mul (alloc) vs mul_to vs gemv into a
/// recycled buffer, and tr_mul vs tr_mul_to; also checks bitwise equality.
/// 8-accumulator dot replicating nalgebra `dotx` reduction order over slices.
fn dot8(x: &[f64], y: &[f64]) -> f64 {
    let mut acc0 = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;
    let mut acc3 = 0.0f64;
    let mut acc4 = 0.0f64;
    let mut acc5 = 0.0f64;
    let mut acc6 = 0.0f64;
    let mut acc7 = 0.0f64;
    let mut i = 0usize;
    while x.len() - i >= 8 {
        acc0 += x[i] * y[i];
        acc1 += x[i + 1] * y[i + 1];
        acc2 += x[i + 2] * y[i + 2];
        acc3 += x[i + 3] * y[i + 3];
        acc4 += x[i + 4] * y[i + 4];
        acc5 += x[i + 5] * y[i + 5];
        acc6 += x[i + 6] * y[i + 6];
        acc7 += x[i + 7] * y[i + 7];
        i += 8;
    }
    let mut res = 0.0f64;
    res += acc0 + acc4;
    res += acc1 + acc5;
    res += acc2 + acc6;
    res += acc3 + acc7;
    while i < x.len() {
        res += x[i] * y[i];
        i += 1;
    }
    res
}

fn dot_seq(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (a, b) in x.iter().zip(y) {
        s += a * b;
    }
    s
}

fn micro2() {
    // gram dot: column().dot() vs slice dot8 vs slice seq -- bits + speed
    for &m in &[20usize, 42, 96, 128, 210, 512, 1024, 2000] {
        let n = 3usize;
        let a = DMatrix::<f64>::from_fn(m, n, |i, j| {
            ((i * 31 + j * 57 + 11) % 997) as f64 * 0.0037 - 1.23
        });
        let cols: Vec<&[f64]> = (0..n).map(|j| &a.as_slice()[j * m..(j + 1) * m]).collect();
        let mut bits8 = true;
        let mut bitsseq = true;
        for i in 0..n {
            for j in 0..n {
                let want = a.column(i).dot(&a.column(j));
                if dot8(cols[i], cols[j]).to_bits() != want.to_bits() {
                    bits8 = false;
                }
                if dot_seq(cols[i], cols[j]).to_bits() != want.to_bits() {
                    bitsseq = false;
                }
            }
        }
        let calls = batch_calls(m);
        let t_col = best_ns(calls, 7, || {
            black_box(a.column(0).dot(&a.column(2)));
        });
        let t_dot8 = best_ns(calls, 7, || {
            black_box(dot8(cols[0], cols[2]));
        });
        let t_seq = best_ns(calls, 7, || {
            black_box(dot_seq(cols[0], cols[2]));
        });
        println!("dot m={m}: column_dot={t_col:.0} slice_dot8={t_dot8:.0} slice_seq={t_seq:.0} bits8={bits8} bitsseq={bitsseq}");
    }
    // tr_mul (A^T b) manual dot8 per column vs nalgebra tr_mul / tr_mul_to
    for &m in &[20usize, 128, 512, 2000] {
        for &n in &[2usize, 3] {
            let a = DMatrix::<f64>::from_fn(m, n, |i, j| ((i * 17 + j * 41) % 613) as f64 * 0.0019 - 0.4);
            let b = DVector::<f64>::from_fn(m, |i, _| ((i * 7) % 89) as f64 * 0.01 - 0.3);
            let want = a.tr_mul(&b);
            let mut man = DVector::<f64>::zeros(n);
            let slice = a.as_slice();
            for j in 0..n {
                man[j] = dot8(&slice[j * m..(j + 1) * m], b.as_slice());
            }
            let bits_man = man.iter().zip(want.iter()).all(|(x, y)| x.to_bits() == y.to_bits());
            // Ax gemv manual sequential-j
            let x = DVector::<f64>::from_fn(n, |_, j| 0.31 + j as f64 * 0.7);
            let want_ax = &a * &x;
            let mut ax = vec![0.0f64; m];
            for i in 0..m {
                let mut t = slice[i] * x[0];
                if n > 1 {
                    t += slice[m + i] * x[1];
                }
                if n > 2 {
                    t += slice[2 * m + i] * x[2];
                }
                ax[i] = t;
            }
            let bits_ax = ax.iter().zip(want_ax.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            let mut ax2 = vec![0.0f64; m];
            for i in 0..m {
                let mut t = slice[i] * x[0];
                if n > 1 {
                    t = t.mul_add(slice[m + i], x[1]);
                }
                if n > 2 {
                    t = t.mul_add(slice[2 * m + i], x[2]);
                }
                ax2[i] = t;
            }
            let bits_ax_fma = ax2.iter().zip(want_ax.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            let calls = batch_calls(m);
            let t_tr = best_ns(calls, 7, || {
                black_box(a.tr_mul(&b));
            });
            let t_trman = best_ns(calls, 7, || {
                let slice = a.as_slice();
                for j in 0..n {
                    man[j] = dot8(&slice[j * m..(j + 1) * m], b.as_slice());
                }
                black_box(man[0]);
            });
            let t_ax = best_ns(calls, 7, || {
                black_box(&a * &x);
            });
            let t_axman = best_ns(calls, 7, || {
                let slice = a.as_slice();
                for i in 0..m {
                    let mut t = slice[i] * x[0];
                    if n > 1 {
                        t += slice[m + i] * x[1];
                    }
                    if n > 2 {
                        t += slice[2 * m + i] * x[2];
                    }
                    ax[i] = t;
                }
                black_box(ax[0]);
            });
            println!("gemv/trmul m={m} n={n}: trmul={t_tr:.0} trmul_dot8={t_trman:.0} bits_trmul={} ax={t_ax:.0} ax_manual={t_axman:.0} bits_ax={bits_ax} bits_ax_fma={bits_ax_fma}", bits_man);
        }
    }
    // Dyn cholesky clone+factor+solve overhead for tiny n
    for &n in &[1usize, 2, 3, 4] {
        let ata = DMatrix::<f64>::from_fn(n, n, |i, j| {
            if i == j {
                2.0 + (i as f64) * 0.3
            } else {
                0.1 * ((i + j) as f64)
            }
        });
        let g = DVector::<f64>::from_fn(n, |i, _| 1.0 + i as f64);
        let want = {
            let mut d = ata.clone();
            for i in 0..n {
                d[(i, i)] += 0.01;
            }
            let chol = d.cholesky().unwrap();
            let mut rhs = -&g;
            chol.solve_mut(&mut rhs);
            rhs
        };
        let calls = 20000usize;
        let t_clonechol = best_ns(calls, 7, || {
            if let Some(c) = ata.clone().cholesky() {
                black_box(c.l_dirty()[(0, 0)]);
            }
        });
        let t_chol = best_ns(calls, 7, || {
            if let Some(c) = ata.clone().cholesky() {
                let mut rhs = -&g;
                c.solve_mut(&mut rhs);
                black_box(rhs[0]);
            }
        });
        let t_gramalloc = best_ns(calls, 7, || {
            black_box(DMatrix::<f64>::zeros(n, n));
        });
        let t_gclone = best_ns(calls, 7, || {
            black_box(g.clone());
        });
        println!("chol n={n}: clone+chol={t_clonechol:.0} clone+chol+solve={t_chol:.0} zeros_alloc={t_gramalloc:.0} vec_clone={t_gclone:.0} want={:?}", want.as_slice());
    }
}

fn micro() {
    for &m in &[20usize, 128, 512] {
        for &n in &[1usize, 2, 3] {
            let a = DMatrix::<f64>::from_fn(m, n, |i, j| ((i * 7 + j * 13) % 101) as f64 * 0.01 - 0.5);
            let x = DVector::<f64>::from_fn(n, |_, j| 0.3 + j as f64);
            let want = &a * &x;
            let mut out = DVector::<f64>::zeros(m);
            a.mul_to(&x, &mut out);
            let eq_mul_to = out.iter().zip(want.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            let mut out2 = DVector::<f64>::zeros(m);
            out2.gemv(1.0, &a, &x, 0.0);
            let eq_gemv = out2.iter().zip(want.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            let t = &a.tr_mul(&want);
            let mut rout = DVector::<f64>::zeros(n);
            a.tr_mul_to(&want, &mut rout);
            let eq_tr = rout.iter().zip(t.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            // Poison test: does beta=0 gemm/gemv read the recycled buffer?
            let mut pout = DVector::<f64>::from_element(m, f64::INFINITY);
            a.mul_to(&x, &mut pout);
            let eq_inf_mul_to = pout.iter().zip(want.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            let mut pout2 = DVector::<f64>::from_element(m, f64::NAN);
            pout2.gemv(1.0, &a, &x, 0.0);
            let eq_nan_gemv = pout2.iter().zip(want.iter()).all(|(p, q)| p.to_bits() == q.to_bits());
            let calls = batch_calls(m);
            let t_mul = best_ns(calls, 7, || {
                black_box(&a * &x);
            });
            let t_mul_to = best_ns(calls, 7, || {
                out.fill(0.0);
                a.mul_to(&x, &mut out);
                black_box(out[0]);
            });
            let t_mul_to_nf = best_ns(calls, 7, || {
                a.mul_to(&x, &mut out);
                black_box(out[0]);
            });
            let t_gemv = best_ns(calls, 7, || {
                out.fill(0.0);
                out.gemv(1.0, &a, &x, 0.0);
                black_box(out[0]);
            });
            let t_gemv_nf = best_ns(calls, 7, || {
                out.gemv(1.0, &a, &x, 0.0);
                black_box(out[0]);
            });
            let t_tr = best_ns(calls, 7, || {
                black_box(a.tr_mul(&want));
            });
            let t_tr_to = best_ns(calls, 7, || {
                a.tr_mul_to(&want, &mut rout);
                black_box(rout[0]);
            });
            println!(
                "m={m} n={n}: mul_alloc={t_mul:.0} mul_to={t_mul_to:.0} mul_to_nofill={t_mul_to_nf:.0} gemv={t_gemv:.0} gemv_nofill={t_gemv_nf:.0} trmul_alloc={t_tr:.0} trmul_to={t_tr_to:.0} bits: mul_to={eq_mul_to} gemv={eq_gemv} tr_to={eq_tr} poison: mul_to_inf={eq_inf_mul_to} gemv_nan={eq_nan_gemv}"
            );
        }
    }
}

fn main() {
    if std::env::var_os("SMALLBENCH_COUNT").is_some() {
        count_mode();
        return;
    }
    if std::env::var_os("SMALLBENCH_MICRO").is_some() {
        micro2();
        micro();
        return;
    }
    if let Ok(spec) = std::env::var("SMALLBENCH_LOOP") {
        // spec: family,m  -- loop fits until killed (for `sample` profiling)
        let (fam, m) = spec.split_once(',').unwrap();
        let m: usize = m.parse().unwrap();
        let case = make_case(fam, m);
        let model = compile(case.expr, &["x".to_string()], None).unwrap();
        let opts = FitOptions {
            budget_ms: 25.0,
            record_history: false,
            lower: None,
            upper: None,
        };
        loop {
            let d = Data {
                x: vec![case.x.clone()],
                y: case.y.clone(),
                w: None,
                p0: Some(case.p0.clone()),
            };
            black_box(model.fit(d, &opts).unwrap());
        }
    }
    let filter = std::env::args().nth(1).unwrap_or_default();
    let families = ["linear", "exp", "gaussian", "rational", "damped", "sigmoid", "power"];
    let sizes = [20usize, 42, 96, 128, 210, 512, 1024, 2000];
    println!(
        "# smallbench: median fit ns (compile excluded, fresh Problem per fit, budget 25ms, no history)"
    );
    println!("# family\tm\tp\troute\tfit_ns\tfit_excl_clone_ns\tsteps\tnfev\tstatus\tloss\tparams");
    // aggregate (m <= 512) sums in ns, for share-of-fit totals
    let (mut agg_fit, mut agg_bind, mut agg_tape, mut agg_proj, mut agg_inferred) =
        (0.0, 0.0, 0.0, 0.0, 0.0);

    for family in families {
        for &m in &sizes {
            if !filter.is_empty() && !family.contains(&filter) && !m.to_string().contains(&filter) {
                continue;
            }
            let case = make_case(family, m);
            let p = case.p0.len();
            let model = compile(case.expr, &["x".to_string()], None).unwrap();
            let opts = FitOptions {
                budget_ms: 25.0,
                record_history: false,
                lower: None,
                upper: None,
            };
            let data = || Data {
                x: vec![case.x.clone()],
                y: case.y.clone(),
                w: None,
                p0: Some(case.p0.clone()),
            };
            // probe for reps, then warm, then median
            let probe = model.fit(data(), &opts).unwrap();
            let reps = ((60_000.0 / probe.time_ms.max(0.001)).ceil() as usize).clamp(21, 4001);
            for _ in 0..5 {
                black_box(model.fit(data(), &opts).unwrap());
            }
            let mut times = Vec::with_capacity(reps);
            let mut last = probe.clone();
            for _ in 0..reps {
                let d = data();
                let t0 = Instant::now();
                last = model.fit(d, &opts).unwrap();
                times.push(t0.elapsed().as_secs_f64() * 1e9);
            }
            let fit_ns = median(times);

            // ---- breakdown pieces ----
            let calls = batch_calls(m);
            let clone_ns = best_ns(calls, 7, || {
                black_box(vec![case.x.clone()]);
                black_box(case.y.clone());
            });
            let new_ns = med_ns(51, || {
                let prob = Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
                black_box(prob.m);
            }) - clone_ns;

            // fresh problem for tape timings (route from its lin set)
            let mut prob = Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
            let route = if prob.lin.is_empty() {
                "full"
            } else if prob.nonlin.is_empty() {
                "linear"
            } else {
                "separable"
            };
            let k = prob.lin.len();
            let mut out = vec![0.0; m];
            let mut jac = DMatrix::zeros(m, p);
            let mut jacnl = DMatrix::zeros(m, p - k);
            let mut phi = DMatrix::zeros(m, k);
            let mut cvec = vec![0.0; m];

            let t_sep = if k > 0 {
                prob.separable_target(&case.p0, &mut cvec, &mut phi);
                best_ns(calls, 7, || {
                    prob.separable_target(&case.p0, &mut cvec, &mut phi);
                    black_box(phi[(0, 0)]);
                })
            } else {
                0.0
            };
            let t_resid = best_ns(calls, 7, || {
                black_box(prob.residual(&case.p0, &mut out));
            });
            let t_jac = best_ns(calls, 7, || {
                prob.jacobian(&case.p0, &mut jac);
                black_box(jac[(0, 0)]);
            });
            let t_jacnl = if p > k {
                best_ns(calls, 7, || {
                    prob.jacobian_nonlinear(&case.p0, &mut jacnl);
                    black_box(jacnl[(0, 0)]);
                })
            } else {
                0.0
            };
            // projected_fit / linear_fit proxy: same phi at p0
            let mut target = DVector::zeros(m);
            for i in 0..m {
                target[i] = prob.y_eff[i] - cvec[i];
            }
            let mut resid_buf = DVector::zeros(m);
            let t_linfit = if k > 0 {
                // Replica of linalg::normal_fit (pub(crate) core of linear_fit /
                // projected_fit): identical call sequence — gram dots, cholesky,
                // pivot check, tr_mul, solve, refine through a*(a*x) — so alloc
                // and compute counts match the in-crate function.
                fn normal_fit_proxy(a: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>> {
                    let mut gmat = DMatrix::zeros(a.ncols(), a.ncols());
                    for i in 0..a.ncols() {
                        for j in i..a.ncols() {
                            gmat[(i, j)] = a.column(i).dot(&a.column(j));
                            gmat[(j, i)] = gmat[(i, j)];
                        }
                    }
                    let chol = gmat.cholesky()?;
                    let pivots = chol.l_dirty().diagonal();
                    if !pivots.iter().all(|v| v.is_finite())
                        || pivots.min() <= 1e-5 * pivots.max()
                    {
                        return None;
                    }
                    let g = a.tr_mul(b);
                    let mut x = chol.solve(&g);
                    let mut dr = a.tr_mul(&(a * &x));
                    for (entry, &gradient) in dr.iter_mut().zip(g.iter()) {
                        *entry = gradient - *entry;
                    }
                    chol.solve_mut(&mut dr);
                    x += dr;
                    x.iter().all(|v| v.is_finite()).then_some(x)
                }
                best_ns(calls, 7, || {
                    if let Some(x) = normal_fit_proxy(&phi, &target) {
                        resid_buf.copy_from(&target);
                        resid_buf.gemv(-1.0, &phi, &x, 1.0);
                        black_box(resid_buf[0]);
                    }
                })
            } else {
                0.0
            };

            // Per-iteration LM sequence replica (separable route): VarPro jacobian
            // projection algebra + core scaling + LmFactor::new + one Normal step,
            // mirroring the exact nalgebra call sequences in varpro.rs/core.rs/
            // linalg.rs at p0 state. Attributes the inferred remainder.
            let beta = p - k;
            let lm_seq_ns = if route == "separable" && beta > 0 {
                fn gram_of(a: &DMatrix<f64>) -> DMatrix<f64> {
                    let mut g = DMatrix::zeros(a.ncols(), a.ncols());
                    for i in 0..a.ncols() {
                        for j in i..a.ncols() {
                            g[(i, j)] = a.column(i).dot(&a.column(j));
                            g[(j, i)] = g[(i, j)];
                        }
                    }
                    g
                }
                let chol_phi = gram_of(&phi).cholesky().unwrap();
                let dnl = jacnl.clone();
                let r_vec = resid_buf.clone();
                let mut js = DMatrix::<f64>::zeros(m, beta);
                let mut d = DVector::<f64>::zeros(beta);
                let mut cnorm = DVector::<f64>::zeros(beta);
                let mut grad = DVector::<f64>::zeros(beta);
                let mut stepv = DVector::<f64>::zeros(beta);
                best_ns(calls, 7, || {
                    // VarPro::jacobian, Normal projection path
                    let xtd = chol_phi.solve(&phi.tr_mul(&dnl));
                    js.copy_from(&dnl);
                    js.gemm(-1.0, &phi, &xtd, 1.0);
                    // core::scale_and_max_cosine
                    for (j, (mut column, scale)) in js.column_iter_mut().zip(d.iter_mut()).enumerate() {
                        let norm = column.norm();
                        *scale = (*scale).max(if norm > 0.0 { norm } else { 1.0 });
                        column.unscale_mut(*scale);
                        cnorm[j] = if norm > 0.0 { norm / *scale } else { 0.0 };
                    }
                    js.tr_mul_to(&r_vec, &mut grad);
                    black_box(grad[0]);
                    // LmFactor::new, Normal path (pivot ratios pass at p0 for these)
                    let ata = gram_of(&js);
                    let pivots_ok = ata.clone().cholesky().is_some_and(|c| {
                        let pv = c.l_dirty().diagonal();
                        pv.min() > 1e-2 * pv.max()
                    });
                    black_box(pivots_ok);
                    let g = grad.clone();
                    // LmFactor::step, Normal path with refine (beta < 4)
                    let lambda = 1e-3;
                    let mut damped = ata.clone();
                    for i in 0..damped.ncols() {
                        damped[(i, i)] += lambda;
                    }
                    if let Some(chol) = damped.cholesky() {
                        stepv.copy_from(&g);
                        stepv.scale_mut(-1.0);
                        chol.solve_mut(&mut stepv);
                        let mut rr = js.tr_mul(&(&js * &stepv));
                        for ((entry, &gradient), &st) in rr.iter_mut().zip(g.iter()).zip(stepv.iter()) {
                            *entry = (-*entry - gradient) - st * lambda;
                        }
                        chol.solve_mut(&mut rr);
                        stepv += rr;
                    }
                    black_box(stepv[0]);
                })
            } else {
                0.0
            };

            // ---- pivot probes: which linalg path actually runs at p0? ----
            // phi gram (projected_fit/normal_fit, threshold NORMAL_PIVOT_RATIO=1e-5)
            // and projected+scaled js gram (LmFactor::new, threshold 1e-2).
            let pivot_probe = if k > 0 {
                let mut gphi = DMatrix::<f64>::zeros(k, k);
                for i in 0..k {
                    for j in i..k {
                        gphi[(i, j)] = phi.column(i).dot(&phi.column(j));
                        gphi[(j, i)] = gphi[(i, j)];
                    }
                }
                let phi_ratio = gphi.clone().cholesky().map(|c| {
                    let pv = c.l_dirty().diagonal();
                    pv.min() / pv.max()
                });
                // alpha at p0 via the same normal-equations core, full theta,
                // nonlinear jacobian, Kaufman projection, MINPACK scaling.
                let js_probe = if p > k {
                    let chol_phi = gphi.clone().cholesky();
                    let alpha = chol_phi.as_ref().map(|c| c.solve(&phi.tr_mul(&target)));
                    match alpha {
                        Some(alpha) => {
                            let mut theta = case.p0.clone();
                            theta[prob.lin[0]] = alpha[0];
                            if k > 1 {
                                theta[prob.lin[1]] = alpha[1];
                            }
                            let mut dnl2 = DMatrix::<f64>::zeros(m, p - k);
                            prob.jacobian_nonlinear(&theta, &mut dnl2);
                            let mut js2 = dnl2.clone();
                            if let Some(c) = &chol_phi {
                                let xtd = c.solve(&phi.tr_mul(&dnl2));
                                js2.gemm(-1.0, &phi, &xtd, 1.0);
                            }
                            for j in 0..js2.ncols() {
                                let nrm = js2.column(j).norm();
                                if nrm > 0.0 {
                                    js2.column_mut(j).unscale_mut(nrm);
                                }
                            }
                            let mut gj = DMatrix::<f64>::zeros(js2.ncols(), js2.ncols());
                            for i in 0..gj.ncols() {
                                for j in i..gj.ncols() {
                                    gj[(i, j)] = js2.column(i).dot(&js2.column(j));
                                    gj[(j, i)] = gj[(i, j)];
                                }
                            }
                            gj.cholesky().map(|c| {
                                let pv = c.l_dirty().diagonal();
                                pv.min() / pv.max()
                            })
                        }
                        None => None,
                    }
                } else {
                    None
                };
                format!(
                    "phi_pivot_ratio={:?} js_pivot_ratio={:?}",
                    phi_ratio.map(|v| format!("{v:.3e}")),
                    js_probe.map(|v| format!("{v:.3e}"))
                )
            } else {
                String::new()
            };

            // direct-fit probe: Problem::new + fit::fit + Tracker (no catch_unwind,
            // no FitResult construction/clones), median of single calls.
            let direct_ns = {
                let doclose = reps.min(401);
                let mut ts = Vec::with_capacity(doclose);
                for _ in 0..doclose {
                    let t0 = Instant::now();
                    let mut pr =
                        Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
                    let mut tr = symbfitrs::tracker::Tracker::new(25.0, pr.inv_scale);
                    tr.record_history = false;
                    black_box(symbfitrs::fit::fit(&mut pr, &case.p0, &mut tr));
                    ts.push(t0.elapsed().as_secs_f64() * 1e9);
                }
                median(ts)
            };

            // cold first-eval excess (median over fresh problems, first call minus steady)
            let cold_median = |which: &str| -> f64 {
                let mut firsts = Vec::new();
                for _ in 0..25 {
                    let mut fp =
                        Problem::new(&model, vec![case.x.clone()], case.y.clone(), None).unwrap();
                    let t0 = Instant::now();
                    match which {
                        "sep" => {
                            let (mut cc, mut pp) = (vec![0.0; m], DMatrix::zeros(m, k));
                            fp.separable_target(&case.p0, &mut cc, &mut pp);
                            black_box(pp[(0, 0)]);
                        }
                        "jacnl" => {
                            let mut jj = DMatrix::zeros(m, p - k);
                            fp.jacobian_nonlinear(&case.p0, &mut jj);
                            black_box(jj[(0, 0)]);
                        }
                        _ => {
                            let mut oo = vec![0.0; m];
                            black_box(fp.residual(&case.p0, &mut oo));
                        }
                    }
                    firsts.push(t0.elapsed().as_secs_f64() * 1e9);
                }
                median(firsts)
            };
            let cold_sep = (cold_median("sep") - t_sep).max(0.0);
            let cold_jacnl = if p > k {
                (cold_median("jacnl") - t_jacnl).max(0.0)
            } else {
                0.0
            };
            let cold_resid = (cold_median("resid") - t_resid).max(0.0);

            let (steps, nfev) = (last.steps as f64, last.nfev as f64);
            let iters = steps + 1.0;
            let (tape_ns, proj_ns, cold_ns) = match route {
                "linear" => (t_sep, t_linfit, cold_sep),
                "separable" => (
                    nfev * t_sep + iters * t_jacnl,
                    nfev * t_linfit,
                    cold_sep + cold_jacnl,
                ),
                _ => (nfev * t_resid + iters * t_jac, 0.0, cold_resid + cold_jacnl),
            };
            let bind_ns = clone_ns + new_ns.max(0.0) + cold_ns;
            let inferred_ns = fit_ns - bind_ns - tape_ns - proj_ns;
            let lm_seq_total_ns = iters * lm_seq_ns;
            let unexplained_ns = inferred_ns - lm_seq_total_ns;

            let params: Vec<String> = last.params.iter().map(|v| format!("{v:.17e}")).collect();
            println!(
                "{}\t{}\t{}\t{}\t{:.0}\t{:.0}\t{}\t{}\t{}\t{:.17e}\t{}",
                family, m, p, route, fit_ns, (fit_ns - clone_ns).max(0.0), last.steps, last.nfev,
                last.status, last.loss, params.join(",")
            );
            println!(
                "#   breakdown_ns clone={:.0} new_net={:.0} cold_sep_excess={:.0} cold_jacnl_excess={:.0} cold_resid_excess={:.0} \
                 t_sep={:.0} t_resid={:.0} t_jac={:.0} t_jacnl={:.0} t_linfit_proxy={:.0} direct_fit={:.0} {} \
                 => bind={:.0} tape={:.0} projfit={:.0} inferred_lm_rest={:.0} lm_seq_replica_per_iter={:.0} unexplained={:.0} (fit={:.0})",
                clone_ns,
                new_ns.max(0.0),
                cold_sep,
                cold_jacnl,
                cold_resid,
                t_sep,
                t_resid,
                t_jac,
                t_jacnl,
                t_linfit,
                direct_ns,
                pivot_probe,
                bind_ns,
                tape_ns,
                proj_ns,
                inferred_ns,
                lm_seq_ns,
                unexplained_ns,
                fit_ns
            );
            if m <= 512 {
                agg_fit += fit_ns;
                agg_bind += bind_ns;
                agg_tape += tape_ns;
                agg_proj += proj_ns;
                agg_inferred += inferred_ns;
            }
        }
    }
    if agg_fit > 0.0 {
        println!(
            "# AGGREGATE m<=512 (time-weighted shares of fit): fit_ns={:.0} bind={:.1}% tape={:.1}% projfit_proxy={:.1}% inferred_lm_rest={:.1}%",
            agg_fit,
            100.0 * agg_bind / agg_fit,
            100.0 * agg_tape / agg_fit,
            100.0 * agg_proj / agg_fit,
            100.0 * agg_inferred / agg_fit
        );
    }
}
