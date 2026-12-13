//! Micro-benchmarks for log / log1p kernel candidates (round 3 probe).
//! Forms: scalar accumulation loop, slice map (random args), slice map (sorted args),
//! following fastmath.rs patterns. Tape tag 6 (Log) currently calls f64::ln.
//!
//! Candidates:
//! - ln_mul9:    copied log2_kernel (fastmath.rs, 9-term atanh) * LN2.
//! - ln_split9:  ee*LN2_HI + ee*LN2_LO + 2*atanh(u) in one extraction (no log2 round-trip),
//!               branchy extraction (original) and branchless (_bl) variants.
//! - ln_naive9:  ee*LN2 + 2*atanh(u) (single-constant form; isolates the HI/LO split effect).
//! - ln_splitK:  split form with K atanh terms (cheap classes K=4,5,6,7).
//! - log1p_directK: 2*atanh(x/(2+x)), K terms. No range reduction.
//! - log1p_rrK:  range-reduced log1p. With 1+x = m*2^ee, m in [sqrt(1/2),sqrt(2)),
//!               atanh argument u = (m-1)/(m+1) is formed as
//!               (x + (1-2^ee)) / (x + (1+2^ee)) directly from x, NOT from the rounded
//!               mantissa of (1+x). For ee=0 this is exactly x/(2+x) (small-x rel accuracy
//!               preserved); for large |ee| the lost low bits of (1+-2^ee) are negligible
//!               because ulp(result) is then large. Result = ee*ln2_hi/lo + 2*atanh(u), K terms.
//! - log1p_lnnaive: ln_split9(1+x) composition (expected to die on small x).
//!
//! Domains are documented per kernel; out-of-domain lanes (x<=0 / subnormal for ln,
//! x<=-1 / 1+x subnormal for log1p, non-finite) return garbage and would need the
//! round-1/2 branchless-kernel + fixup-scan treatment in any production version.

use std::hint::black_box;
use std::time::Instant;

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const LN2: f64 = 0.6931471805599453;
const SQRT_2: f64 = 1.4142135623730951;
const TWO_OVER_LN2: f64 = 2.8853900817779268;

// ---- copied log2 kernel (fastmath.rs log2_kernel, verbatim) -------------------

#[inline(always)]
fn log2_kernel(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1023u64 << 52)); // [1,2)
    let big = mant > SQRT_2;
    let mm = if big { mant * 0.5 } else { mant };
    let ee = e + if big { 1 } else { 0 };
    let u = (mm - 1.0) / (mm + 1.0);
    let z = u * u;
    // atanh(u) = u(1 + z/3 + z^2/5 + ...), 9 terms
    let mut p: f64 = 1.0 / 17.0;
    p = f64::mul_add(1.0 / 15.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 13.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 11.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 9.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 7.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 5.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 3.0, 1.0, p * z);
    p = f64::mul_add(1.0, 1.0, p * z);
    ee as f64 + TWO_OVER_LN2 * u * p
}

// ---- atanh series, K terms (same Horner idiom; K const-generic unrolls) -------

const fn coef(i: usize) -> f64 {
    1.0 / ((2 * i + 1) as f64)
}

#[inline(always)]
fn atanh_poly<const K: usize>(u: f64) -> f64 {
    let z = u * u;
    let mut p = coef(K - 1);
    let mut i = K - 1;
    while i > 0 {
        i -= 1;
        p = coef(i).mul_add(1.0, p * z);
    }
    u * p
}

// ---- extraction: x = m * 2^ee, m in [sqrt(1/2), sqrt(2)), u = (m-1)/(m+1) ----

#[inline(always)]
fn extract_branchy(x: f64) -> (i64, f64) {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1023u64 << 52)); // [1,2)
    let big = mant > SQRT_2;
    let mm = if big { mant * 0.5 } else { mant };
    (e + if big { 1 } else { 0 }, (mm - 1.0) / (mm + 1.0))
}

#[inline(always)]
fn extract_bl(x: f64) -> (i64, f64) {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant_bits = (bits & !(0x7ffu64 << 52)) | (1023u64 << 52); // [1,2)
    let big = mant_bits > SQRT_2.to_bits();
    let mask = 0u64.wrapping_sub(big as u64);
    let mm_bits = (mant_bits & !mask) | ((mant_bits - (1u64 << 52)) & mask);
    let ee = e + (mask >> 63) as i64;
    let mm = f64::from_bits(mm_bits);
    (ee, (mm - 1.0) / (mm + 1.0))
}

#[inline(always)]
fn ee_bl(y: f64) -> i64 {
    let bits = y.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant_bits = (bits & !(0x7ffu64 << 52)) | (1023u64 << 52);
    let big = mant_bits > SQRT_2.to_bits();
    e + (big as u64) as i64
}

#[inline(always)]
fn ee_branchy(y: f64) -> i64 {
    let bits = y.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1023u64 << 52));
    e + if mant > SQRT_2 { 1 } else { 0 }
}

// ---- ln kernels (x > 0, normal) ------------------------------------------------

#[inline(always)]
fn ln_mul9(x: f64) -> f64 {
    log2_kernel(x) * LN2
}

#[inline(always)]
fn ln_split9(x: f64) -> f64 {
    let (ee, u) = extract_branchy(x);
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh_poly::<9>(u)))
}

#[inline(always)]
fn ln_split9_bl(x: f64) -> f64 {
    let (ee, u) = extract_bl(x);
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh_poly::<9>(u)))
}

#[inline(always)]
fn ln_split9_add(x: f64) -> f64 {
    let (ee, u) = extract_bl(x);
    let ef = ee as f64;
    ef * LN2_HI + ef * LN2_LO + 2.0 * atanh_poly::<9>(u)
}

#[inline(always)]
fn ln_naive9(x: f64) -> f64 {
    let (ee, u) = extract_bl(x);
    (ee as f64).mul_add(LN2, 2.0 * atanh_poly::<9>(u))
}

#[inline(always)]
fn ln_splitk<const K: usize>(x: f64) -> f64 {
    let (ee, u) = extract_bl(x);
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh_poly::<K>(u)))
}

// ---- log1p kernels (x > -1, 1+x normal positive) ------------------------------

#[inline(always)]
fn log1p_direct<const K: usize>(x: f64) -> f64 {
    let u = x / (2.0 + x);
    2.0 * atanh_poly::<K>(u)
}

#[inline(always)]
fn log1p_rr<const K: usize>(x: f64) -> f64 {
    let ee = ee_branchy(1.0 + x);
    let pow2 = f64::from_bits(((ee + 1023) as u64) << 52);
    let u = (x + (1.0 - pow2)) / (x + (1.0 + pow2));
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh_poly::<K>(u)))
}

#[inline(always)]
fn log1p_rr_bl<const K: usize>(x: f64) -> f64 {
    let ee = ee_bl(1.0 + x);
    let pow2 = f64::from_bits(((ee + 1023) as u64) << 52);
    let u = (x + (1.0 - pow2)) / (x + (1.0 + pow2));
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh_poly::<K>(u)))
}

#[inline(always)]
fn log1p_lnnaive(x: f64) -> f64 {
    ln_split9(1.0 + x)
}

// dispatchers for sweeps
fn log1p_direct_k(k: usize, x: f64) -> f64 {
    match k {
        2 => log1p_direct::<2>(x),
        3 => log1p_direct::<3>(x),
        4 => log1p_direct::<4>(x),
        5 => log1p_direct::<5>(x),
        6 => log1p_direct::<6>(x),
        8 => log1p_direct::<8>(x),
        10 => log1p_direct::<10>(x),
        12 => log1p_direct::<12>(x),
        14 => log1p_direct::<14>(x),
        16 => log1p_direct::<16>(x),
        20 => log1p_direct::<20>(x),
        24 => log1p_direct::<24>(x),
        32 => log1p_direct::<32>(x),
        _ => unreachable!(),
    }
}

fn log1p_rr_k(k: usize, x: f64) -> f64 {
    match k {
        3 => log1p_rr_bl::<3>(x),
        4 => log1p_rr_bl::<4>(x),
        5 => log1p_rr_bl::<5>(x),
        6 => log1p_rr_bl::<6>(x),
        7 => log1p_rr_bl::<7>(x),
        8 => log1p_rr_bl::<8>(x),
        9 => log1p_rr_bl::<9>(x),
        _ => unreachable!(),
    }
}

fn ln_splitk_k(k: usize, x: f64) -> f64 {
    match k {
        3 => ln_splitk::<3>(x),
        4 => ln_splitk::<4>(x),
        5 => ln_splitk::<5>(x),
        6 => ln_splitk::<6>(x),
        7 => ln_splitk::<7>(x),
        8 => ln_splitk::<8>(x),
        9 => ln_splitk::<9>(x),
        _ => unreachable!(),
    }
}

// ---- bench harness (copied from fastmath.rs) -----------------------------------

#[inline(never)]
fn bench_scalar(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for &x in xs {
        acc += f(x);
    }
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        let mut a = 0.0f64;
        for _ in 0..8 {
            for &x in xs {
                a += f(x);
            }
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64));
        acc += a;
    }
    black_box(acc);
    best
}

#[inline(never)]
fn bench_map1(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    let mut out = vec![0.0f64; xs.len()];
    let kern = |out: &mut [f64]| {
        for (d, &s) in out.iter_mut().zip(xs.iter()) {
            *d = f(s);
        }
    };
    kern(&mut out);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            kern(&mut out);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64));
    }
    black_box(out[0]);
    best
}

fn rng_xs(n: usize, lo: f64, hi: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(|_| lo + (hi - lo) * next()).collect()
}

fn sorted_xs(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn log_spaced(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let (a, b) = (lo.ln(), hi.ln());
    (0..n).map(|i| (a + (b - a) * i as f64 / (n - 1) as f64).exp()).collect()
}

fn loguniform_xs(n: usize, lo: f64, hi: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (a, b) = (lo.ln(), hi.ln());
    (0..n).map(|_| (a + (b - a) * next()).exp()).collect()
}

fn err_stats(f: impl Fn(f64) -> f64, xs: &[f64], r: impl Fn(f64) -> f64) -> (f64, f64) {
    let mut mx = 0.0f64;
    let mut mr = 0.0f64;
    for &x in xs {
        let rv = r(x);
        let e = (f(x) - rv).abs();
        mx = mx.max(e);
        if rv != 0.0 {
            mr = mr.max(e / rv.abs());
        }
    }
    (mx, mr)
}

fn main() {
    let n = 1usize << 18;
    let grid_ln = log_spaced(200_001, 1e-3, 1e4);
    let grid_ln_wide = log_spaced(200_001, 1e-300, 1e300);
    let grid_ln_near1 = sorted_xs(200_001, 1.0 - 1e-6, 1.0 + 1e-6);
    let grid_l1p_typ = sorted_xs(200_001, -0.5, 2.0);
    let grid_l1p_wide_lin = sorted_xs(200_001, -0.9, 10.0);
    let grid_l1p_wide_log: Vec<f64> = {
        let (a, b) = ((0.1f64).ln(), (11.0f64).ln());
        (0..200_001)
            .map(|i| (a + (b - a) * i as f64 / 200_000.0).exp() - 1.0)
            .collect()
    };
    let grid_l1p_small = sorted_xs(200_001, -1e-4, 1e-4);
    let grid_l1p_tiny = sorted_xs(200_001, -1e-12, 1e-12);

    println!("== ln2 split sanity ==");
    println!(
        "HI+LO-LN2 = {:e}   HI mantissa trailing zeros = {}",
        LN2_HI + LN2_LO - LN2,
        (LN2_HI.to_bits() & ((1u64 << 52) - 1)).trailing_zeros()
    );
    println!(
        "extract_bl vs branchy bitwise u/ee agree on log grid: {}",
        grid_ln_wide.iter().all(|&x| {
            let (a, b) = extract_branchy(x);
            let (c, d) = extract_bl(x);
            a == c && b.to_bits() == d.to_bits()
        })
    );

    println!("\n== LN accuracy vs f64::ln (max abs / max rel) ==");
    let ln_rows: Vec<(&str, Box<dyn Fn(f64) -> f64>)> = vec![
        ("libm::log", Box::new(libm::log)),
        ("ln_mul9 (log2k*ln2)", Box::new(ln_mul9)),
        ("ln_split9 branchy", Box::new(ln_split9)),
        ("ln_split9_bl", Box::new(ln_split9_bl)),
        ("ln_split9_add(no fma)", Box::new(ln_split9_add)),
        ("ln_naive9 (ee*ln2)", Box::new(ln_naive9)),
        ("ln_split7", Box::new(|x| ln_splitk::<7>(x))),
        ("ln_split6", Box::new(|x| ln_splitk::<6>(x))),
        ("ln_split5", Box::new(|x| ln_splitk::<5>(x))),
        ("ln_split4", Box::new(|x| ln_splitk::<4>(x))),
        ("ln_split3", Box::new(|x| ln_splitk::<3>(x))),
    ];
    for (label, xs) in [
        ("[1e-3,1e4] log", &grid_ln),
        ("[1e-300,1e300] log", &grid_ln_wide),
        ("[1-1e-6,1+1e-6] lin", &grid_ln_near1),
    ] {
        println!("-- {label} --");
        for (name, f) in &ln_rows {
            let (a, r) = err_stats(f, xs, f64::ln);
            println!("{name:<26} abs {a:.3e}  rel {r:.3e}");
        }
    }

    println!("\n== LN specials (x, f64::ln, ln_split9_bl, abs err) ==");
    let ln_specials = [
        4.9406564584124654e-324, // min subnormal
        1e-320,
        2.2250738585072014e-308, // min normal
        1e-300,
        0.7071067811865476,
        f64::from_bits(1.0f64.to_bits() + 1),
        1.0,
        1.4142135623730951,
        1e300,
        f64::MAX,
        f64::INFINITY,
        0.0,
        -1.0,
        f64::NAN,
    ];
    for &x in &ln_specials {
        let r = x.ln();
        let v = ln_split9_bl(x);
        println!(
            "x={x:.6e} ref={r:.17e} split9={v:.17e} abserr={:.3e}",
            (v - r).abs()
        );
    }

    println!("\n== LOG1P accuracy vs f64::ln_1p (max abs / max rel) ==");
    for (label, xs) in [
        ("typical [-0.5,2] lin", &grid_l1p_typ),
        ("wide [-0.9,10] lin", &grid_l1p_wide_lin),
        ("wide 1+x log-spaced [0.1,11]", &grid_l1p_wide_log),
        ("small [-1e-4,1e-4] lin", &grid_l1p_small),
        ("tiny [-1e-12,1e-12] lin", &grid_l1p_tiny),
    ] {
        println!("-- {label} --");
        let rows: Vec<(&str, Box<dyn Fn(f64) -> f64>)> = vec![
            ("libm::log1p", Box::new(libm::log1p)),
            ("direct6", Box::new(|x| log1p_direct::<6>(x))),
            ("direct10", Box::new(|x| log1p_direct::<10>(x))),
            ("direct24", Box::new(|x| log1p_direct::<24>(x))),
            ("rr9 (branchy)", Box::new(|x| log1p_rr::<9>(x))),
            ("rr9_bl", Box::new(|x| log1p_rr_bl::<9>(x))),
            ("rr7_bl", Box::new(|x| log1p_rr_bl::<7>(x))),
            ("rr5_bl", Box::new(|x| log1p_rr_bl::<5>(x))),
            ("rr4_bl", Box::new(|x| log1p_rr_bl::<4>(x))),
            ("ln_split9(1+x) naive", Box::new(log1p_lnnaive)),
        ];
        for (name, f) in &rows {
            let (a, r) = err_stats(f, xs, f64::ln_1p);
            println!("{name:<26} abs {a:.3e}  rel {r:.3e}");
        }
    }

    println!("\n== LOG1P term sweeps (max abs / max rel vs f64::ln_1p) ==");
    println!("-- direct K sweep on typical [-0.5,2] --");
    for k in [2usize, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32] {
        let (a, r) = err_stats(|x| log1p_direct_k(k, x), &grid_l1p_typ, f64::ln_1p);
        println!("direct{k:<3}         abs {a:.3e}  rel {r:.3e}");
    }
    println!("-- direct K sweep on small [-1e-4,1e-4] --");
    for k in [2usize, 3, 4, 6] {
        let (a, r) = err_stats(|x| log1p_direct_k(k, x), &grid_l1p_small, f64::ln_1p);
        println!("direct{k:<3}         abs {a:.3e}  rel {r:.3e}");
    }
    println!("-- rr K sweep on wide 1+x log-spaced [0.1,11] --");
    for k in [3usize, 4, 5, 6, 7, 8, 9] {
        let (a, r) = err_stats(|x| log1p_rr_k(k, x), &grid_l1p_wide_log, f64::ln_1p);
        println!("rr{k:<3}             abs {a:.3e}  rel {r:.3e}");
    }
    println!("-- ln_split K sweep on [1e-3,1e4] log (repeat for frontier) --");
    for k in [3usize, 4, 5, 6, 7, 8, 9] {
        let (a, r) = err_stats(|x| ln_splitk_k(k, x), &grid_ln, f64::ln);
        println!("ln_split{k:<3}       abs {a:.3e}  rel {r:.3e}");
    }

    println!("\n== LOG1P specials (x, f64::ln_1p, rr9_bl, direct24, ln-naive; abs errs) ==");
    let l1p_specials = [
        -0.9999999999999999,
        -1.0 + 1e-11,
        -0.999999,
        -0.5,
        -0.0,
        0.0,
        4.9406564584124654e-324,
        1e-300,
        -1e-300,
        1e-12,
        1.0,
        2.0,
        10.0,
        100.0,
        1e16,
        1e300,
        f64::INFINITY,
        -1.0,
        f64::NAN,
    ];
    for &x in &l1p_specials {
        let r = x.ln_1p();
        let v = log1p_rr_bl::<9>(x);
        let d = log1p_direct::<24>(x);
        let w = log1p_lnnaive(x);
        println!(
            "x={x:.6e} ref={r:.17e} rr9={v:.17e} (err {:.2e}) direct24={d:.17e} (err {:.2e}) lnnaive={w:.17e} (err {:.2e})",
            (v - r).abs(),
            (d - r).abs(),
            (w - r).abs()
        );
    }

    // ---- timings ---------------------------------------------------------------
    let ln_r = loguniform_xs(n, 1e-3, 1e4, 91);
    let ln_s = log_spaced(n, 1e-3, 1e4);
    let l1p_r = rng_xs(n, -0.5, 2.0, 92);
    let l1p_s = sorted_xs(n, -0.5, 2.0);
    let comp_r = rng_xs(n, 0.0, 3.0, 93);
    let comp_s = sorted_xs(n, 0.0, 3.0);
    let dcomp = 0.7f64;

    println!("\n== LN timings ns/elem: scalar / map-random(log) / map-sorted(log) ==");
    macro_rules! t1 {
        ($name:expr, $f:expr, $r:expr, $s:expr) => {
            println!(
                "{:<26} {:8.2} {:8.2} {:8.2}",
                $name,
                bench_scalar(&$f, $r),
                bench_map1(&$f, $r),
                bench_map1(&$f, $s)
            );
        };
    }
    t1!("f64::ln", f64::ln, &ln_r, &ln_s);
    t1!("libm::log", libm::log, &ln_r, &ln_s);
    t1!("f64::log2", f64::log2, &ln_r, &ln_s);
    t1!("log2_kernel9", log2_kernel, &ln_r, &ln_s);
    t1!("ln_mul9", ln_mul9, &ln_r, &ln_s);
    t1!("ln_split9 branchy", ln_split9, &ln_r, &ln_s);
    t1!("ln_split9_bl", ln_split9_bl, &ln_r, &ln_s);
    t1!("ln_naive9", ln_naive9, &ln_r, &ln_s);
    t1!("ln_split7_bl", |x: f64| ln_splitk::<7>(x), &ln_r, &ln_s);
    t1!("ln_split6_bl(cheap)", |x: f64| ln_splitk::<6>(x), &ln_r, &ln_s);
    t1!("ln_split5_bl(cheap)", |x: f64| ln_splitk::<5>(x), &ln_r, &ln_s);
    t1!("ln_split4_bl(cheap)", |x: f64| ln_splitk::<4>(x), &ln_r, &ln_s);

    println!("\n== LOG1P timings ns/elem: scalar / map-random[-.5,2] / map-sorted[-.5,2] ==");
    t1!("f64::ln_1p", f64::ln_1p, &l1p_r, &l1p_s);
    t1!("libm::log1p", libm::log1p, &l1p_r, &l1p_s);
    t1!("log1p_direct6", |x: f64| log1p_direct::<6>(x), &l1p_r, &l1p_s);
    t1!("log1p_direct10", |x: f64| log1p_direct::<10>(x), &l1p_r, &l1p_s);
    t1!("log1p_direct14", |x: f64| log1p_direct::<14>(x), &l1p_r, &l1p_s);
    t1!("log1p_direct24", |x: f64| log1p_direct::<24>(x), &l1p_r, &l1p_s);
    t1!("log1p_rr9 branchy", |x: f64| log1p_rr::<9>(x), &l1p_r, &l1p_s);
    t1!("log1p_rr9_bl", |x: f64| log1p_rr_bl::<9>(x), &l1p_r, &l1p_s);
    t1!("log1p_rr7_bl", |x: f64| log1p_rr_bl::<7>(x), &l1p_r, &l1p_s);
    t1!("log1p_rr5_bl(cheap)", |x: f64| log1p_rr_bl::<5>(x), &l1p_r, &l1p_s);
    t1!("log1p_rr4_bl(cheap)", |x: f64| log1p_rr_bl::<4>(x), &l1p_r, &l1p_s);
    t1!("log1p_ln_naive(1+x)", log1p_lnnaive, &l1p_r, &l1p_s);

    println!("\n== composite log(1+d*x), d=0.7, x in [0,3]: accuracy vs f64::ln(1+dx) ==");
    let comp_grid = sorted_xs(200_001, 0.0, 3.0);
    let comp_rows: Vec<(&str, Box<dyn Fn(f64) -> f64>)> = vec![
        ("f64::ln_1p(dx)", Box::new(move |x: f64| (dcomp * x).ln_1p())),
        ("libm::log(1+dx)", Box::new(move |x: f64| libm::log(1.0 + dcomp * x))),
        ("ln_split9_bl(1+dx)", Box::new(move |x: f64| ln_split9_bl(1.0 + dcomp * x))),
        ("log1p_rr9_bl(dx)", Box::new(move |x: f64| log1p_rr_bl::<9>(dcomp * x))),
        ("log1p_rr5_bl(dx)", Box::new(move |x: f64| log1p_rr_bl::<5>(dcomp * x))),
        ("log1p_direct24(dx)", Box::new(move |x: f64| log1p_direct::<24>(dcomp * x))),
        ("log1p_direct10(dx)", Box::new(move |x: f64| log1p_direct::<10>(dcomp * x))),
    ];
    for (name, f) in &comp_rows {
        let (a, r) = err_stats(f, &comp_grid, |x| (1.0 + dcomp * x).ln());
        println!("{name:<26} abs {a:.3e}  rel {r:.3e}");
    }

    println!("\n== composite timings ns/elem: scalar / map-random / map-sorted ==");
    t1!("f64::ln(1+dx)", |x: f64| (1.0 + dcomp * x).ln(), &comp_r, &comp_s);
    t1!("libm::log(1+dx)", |x: f64| libm::log(1.0 + dcomp * x), &comp_r, &comp_s);
    t1!("ln_split9_bl(1+dx)", |x: f64| ln_split9_bl(1.0 + dcomp * x), &comp_r, &comp_s);
    t1!("f64::ln_1p(dx)", |x: f64| (dcomp * x).ln_1p(), &comp_r, &comp_s);
    t1!("libm::log1p(dx)", |x: f64| libm::log1p(dcomp * x), &comp_r, &comp_s);
    t1!("log1p_rr9_bl(dx)", |x: f64| log1p_rr_bl::<9>(dcomp * x), &comp_r, &comp_s);
    t1!("log1p_rr5_bl(dx) cheap", |x: f64| log1p_rr_bl::<5>(dcomp * x), &comp_r, &comp_s);
    t1!("log1p_direct24(dx)", |x: f64| log1p_direct::<24>(dcomp * x), &comp_r, &comp_s);
    t1!("log1p_direct10(dx)", |x: f64| log1p_direct::<10>(dcomp * x), &comp_r, &comp_s);

    black_box(grid_ln[0]);
}
