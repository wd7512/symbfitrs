//! Micro-benchmarks: SMALL segment table + short polynomial hybrids vs pure
//! polynomials (the production libm design point not tested in rounds 1-2,
//! which tested pure polynomials and pure LUT+linear-interpolation).
//!
//! exp: Cody-Waite ln2 reduction (copied from fastmath.rs exp_kernel),
//!   r in [-ln2/2, ln2/2] split into S segments; table exp(r_seg_start);
//!   Taylor in d = r - r_seg_start of degree D (D=1 is the value+derivative
//!   linear variant, since exp' = exp), plus a cubic-Hermite variant.
//! sin: Cody-Waite pi/2 reduction (copied from micro main.rs / src/trig.rs),
//!   r in [-pi/4, pi/4] split into S segments; table (sin,cos) at segment
//!   starts; short Taylor pair in d combined by angle-sum, then the same
//!   branchless quadrant reconstruction as the Taylor baseline.
//!   K indexes the Taylor pair: sin through d^(2K+1), cos through d^(2K)
//!   (K=1: deg 3/2, K=2: deg 5/4, K=3: deg 7/6, K=4: deg 9/8).
//! erf (secondary): odd, [0,4] split into S segments; table holds Taylor
//!   coefficients c_j = erf^(j)(a)/j! for j=0..5 (derivatives are
//!   polynomials in a times (2/sqrt(pi))exp(-a^2), precomputed here).
//!
//! Tables are built once at startup from libm into fixed-size arrays
//! (production would embed them as literals; cache behaviour is the same).
//! Forms: scalar accumulation loop, slice map random args, slice map sorted
//! args. Bench harness copied from fastmath.rs.

use std::f64::consts::{PI, TAU};
use std::hint::black_box;
use std::time::Instant;

// ---- shared reduction constants (copied from fastmath.rs / main.rs) ---------

const MAGIC: f64 = 6755399441055744.0;
const INV_LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const LN2_FULL: f64 = LN2_HI + LN2_LO;
const HALF_LN2: f64 = LN2_FULL / 2.0;

const INV_PIO2: f64 = 0.6366197723675814; // 2/pi
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;

#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}

// ---- exp baselines (copied from fastmath.rs) --------------------------------

#[inline(always)]
fn exp_kernel<const K: usize>(x: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = i;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        1.0 / f
    }
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let mut p = coef(K);
    let mut i = K;
    while i > 0 {
        i -= 1;
        p = coef(i).mul_add(1.0, p * r);
    }
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

// ---- exp segment hybrids ----------------------------------------------------

fn build_exp_tab<const S: usize>() -> [f64; S] {
    let h = LN2_FULL / S as f64;
    let mut t = [0.0f64; S];
    let mut i = 0usize;
    while i < S {
        t[i] = (h.mul_add(i as f64, -HALF_LN2)).exp();
        i += 1;
    }
    t
}

/// exp(r) ~= tab[i] * Taylor_D(d), d = r - r_seg_start in [0, h).
#[inline(always)]
fn exp_seg<const S: usize, const D: usize>(x: f64, tab: &[f64; S]) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = i;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        1.0 / f
    }
    let h = LN2_FULL / S as f64;
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let pos = (r + HALF_LN2) * (S as f64 / LN2_FULL);
    let i = (pos as i64).clamp(0, S as i64 - 1) as usize;
    let d = r - h.mul_add(i as f64, -HALF_LN2);
    let mut p = coef(D);
    let mut j = D;
    while j > 0 {
        j -= 1;
        p = coef(j).mul_add(1.0, p * d);
    }
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    tab[i] * p * scale
}

/// Cubic Hermite on the segment using f, f' (= f) at both ends.
/// f1 = f0 * exp(h) (uniform segments), so only the start table is stored.
#[inline(always)]
fn exp_seg_hermite3<const S: usize>(x: f64, tab: &[f64; S], eh: f64) -> f64 {
    let h = LN2_FULL / S as f64;
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let pos = (r + HALF_LN2) * (S as f64 / LN2_FULL);
    let i = (pos as i64).clamp(0, S as i64 - 1) as usize;
    let d = r - h.mul_add(i as f64, -HALF_LN2);
    let t = d / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let f0 = tab[i];
    let f1 = f0 * eh;
    // h00 f0 + h10 * h f0' + h01 f1 + h11 * h f1'   (f' = f for exp)
    let p = (2.0 * t3 - 3.0 * t2 + 1.0) * f0
        + (t3 - 2.0 * t2 + t) * h * f0
        + (-2.0 * t3 + 3.0 * t2) * f1
        + (t3 - t2) * h * f1;
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

// ---- sin baselines (copied from micro main.rs / src/trig.rs) ---------------

#[inline(always)]
fn reduce_pio2(x: f64) -> (f64, f64) {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO; // HI+LO == pi/2 to 4e-21; no lo2 term
    (k, r)
}

#[inline(always)]
fn blend(cond: bool, a: f64, b: f64) -> f64 {
    let m = 0u64.wrapping_sub(cond as u64);
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}

#[inline(always)]
fn quad_branchless(k: f64, sr: f64, cr: f64) -> (f64, f64) {
    let ki = k as i64;
    let swap = ki & 1 != 0;
    let neg = ki & 2 != 0;
    let s = blend(swap, cr, sr);
    let c = blend(swap, -sr, cr);
    (blend(neg, -s, s), blend(neg, -c, c))
}

#[inline(always)]
fn taylor_sin<const K: usize>(r: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = 2 * i + 1;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        (if i % 2 == 0 { 1.0 } else { -1.0 }) / f
    }
    let z = r * r;
    let mut p = coef(K);
    let mut i = K;
    while i > 0 {
        i -= 1;
        p = coef(i).mul_add(1.0, p * z);
    }
    r * p
}

#[inline(always)]
fn taylor_cos<const K: usize>(r: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = 2 * i;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        (if i % 2 == 0 { 1.0 } else { -1.0 }) / f
    }
    let z = r * r;
    let mut p = coef(K);
    let mut i = K;
    while i > 0 {
        i -= 1;
        p = coef(i).mul_add(1.0, p * z);
    }
    p
}

#[inline(always)]
fn sin_taylor_bl<const KS: usize, const KC: usize>(x: f64) -> f64 {
    let (k, r) = reduce_pio2(x);
    quad_branchless(k, taylor_sin::<KS>(r), taylor_cos::<KC>(r)).0
}

// ---- sin segment hybrids -----------------------------------------------------

fn build_sin_tabs<const S: usize>() -> ([f64; S], [f64; S]) {
    let h = (PI / 2.0) / S as f64;
    let mut st = [0.0f64; S];
    let mut ct = [0.0f64; S];
    let mut i = 0usize;
    while i < S {
        let a = h.mul_add(i as f64, -PI / 4.0);
        st[i] = a.sin();
        ct[i] = a.cos();
        i += 1;
    }
    (st, ct)
}

/// r in [-pi/4, pi/4]; segment start a_i, d = r - a_i in [0, h);
/// sin(r) = sin_a cos_d + cos_a sin_d (angle-sum, short Taylor in d).
#[inline(always)]
fn sin_seg<const S: usize, const K: usize>(x: f64, stab: &[f64; S], ctab: &[f64; S]) -> f64 {
    let h = (PI / 2.0) / S as f64;
    let (k, r) = reduce_pio2(x);
    let pos = (r + PI / 4.0) * (S as f64 / (PI / 2.0));
    let i = (pos as i64).clamp(0, S as i64 - 1) as usize;
    let d = r - h.mul_add(i as f64, -PI / 4.0);
    let sd = taylor_sin::<K>(d);
    let cd = taylor_cos::<K>(d);
    let sa = stab[i];
    let ca = ctab[i];
    let sr = sa.mul_add(cd, ca * sd);
    let cr = ca.mul_add(cd, -(sa * sd));
    quad_branchless(k, sr, cr).0
}

// ---- erf baselines (copied from fastmath.rs) ---------------------------------

const TWO_OVER_SQRT_PI: f64 = 1.1283791670955126;

macro_rules! erf_table {
    ($n:expr) => {{
        let mut arr = [0.0f64; $n];
        let mut f = 1.0f64;
        let mut n = 0usize;
        while n < $n {
            if n >= 2 {
                f *= n as f64;
            }
            arr[n] = (if n % 2 == 0 { 1.0 } else { -1.0 }) * TWO_OVER_SQRT_PI / (f * (2 * n + 1) as f64);
            n += 1;
        }
        arr
    }};
}

const ERF_TABLE_32: [f64; 33] = erf_table!(33);

#[inline(always)]
fn erf_series33_estrin(x: f64) -> f64 {
    // 4 chunks of 8/9 terms: depth ~10 FMA instead of 32 (accurate on [-2,2])
    let z = x * x;
    let chunk = |lo: usize, hi: usize, z: f64| -> f64 {
        let mut p = ERF_TABLE_32[hi];
        let mut n = hi;
        while n > lo {
            n -= 1;
            p = ERF_TABLE_32[n].mul_add(1.0, p * z);
        }
        p
    };
    let z8 = z.powi(8);
    let z16 = z8 * z8;
    let z24 = z16 * z8;
    let p = chunk(0, 7, z)
        .mul_add(1.0, chunk(8, 15, z) * z8)
        .mul_add(1.0, chunk(16, 23, z) * z16)
        .mul_add(1.0, chunk(24, 32, z) * z24);
    x * p
}

// Abramowitz & Stegun 7.1.26 (|eps| <= 1.5e-7)
#[inline(always)]
fn erf_as(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let s = 1.0 - poly * (-ax * ax).exp();
    if x < 0.0 { -s } else { s }
}

// ---- erf segment hybrid --------------------------------------------------------

// Taylor coefficients c_j = erf^(j)(a)/j! for j=0..5 at segment starts a in [0,4].
// erf'(a) = g, g = (2/sqrt(pi)) exp(-a^2); higher derivatives:
//   ''   -2a g ;  ''' (-2+4a^2) g ;  '''' (12a-8a^3) g ;  ''''' (12-48a^2+16a^4) g
fn build_erf_tab<const S: usize>() -> [[f64; S]; 6] {
    let h = 4.0 / S as f64;
    let mut t = [[0.0f64; S]; 6];
    let mut i = 0usize;
    while i < S {
        let a = h * i as f64;
        let a2 = a * a;
        let g = TWO_OVER_SQRT_PI * (-a2).exp();
        t[0][i] = libm::erf(a);
        t[1][i] = g;
        t[2][i] = -2.0 * a * g / 2.0;
        t[3][i] = (-2.0 + 4.0 * a2) * g / 6.0;
        t[4][i] = (12.0 * a - 8.0 * a2 * a) * g / 24.0;
        t[5][i] = (12.0 - 48.0 * a2 + 16.0 * a2 * a2) * g / 120.0;
        i += 1;
    }
    t
}

#[inline(always)]
fn erf_seg<const S: usize, const D: usize>(x: f64, tab: &[[f64; S]; 6]) -> f64 {
    let h = 4.0 / S as f64;
    let u = x.abs().min(4.0 * (1.0 - f64::EPSILON));
    let i = ((u / h) as i64).clamp(0, S as i64 - 1) as usize;
    let d = u - h * i as f64;
    let mut p = tab[D][i];
    let mut j = D;
    while j > 0 {
        j -= 1;
        p = tab[j][i].mul_add(1.0, p * d);
    }
    p.copysign(x)
}

// ---- bench harness (copied from fastmath.rs) ----------------------------------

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

fn max_rel(f: impl Fn(f64) -> f64, xs: &[f64], r: impl Fn(f64) -> f64) -> f64 {
    let mut mr = 0.0f64;
    for &x in xs {
        let rv = r(x);
        if rv == 0.0 || !rv.is_finite() {
            continue;
        }
        mr = mr.max((f(x) - rv).abs() / rv.abs());
    }
    mr
}

fn max_rel_exp(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    max_rel(f, xs, f64::exp)
}

fn max_abs_sin(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    xs.iter().map(|&x| (f(x) - x.sin()).abs()).fold(0.0f64, f64::max)
}

fn max_abs_erf(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    xs.iter().map(|&x| (f(x) - libm::erf(x)).abs()).fold(0.0f64, f64::max)
}

// ---- per-config reporters ------------------------------------------------------

fn report_exp(name: &str, tab_bytes: usize, f: impl Fn(f64) -> f64, g40: &[f64], g700: &[f64], xr: &[f64], xs: &[f64]) {
    let e40 = max_rel_exp(&f, g40);
    let e700 = max_rel_exp(&f, g700);
    println!(
        "{name:<26} tab {tab_bytes:>5}B  rel[-40,40] {e40:.3e} rel[-700,700] {e700:.3e}  scalar {:6.2} map-rand {:6.2} map-sort {:6.2}",
        bench_scalar(&f, xr),
        bench_map1(&f, xr),
        bench_map1(&f, xs)
    );
}

fn report_sin(name: &str, tab_bytes: usize, f: impl Fn(f64) -> f64, g2pi: &[f64], g100: &[f64], xr: &[f64], xs: &[f64]) {
    let e1 = max_abs_sin(&f, g2pi);
    let e2 = max_abs_sin(&f, g100);
    println!(
        "{name:<26} tab {tab_bytes:>5}B  abs[0,2pi] {e1:.3e} abs[-100,100] {e2:.3e}  scalar {:6.2} map-rand {:6.2} map-sort {:6.2}",
        bench_scalar(&f, xr),
        bench_map1(&f, xr),
        bench_map1(&f, xs)
    );
}

fn report_erf(name: &str, tab_bytes: usize, f: impl Fn(f64) -> f64, grid: &[f64], xr: &[f64], xs: &[f64]) {
    let e = max_abs_erf(&f, grid);
    println!(
        "{name:<26} tab {tab_bytes:>5}B  abs[-4,4] {e:.3e}  scalar {:6.2} map-rand {:6.2} map-sort {:6.2}",
        bench_scalar(&f, xr),
        bench_map1(&f, xr),
        bench_map1(&f, xs)
    );
}

fn main() {
    let n = 1usize << 18;
    let grid = |lo: f64, hi: f64| sorted_xs(200_001, lo, hi);

    // ================= EXP =================
    println!("== exp: segment table + Taylor_D(d) / Hermite3 vs pure polynomial ==");
    println!("   (ns/elem; rel err vs f64::exp; tab = table bytes)");
    let exp_r = rng_xs(n, -20.0, 20.0, 77);
    let exp_s = sorted_xs(n, -20.0, 20.0);
    let g40 = grid(-40.0, 40.0);
    let g700 = grid(-700.0, 700.0);

    report_exp("f64::exp", 0, f64::exp, &g40, &g700, &exp_r, &exp_s);
    report_exp("exp_kernel12 (poly)", 0, |x: f64| exp_kernel::<12>(x), &g40, &g700, &exp_r, &exp_s);
    report_exp("exp_kernel7 (poly)", 0, |x: f64| exp_kernel::<7>(x), &g40, &g700, &exp_r, &exp_s);

    {
        let tab = build_exp_tab::<16>();
        let eh = (LN2_FULL / 16.0).exp();
        report_exp("expS16_T1(lin)", 16 * 8, |x: f64| exp_seg::<16, 1>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS16_d3", 16 * 8, |x: f64| exp_seg::<16, 3>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS16_d4", 16 * 8, |x: f64| exp_seg::<16, 4>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS16_d5", 16 * 8, |x: f64| exp_seg::<16, 5>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS16_d7", 16 * 8, |x: f64| exp_seg::<16, 7>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS16_hermite3", 16 * 8, |x: f64| exp_seg_hermite3::<16>(x, &tab, eh), &g40, &g700, &exp_r, &exp_s);
    }
    {
        let tab = build_exp_tab::<32>();
        let eh = (LN2_FULL / 32.0).exp();
        report_exp("expS32_T1(lin)", 32 * 8, |x: f64| exp_seg::<32, 1>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS32_d3", 32 * 8, |x: f64| exp_seg::<32, 3>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS32_d4", 32 * 8, |x: f64| exp_seg::<32, 4>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS32_d5", 32 * 8, |x: f64| exp_seg::<32, 5>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS32_d7", 32 * 8, |x: f64| exp_seg::<32, 7>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS32_hermite3", 32 * 8, |x: f64| exp_seg_hermite3::<32>(x, &tab, eh), &g40, &g700, &exp_r, &exp_s);
    }
    {
        let tab = build_exp_tab::<64>();
        let eh = (LN2_FULL / 64.0).exp();
        report_exp("expS64_T1(lin)", 64 * 8, |x: f64| exp_seg::<64, 1>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS64_d3", 64 * 8, |x: f64| exp_seg::<64, 3>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS64_d4", 64 * 8, |x: f64| exp_seg::<64, 4>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS64_d5", 64 * 8, |x: f64| exp_seg::<64, 5>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS64_d7", 64 * 8, |x: f64| exp_seg::<64, 7>(x, &tab), &g40, &g700, &exp_r, &exp_s);
        report_exp("expS64_hermite3", 64 * 8, |x: f64| exp_seg_hermite3::<64>(x, &tab, eh), &g40, &g700, &exp_r, &exp_s);
    }

    // large-argument honesty spot check (outside any sane exp domain)
    {
        let tab = build_exp_tab::<32>();
        println!("  large-|x| spot check:                 x        f64::exp     exp_kernel12   expS32_d5");
        for &x in &[-10000.0f64, -1000.0, -710.0, 710.0, 1000.0, 10000.0] {
            println!(
                "                                        {x:>9.0}  {:12.5e} {:12.5e} {:12.5e}",
                x.exp(),
                exp_kernel::<12>(x),
                exp_seg::<32, 5>(x, &tab)
            );
        }
    }

    // ================= SIN =================
    println!("\n== sin: segment (sin,cos) table + angle-sum Taylor vs pure Taylor ==");
    println!("   (ns/elem; abs err vs f64::sin; K = Taylor pair index)");
    let sin_r = rng_xs(n, 0.0, TAU, 82);
    let sin_s = sorted_xs(n, 0.0, 4.0 * PI);
    let g2pi = grid(0.0, TAU);
    let g100 = grid(-100.0, 100.0);

    report_sin("f64::sin", 0, f64::sin, &g2pi, &g100, &sin_r, &sin_s);
    report_sin("taylor7_bl (7,8)", 0, |x: f64| sin_taylor_bl::<7, 8>(x), &g2pi, &g100, &sin_r, &sin_s);
    report_sin("taylor6_bl (6,6)", 0, |x: f64| sin_taylor_bl::<6, 6>(x), &g2pi, &g100, &sin_r, &sin_s);
    report_sin("taylor5_bl (5,5)", 0, |x: f64| sin_taylor_bl::<5, 5>(x), &g2pi, &g100, &sin_r, &sin_s);

    {
        let (st, ct) = build_sin_tabs::<32>();
        report_sin("sinS32_K1(deg3)", 32 * 16, |x: f64| sin_seg::<32, 1>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS32_K2(deg5)", 32 * 16, |x: f64| sin_seg::<32, 2>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS32_K3(deg7)", 32 * 16, |x: f64| sin_seg::<32, 3>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS32_K4(deg9)", 32 * 16, |x: f64| sin_seg::<32, 4>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
    }
    {
        let (st, ct) = build_sin_tabs::<64>();
        report_sin("sinS64_K1(deg3)", 64 * 16, |x: f64| sin_seg::<64, 1>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS64_K2(deg5)", 64 * 16, |x: f64| sin_seg::<64, 2>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS64_K3(deg7)", 64 * 16, |x: f64| sin_seg::<64, 3>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
    }
    {
        let (st, ct) = build_sin_tabs::<128>();
        report_sin("sinS128_K1(deg3)", 128 * 16, |x: f64| sin_seg::<128, 1>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS128_K2(deg5)", 128 * 16, |x: f64| sin_seg::<128, 2>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
        report_sin("sinS128_K3(deg7)", 128 * 16, |x: f64| sin_seg::<128, 3>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
    }
    {
        let (st, ct) = build_sin_tabs::<256>();
        report_sin("sinS256_K2(deg5)", 256 * 16, |x: f64| sin_seg::<256, 2>(x, &st, &ct), &g2pi, &g100, &sin_r, &sin_s);
    }

    // ================= ERF (secondary) =================
    println!("\n== erf: segment Taylor coefficients vs series / A&S (secondary) ==");
    println!("   (ns/elem; abs err vs libm::erf; erf_series33 accuracy is on [-2,2] only)");
    let erf_r = rng_xs(n, -4.0, 4.0, 80);
    let erf_s = sorted_xs(n, -4.0, 4.0);
    let g4 = grid(-4.0, 4.0);
    let g2 = grid(-2.0, 2.0);

    report_erf("libm::erf", 0, libm::erf, &g4, &erf_r, &erf_s);
    report_erf("erf_series33_estrin", 0, erf_series33_estrin, &g2, &erf_r, &erf_s);
    report_erf("erf_A&S (cheap)", 0, erf_as, &g4, &erf_r, &erf_s);

    {
        let tab = build_erf_tab::<64>();
        report_erf("erfS64_d3", 4 * 64 * 8, |x: f64| erf_seg::<64, 3>(x, &tab), &g4, &erf_r, &erf_s);
        report_erf("erfS64_d4", 5 * 64 * 8, |x: f64| erf_seg::<64, 4>(x, &tab), &g4, &erf_r, &erf_s);
        report_erf("erfS64_d5", 6 * 64 * 8, |x: f64| erf_seg::<64, 5>(x, &tab), &g4, &erf_r, &erf_s);
    }
    {
        let tab = build_erf_tab::<128>();
        report_erf("erfS128_d4", 5 * 128 * 8, |x: f64| erf_seg::<128, 4>(x, &tab), &g4, &erf_r, &erf_s);
        report_erf("erfS128_d5", 6 * 128 * 8, |x: f64| erf_seg::<128, 5>(x, &tab), &g4, &erf_r, &erf_s);
    }
    {
        let tab = build_erf_tab::<256>();
        report_erf("erfS256_d5", 6 * 256 * 8, |x: f64| erf_seg::<256, 5>(x, &tab), &g4, &erf_r, &erf_s);
    }
}
