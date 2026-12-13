//! Micro-benchmarks for exp / pow / erf / tanh kernel candidates.
//! Forms: scalar accumulation loop, slice map (random args), slice map (sorted args).

use std::hint::black_box;
use std::time::Instant;

const MAGIC: f64 = 6755399441055744.0;
const INV_LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const INV_LN2: f64 = 1.4426950408889634;
const TWO_OVER_LN2: f64 = 2.8853900817779268;
const SQRT_2: f64 = 1.4142135623730951;
const LN2: f64 = 0.6931471805599453;

#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}

// ---- exp kernels ------------------------------------------------------------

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

// ---- log2 kernel (x > 0 domain) ---------------------------------------------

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

#[inline(always)]
fn pow_kernel(x: f64, y: f64) -> f64 {
    exp_kernel::<12>(y * log2_kernel(x) * LN2)
}
#[inline(always)]
fn pow_kernel_libmlog(x: f64, y: f64) -> f64 {
    exp_kernel::<12>(y * x.log2() * LN2)
}

// ---- erf / erfc kernels ------------------------------------------------------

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
const ERF_TABLE_38: [f64; 39] = erf_table!(39);

#[inline(always)]
fn erf_series_with(x: f64, coef: &[f64]) -> f64 {
    let z = x * x;
    let mut p = coef[coef.len() - 1];
    let mut n = coef.len() - 1;
    while n > 0 {
        n -= 1;
        p = coef[n].mul_add(1.0, p * z);
    }
    x * p
}

#[inline(always)]
fn erf_series32(x: f64) -> f64 {
    erf_series_with(x, &ERF_TABLE_32)
}

#[inline(always)]
fn erf_series38(x: f64) -> f64 {
    erf_series_with(x, &ERF_TABLE_38)
}

#[inline(always)]
fn erf_series33c(x: f64) -> f64 {
    let z = x * x;
    let mut p = ERF_TABLE_32[32];
    let mut n = 32usize;
    while n > 0 {
        n -= 1;
        p = ERF_TABLE_32[n].mul_add(1.0, p * z);
    }
    x * p
}

#[inline(always)]
fn erf_series33_estrin(x: f64) -> f64 {
    // 4 chunks of 8/9 terms: depth ~10 FMA instead of 32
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

// erfcx continued fraction, same algorithm as src/special.rs in the crate.
#[inline(always)]
fn erfcx_cf(x: f64) -> f64 {
    const SQRT_PI: f64 = 1.772453850905516;
    if x < 2.0 {
        return (x * x).exp() * libm::erfc(x);
    }
    let mut k = x;
    let terms = if x >= 8.0 { 12 } else { 80 };
    for n in (1..=terms).rev() {
        k = x + (n as f64 * 0.5) / k;
    }
    1.0 / (SQRT_PI * k)
}

#[inline(always)]
fn erf_hybrid(x: f64) -> f64 {
    let ax = x.abs();
    let s = if ax <= 2.5 {
        erf_series38(ax)
    } else {
        1.0 - (-ax * ax).exp() * erfcx_cf(ax)
    };
    if x < 0.0 {
        -s
    } else {
        s
    }
}

#[inline(always)]
fn erfc_hybrid(x: f64) -> f64 {
    if x >= 0.0 {
        if x <= 2.5 {
            1.0 - erf_series38(x)
        } else {
            (-x * x).exp() * erfcx_cf(x)
        }
    } else {
        2.0 - erfc_hybrid(-x)
    }
}


// ---- erf v2: series [0,2] + Chebyshev erfcx [2,6] + Pade[8/8] erfcx (6,inf) ----

// g(w) = sqrt(pi) x erfcx(x) as polynomial in w = 1/x^2 on w in [1/36, 1/4]
// (Chebyshev deg-18 fit converted to monomial basis; max err 5.2e-15 in g).
const ERFCX_MONO: [f64; 19] = [
    0.9999999999474705, -0.4999999866176107, 0.7499984404249227, -1.8748891055675134,
    6.55708007624186, -29.336504156031992, 157.03807904188588, -937.0591310266391,
    5762.376501793085, -33905.86816946367, 179831.32990276496, -822264.5179013476,
    3131127.625151397, -9628993.152597878, 23137117.88381654, -41628738.13971251,
    52579557.95028683, -41484149.31466196, 15358486.618060771,
];

#[inline(always)]
fn erfcx_cheb(x: f64) -> f64 {
    let w = 1.0 / (x * x);
    let mut pv = ERFCX_MONO[18];
    let mut i = 18;
    while i > 0 {
        i -= 1;
        pv = ERFCX_MONO[i].mul_add(1.0, pv * w);
    }
    pv / (1.772453850905516 * x)
}

const ERFCX_PADE8_P: [f64; 9] = [1.0, 67.5, 1751.75, 22361.625, 149149.6875, 509030.15625, 803914.453125, 456545.7421875, 40320.0];
const ERFCX_PADE8_Q: [f64; 9] = [1.0, 68.0, 1785.0, 23205.0, 159534.375, 574323.75, 1005066.5625, 717904.6875, 134607.12890625];

#[inline(always)]
fn erfcx_pade8(x: f64) -> f64 {
    let w = 1.0 / (x * x);
    let mut pv = ERFCX_PADE8_P[8];
    for &c in ERFCX_PADE8_P[..8].iter().rev() {
        pv = pv * w + c;
    }
    let mut qv = ERFCX_PADE8_Q[8];
    for &c in ERFCX_PADE8_Q[..8].iter().rev() {
        qv = qv * w + c;
    }
    pv / qv / (1.772453850905516 * x)
}

#[inline(always)]
fn erfc_pos_v2(x: f64) -> f64 {
    // erfc(x) for x >= 0
    if x <= 2.0 {
        1.0 - erf_series32(x)
    } else if x <= 6.0 {
        exp_kernel::<12>(-x * x) * erfcx_cheb(x)
    } else {
        exp_kernel::<12>(-x * x) * erfcx_pade8(x)
    }
}

#[inline(always)]
fn erf_v2(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - erfc_pos_v2(x)
    } else {
        erfc_pos_v2(-x) - 1.0
    }
}

#[inline(always)]
fn erfc_v2(x: f64) -> f64 {
    if x >= 0.0 {
        erfc_pos_v2(x)
    } else {
        2.0 - erfc_pos_v2(-x)
    }
}


#[inline(always)]
fn erfc_pos_v3(x: f64) -> f64 {
    if x <= 2.0 {
        1.0 - erf_series33_estrin(x)
    } else if x <= 6.0 {
        exp_kernel::<12>(-x * x) * erfcx_cheb(x)
    } else {
        exp_kernel::<12>(-x * x) * erfcx_pade8(x)
    }
}

#[inline(always)]
fn erf_v3(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - erfc_pos_v3(x)
    } else {
        erfc_pos_v3(-x) - 1.0
    }
}

#[inline(always)]
fn erfc_v3(x: f64) -> f64 {
    if x >= 0.0 {
        erfc_pos_v3(x)
    } else {
        2.0 - erfc_pos_v3(-x)
    }
}

#[inline(always)]
fn blend01(cond: bool, a: f64, b: f64) -> f64 {
    let m = 0u64.wrapping_sub(cond as u64);
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}

// branchless: compute all three paths, blend by region (vectorisable)
#[inline(always)]
fn erfc_pos_v2_bl(x: f64) -> f64 {
    let s = 1.0 - erf_series32(x);
    let e = exp_kernel::<12>(-x * x);
    let c1 = e * erfcx_cheb(x.max(2.0));
    let c2 = e * erfcx_pade8(x.max(6.0));
    let r = blend01(x <= 2.0, s, blend01(x <= 6.0, c1, c2));
    r
}

#[inline(always)]
fn erf_v2_bl(x: f64) -> f64 {
    let ax = x.abs();
    let s = 1.0 - erfc_pos_v2_bl(ax);
    if x < 0.0 { -s } else { s }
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

// ---- tanh kernels ------------------------------------------------------------

#[inline(always)]
fn tanh_pade33(x: f64) -> f64 {
    let z = x * x;
    let p = (((7.4000074000074e-06) * z + 0.002797202797202797) * z + 0.1282051282051282) * z + 1.0;
    let q = (((0.0002072002072002072) * z + 0.023310023310023312) * z + 0.46153846153846156) * z + 1.0;
    x * p / q
}

#[inline(always)]
fn tanh_via_exp(x: f64) -> f64 {
    let e = exp_kernel::<12>(-2.0 * x.abs());
    let s = (1.0 - e) / (1.0 + e);
    if x < 0.0 { -s } else { s }
}

// ---- LUT + linear interpolation candidates -----------------------------------

struct Lut {
    table: Vec<f64>,
    lo: f64,
    step: f64,
}

impl Lut {
    fn new(lo: f64, hi: f64, n: usize, f: impl Fn(f64) -> f64) -> Lut {
        let step = (hi - lo) / n as f64;
        Lut {
            table: (0..=n).map(|i| f(lo + step * i as f64)).collect(),
            lo,
            step,
        }
    }
    #[inline(always)]
    fn eval(&self, x: f64) -> f64 {
        let pos = (x - self.lo) / self.step;
        let i = pos.floor().clamp(0.0, (self.table.len() - 2) as f64);
        let i = i as usize;
        let frac = (pos - i as f64).clamp(0.0, 1.0);
        let a = self.table[i];
        a + frac * (self.table[i + 1] - a)
    }
}

fn exp_lut_eval(lut: &Lut, x: f64) -> f64 {
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    lut.eval(r) * scale
}

// ---- bench harness -----------------------------------------------------------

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

#[inline(never)]
fn bench_scalar2(f: impl Fn(f64, f64) -> f64, xs: &[f64], ys: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (i, &x) in xs.iter().enumerate() {
        acc += f(x, ys[i]);
    }
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        let mut a = 0.0f64;
        for _ in 0..8 {
            for (i, &x) in xs.iter().enumerate() {
                a += f(x, ys[i]);
            }
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64));
        acc += a;
    }
    black_box(acc);
    best
}

#[inline(never)]
fn bench_map2(f: impl Fn(f64, f64) -> f64, xs: &[f64], ys: &[f64]) -> f64 {
    let mut out = vec![0.0f64; xs.len()];
    let kern = |out: &mut [f64]| {
        for ((d, &x), &y) in out.iter_mut().zip(xs.iter()).zip(ys.iter()) {
            *d = f(x, y);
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

fn rel_err(f: impl Fn(f64) -> f64, xs: &[f64], r: impl Fn(f64) -> f64) -> (f64, f64) {
    let mut mx = 0.0f64;
    let mut mr = 0.0f64;
    for &x in xs {
        let e = (f(x) - r(x)).abs();
        let rv = r(x);
        mx = mx.max(e);
        if rv != 0.0 {
            mr = mr.max(e / rv.abs());
        }
    }
    (mx, mr)
}

fn main() {
    let n = 1usize << 18;
    let exp_r = rng_xs(n, -20.0, 20.0, 77);
    let exp_s = sorted_xs(n, -20.0, 20.0);
    let pow_x = rng_xs(n, 0.05, 10.0, 78);
    let pow_y = rng_xs(n, -2.0, 3.0, 79);
    let pow_xs = sorted_xs(n, 0.05, 10.0);
    let erf_r = rng_xs(n, -4.0, 4.0, 80);
    let erf_s = sorted_xs(n, -4.0, 4.0);
    let tanh_r = rng_xs(n, -5.0, 5.0, 81);
    let tanh_s = sorted_xs(n, -5.0, 5.0);
    let grid = |lo: f64, hi: f64| sorted_xs(200_001, lo, hi);

    println!("== accuracy ==");
    let (a, r) = rel_err(|x| exp_kernel::<12>(x), &grid(-40.0, 40.0), f64::exp);
    println!("exp12:      max abs {a:.3e} max rel {r:.3e}  (domain [-40,40])");
    let (a, r) = rel_err(|x| exp_kernel::<7>(x), &grid(-40.0, 40.0), f64::exp);
    println!("exp7:       max abs {a:.3e} max rel {r:.3e}");
    let (a, r) = rel_err(|x| log2_kernel(x), &grid(0.01, 100.0), f64::log2);
    println!("log2k:      max abs {a:.3e} max rel {r:.3e}  (domain [0.01,100])");
    let pe: f64 = (0..200_001)
        .map(|i| {
            let x = 0.05 + (10.0 - 0.05) * (i as f64 / 200_000.0);
            let y = -2.0 + 5.0 * ((i * 7919 % 200_001) as f64 / 200_000.0);
            (pow_kernel(x, y) - x.powf(y)).abs() / x.powf(y).abs()
        })
        .fold(0.0, f64::max);
    println!("powk:       max rel {pe:.3e}  (x in [0.05,10], y in [-2,3])");
    let (a, r) = rel_err(erf_hybrid, &grid(-6.0, 6.0), libm::erf);
    println!("erf_hybrid: max abs {a:.3e} max rel {r:.3e}  (domain [-6,6])");
    let (a, r) = rel_err(erfc_hybrid, &grid(-6.0, 6.0), libm::erfc);
    println!("erfc_hybrid:max abs {a:.3e} max rel {r:.3e}");
    let (a, r) = rel_err(erf_v2, &grid(-8.0, 8.0), libm::erf);
    println!("erf_v2:     max abs {a:.3e} max rel {r:.3e}  (domain [-8,8], branchy)");
    let (a, r) = rel_err(erf_v2_bl, &grid(-8.0, 8.0), libm::erf);
    println!("erf_v2_bl:  max abs {a:.3e} max rel {r:.3e}  (branchless)");
    let (a, r) = rel_err(erfc_v2, &grid(-8.0, 8.0), libm::erfc);
    println!("erfc_v2:    max abs {a:.3e} max rel {r:.3e}");
    let (a, r) = rel_err(erf_v3, &grid(-8.0, 8.0), libm::erf);
    println!("erf_v3:     max abs {a:.3e} max rel {r:.3e}  (domain [-8,8])");
    let (a, r) = rel_err(erfc_v3, &grid(-8.0, 8.0), libm::erfc);
    println!("erfc_v3:    max abs {a:.3e} max rel {r:.3e}");
    let (a, _) = rel_err(erf_series33_estrin, &grid(-2.0, 2.0), libm::erf);
    println!("erf_series33_estrin on [-2,2]: max abs {a:.3e}");
    let (a, _) = rel_err(erf_as, &grid(-4.0, 4.0), libm::erf);
    println!("erf_A&S:    max abs {a:.3e}");
    let (a, _) = rel_err(|x| erf_series38(x), &grid(-2.5, 2.5), libm::erf);
    println!("erf_series38 on [-2.5,2.5]: max abs {a:.3e}");
    let (a, _) = rel_err(tanh_pade33, &grid(-5.0, 5.0), f64::tanh);
    println!("tanh_pade33:max abs {a:.3e}  (domain [-5,5])");
    let (a, _) = rel_err(|x| tanh_pade33(x), &grid(-2.0, 2.0), f64::tanh);
    println!("tanh_pade33 on [-2,2]: max abs {a:.3e}");
    let (a, _) = rel_err(tanh_via_exp, &grid(-8.0, 8.0), f64::tanh);
    println!("tanh_via_exp12: max abs {a:.3e}  (domain [-8,8])");

    println!("\n== timings ns/elem: scalar / map-random / map-sorted ==");
    macro_rules! t1 {
        ($name:expr, $f:expr, $r:expr, $s:expr) => {
            println!(
                "{:<22} {:8.2} {:8.2} {:8.2}",
                $name,
                bench_scalar(&$f, $r),
                bench_map1(&$f, $r),
                bench_map1(&$f, $s)
            );
        };
    }
    t1!("f64::exp", f64::exp, &exp_r, &exp_s);
    t1!("exp_kernel12", |x: f64| exp_kernel::<12>(x), &exp_r, &exp_s);
    t1!("exp_kernel7", |x: f64| exp_kernel::<7>(x), &exp_r, &exp_s);
    t1!("libm::erf", libm::erf, &erf_r, &erf_s);
    t1!("erf_hybrid", erf_hybrid, &erf_r, &erf_s);
    t1!("erf_v2 branchy", erf_v2, &erf_r, &erf_s);
    t1!("erf_v2_bl", erf_v2_bl, &erf_r, &erf_s);
    t1!("erf_series32", |x: f64| erf_series32(x), &erf_r, &erf_s);
    t1!("erf_v3 branchy", erf_v3, &erf_r, &erf_s);
    t1!("erf_series33c", erf_series33c, &erf_r, &erf_s);
    t1!("erf_series33_estrin", erf_series33_estrin, &erf_r, &erf_s);
    t1!("erf_A&S", erf_as, &erf_r, &erf_s);
    t1!("libm::erfc", libm::erfc, &erf_r, &erf_s);
    t1!("erfc_hybrid", erfc_hybrid, &erf_r, &erf_s);
    t1!("erfc_v2 branchy", erfc_v2, &erf_r, &erf_s);
    t1!("erfc_v3 branchy", erfc_v3, &erf_r, &erf_s);
    t1!("f64::tanh", f64::tanh, &tanh_r, &tanh_s);
    t1!("tanh_pade33", tanh_pade33, &tanh_r, &tanh_s);
    t1!("tanh_via_exp12", tanh_via_exp, &tanh_r, &tanh_s);

    println!("\n== pow timings ns/elem: scalar / map-randomx / map-sortedx ==");
    macro_rules! t2 {
        ($name:expr, $f:expr) => {
            println!(
                "{:<22} {:8.2} {:8.2} {:8.2}",
                $name,
                bench_scalar2(&$f, &pow_x, &pow_y),
                bench_map2(&$f, &pow_x, &pow_y),
                bench_map2(&$f, &pow_xs, &pow_y)
            );
        };
    }
    t2!("f64::powf", |x: f64, y: f64| x.powf(y));
    t2!("libm::pow", |x: f64, y: f64| libm::pow(x, y));
    t2!("pow_kernel", pow_kernel);
    t2!("pow_kernel_libmlog", pow_kernel_libmlog);

    // ---- LUT candidates ----
    println!("\n== LUT + linear interpolation ==");
    let half_ln2 = core::f64::consts::LN_2 / 2.0;
    for n in [256usize, 1024, 4096, 16384] {
        let lut = Lut::new(-half_ln2, half_ln2, n, f64::exp);
        let (a, r) = rel_err(|x| exp_lut_eval(&lut, x), &grid(-40.0, 40.0), f64::exp);
        println!(
            "exp_lut[{n:6}] ({} KB): max abs {a:.3e} max rel {r:.3e} scalar-random {:.2} map-random {:.2} map-sorted {:.2}",
            (n + 1) * 8 / 1024,
            bench_scalar(|x: f64| exp_lut_eval(&lut, x), &exp_r),
            bench_map1(|x: f64| exp_lut_eval(&lut, x), &exp_r),
            bench_map1(|x: f64| exp_lut_eval(&lut, x), &exp_s)
        );
    }
    let tanh_lut = Lut::new(-5.0, 5.0, 4096, f64::tanh);
    let (a, _) = rel_err(|x| tanh_lut.eval(x), &grid(-5.0, 5.0), f64::tanh);
    println!(
        "tanh_lut[4096] (32 KB, [-5,5]): max abs {a:.3e} scalar {:.2} map-random {:.2} map-sorted {:.2}",
        bench_scalar(|x: f64| tanh_lut.eval(x), &tanh_r),
        bench_map1(|x: f64| tanh_lut.eval(x), &tanh_r),
        bench_map1(|x: f64| tanh_lut.eval(x), &tanh_s)
    );
    let erf_lut = Lut::new(-4.0, 4.0, 8192, libm::erf);
    let (a, _) = rel_err(|x| erf_lut.eval(x), &grid(-4.0, 4.0), libm::erf);
    println!(
        "erf_lut[8192] (64 KB, [-4,4]): max abs {a:.3e} scalar {:.2} map-random {:.2} map-sorted {:.2}",
        bench_scalar(|x: f64| erf_lut.eval(x), &erf_r),
        bench_map1(|x: f64| erf_lut.eval(x), &erf_r),
        bench_map1(|x: f64| erf_lut.eval(x), &erf_s)
    );
    let sin_lut = Lut::new(0.0, core::f64::consts::TAU, 8192, f64::sin);
    let sin_r = rng_xs(n, 0.0, core::f64::consts::TAU, 82);
    let sin_s = sorted_xs(n, 0.0, core::f64::consts::TAU);
    let (a, _) = rel_err(|x| sin_lut.eval(x), &grid(0.0, core::f64::consts::TAU), f64::sin);
    println!(
        "sin_lut[8192] (64 KB, [0,2pi]): max abs {a:.3e} scalar {:.2} map-random {:.2} map-sorted {:.2}",
        bench_scalar(|x: f64| sin_lut.eval(x), &sin_r),
        bench_map1(|x: f64| sin_lut.eval(x), &sin_r),
        bench_map1(|x: f64| sin_lut.eval(x), &sin_s)
    );
    let _ = INV_LN2;
}
