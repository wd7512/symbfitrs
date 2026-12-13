//! Fast-math kernel policies for tape execution (exploration prototype, round 2).
//!
//! Default policy is platform/libm, bit-identical to the historical code. Opt-in
//! Cargo features swap in branchless polynomial/rational kernels (measured in
//! bench/trigexplore/micro/src/bin/fastmath.rs):
//! * `fast-exp`:  Cody-Waite ln2 reduction + degree-12 Taylor exp (rel err ~3e-16).
//! * `fast-pow`:  exp2(y*log2(x)) via atanh-series log2 (rel err ~2e-15, x > 0).
//! * `fast-erf`:  erf/erfc via Taylor series (Estrin) on [0,2], Chebyshev-fit
//!   erfcx polynomial on [2,6], Pade[8/8] erfcx beyond (abs err ~9e-16).
//! * `fast-tanh`: tanh via the exp policy: sign(x)*(1-e)/(1+e), e = exp(-2|x|).
//!
//! No per-element libm fallback branches (they scalarise tape loops). Lanes
//! outside each kernel's domain (|x| huge for exp, x <= 0 for pow, non-finite
//! for tanh) may return finite garbage instead of the libm value; a production
//! version pairs kernels with a fixup scan over those lanes (validated for
//! trig in bench/trigexplore/micro/src/bin/alias.rs). NaN propagates through
//! exp/erf arithmetic.

#![allow(dead_code)]

const MAGIC: f64 = 6755399441055744.0; // 2^52 + 2^51
const INV_LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10; // HI + LO == ln2 to 2e-22
const LN2: f64 = 0.6931471805599453;
const SQRT_2: f64 = 1.4142135623730951;
const TWO_OVER_LN2: f64 = 2.8853900817779268;
const TWO_OVER_SQRT_PI: f64 = 1.1283791670955126;
const SQRT_PI: f64 = 1.772453850905516;

#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}

// ---- exp ----------------------------------------------------------------------

#[inline(always)]
fn exp_kernel(x: f64) -> f64 {
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    // Degree-12 Taylor Horner in r, coefficients 1/i! as literals.
    let mut p = 1.0 / 479001600.0;
    p = f64::mul_add(1.0 / 39916800.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 3628800.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 362880.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 40320.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 5040.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 720.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 120.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 24.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 6.0, 1.0, p * r);
    p = f64::mul_add(0.5, 1.0, p * r);
    p = f64::mul_add(1.0, 1.0, p * r);
    p = f64::mul_add(1.0, 1.0, p * r);
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

/// exp under the active policy (libm by default).
#[inline(always)]
pub(crate) fn exp_eval(x: f64) -> f64 {
    #[cfg(feature = "fast-exp")]
    {
        exp_kernel(x)
    }
    #[cfg(not(feature = "fast-exp"))]
    {
        x.exp()
    }
}

// ---- log2 / pow ---------------------------------------------------------------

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
    exp_kernel(y * log2_kernel(x) * LN2)
}

/// pow under the active policy (libm by default). Kernel domain: x > 0.
#[inline(always)]
pub(crate) fn pow_eval(x: f64, y: f64) -> f64 {
    #[cfg(feature = "fast-pow")]
    {
        pow_kernel(x, y)
    }
    #[cfg(not(feature = "fast-pow"))]
    {
        x.powf(y)
    }
}

// ---- erf / erfc ----------------------------------------------------------------

macro_rules! erf_table {
    ($n:expr) => {{
        let mut arr = [0.0f64; $n];
        let mut f = 1.0f64;
        let mut n = 0usize;
        while n < $n {
            if n >= 2 {
                f *= n as f64;
            }
            arr[n] = (if n % 2 == 0 { 1.0 } else { -1.0 }) * TWO_OVER_SQRT_PI
                / (f * (2 * n + 1) as f64);
            n += 1;
        }
        arr
    }};
}

const ERF_TABLE_32: [f64; 33] = erf_table!(33);

// sqrt(pi) * x * erfcx(x) as a polynomial in w = 1/x^2 on w in [1/36, 1/4]
// (Chebyshev deg-18 fit in monomial basis; max err 5.2e-15 in g).
const ERFCX_MONO: [f64; 19] = [
    0.9999999999474705, -0.4999999866176107, 0.7499984404249227, -1.8748891055675134,
    6.55708007624186, -29.336504156031992, 157.03807904188588, -937.0591310266391,
    5762.376501793085, -33905.86816946367, 179831.32990276496, -822264.5179013476,
    3131127.625151397, -9628993.152597878, 23137117.88381654, -41628738.13971251,
    52579557.95028683, -41484149.31466196, 15358486.618060771,
];

const ERFCX_PADE8_P: [f64; 9] = [
    1.0, 67.5, 1751.75, 22361.625, 149149.6875, 509030.15625, 803914.453125, 456545.7421875,
    40320.0,
];
const ERFCX_PADE8_Q: [f64; 9] = [
    1.0, 68.0, 1785.0, 23205.0, 159534.375, 574323.75, 1005066.5625, 717904.6875, 134607.12890625,
];

#[inline(always)]
fn erf_series_estrin(x: f64) -> f64 {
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

#[inline(always)]
fn erfcx_mono(x: f64) -> f64 {
    let w = 1.0 / (x * x);
    let mut pv = ERFCX_MONO[18];
    let mut i = 18;
    while i > 0 {
        i -= 1;
        pv = ERFCX_MONO[i].mul_add(1.0, pv * w);
    }
    pv / (SQRT_PI * x)
}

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
    pv / qv / (SQRT_PI * x)
}

#[inline(always)]
fn erfc_pos(x: f64) -> f64 {
    if x <= 2.0 {
        1.0 - erf_series_estrin(x)
    } else if x <= 6.0 {
        exp_kernel(-x * x) * erfcx_mono(x)
    } else {
        exp_kernel(-x * x) * erfcx_pade8(x)
    }
}

#[inline(always)]
fn erf_kernel(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - erfc_pos(x)
    } else {
        erfc_pos(-x) - 1.0
    }
}

#[inline(always)]
fn erfc_kernel(x: f64) -> f64 {
    if x >= 0.0 {
        erfc_pos(x)
    } else {
        2.0 - erfc_pos(-x)
    }
}

/// erf under the active policy (libm crate by default).
#[inline(always)]
pub(crate) fn erf_eval(x: f64) -> f64 {
    #[cfg(feature = "fast-erf")]
    {
        erf_kernel(x)
    }
    #[cfg(not(feature = "fast-erf"))]
    {
        libm::erf(x)
    }
}

/// erfc under the active policy (libm crate by default).
#[inline(always)]
pub(crate) fn erfc_eval(x: f64) -> f64 {
    #[cfg(feature = "fast-erf")]
    {
        erfc_kernel(x)
    }
    #[cfg(not(feature = "fast-erf"))]
    {
        libm::erfc(x)
    }
}

// ---- tanh -----------------------------------------------------------------------

#[inline(always)]
fn tanh_kernel(x: f64) -> f64 {
    // Saturate the exp argument branchlessly; NaN lanes are fixup territory.
    let ax = x.abs().min(20.0);
    let e = exp_eval(-2.0 * ax);
    let s = (1.0 - e) / (1.0 + e);
    if x < 0.0 {
        -s
    } else {
        s
    }
}

/// tanh under the active policy (libm by default).
#[inline(always)]
pub(crate) fn tanh_eval(x: f64) -> f64 {
    #[cfg(feature = "fast-tanh")]
    {
        tanh_kernel(x)
    }
    #[cfg(not(feature = "fast-tanh"))]
    {
        x.tanh()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
    }

    #[test]
    fn accuracy_orders_match_the_survey() {
        let xs = grid(-40.0, 40.0, 200_001);
        let e = xs
            .iter()
            .map(|&x| ((exp_kernel(x) - x.exp()) / x.exp()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-13, "exp rel {e}");
        let e = grid(0.01, 100.0, 100_001)
            .iter()
            .map(|&x| (log2_kernel(x) - x.log2()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-13, "log2 abs {e}");
        let mut pe = 0.0f64;
        for i in 0..50_001 {
            let x = 0.05 + 9.95 * i as f64 / 50_000.0;
            let y = -2.0 + 5.0 * ((i * 7919 % 50_001) as f64 / 50_000.0);
            pe = pe.max(((pow_kernel(x, y) - x.powf(y)) / x.powf(y)).abs());
        }
        assert!(pe < 1e-12, "pow rel {pe}");
        let xs = grid(-8.0, 8.0, 200_001);
        let e = xs
            .iter()
            .map(|&x| (erf_kernel(x) - libm::erf(x)).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-13, "erf abs {e}");
        let e = xs
            .iter()
            .map(|&x| (erfc_kernel(x) - libm::erfc(x)).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-13, "erfc abs {e}");
        let e = xs
            .iter()
            .map(|&x| (tanh_kernel(x) - x.tanh()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-13, "tanh abs {e}");
    }

    #[test]
    fn special_values_propagate_where_defined() {
        assert_eq!(exp_kernel(0.0), 1.0);
        assert!(exp_kernel(f64::NAN).is_nan());
        assert!(erf_kernel(f64::NAN).is_nan());
        assert!(erfc_kernel(f64::NAN).is_nan());
        assert_eq!(erf_kernel(0.0), 0.0);
        assert!((erfc_kernel(0.0) - 1.0).abs() < 1e-15);
        assert_eq!(tanh_kernel(100.0), 1.0);
        assert_eq!(tanh_kernel(-100.0), -1.0);
        assert_eq!(tanh_kernel(0.0), 0.0);
    }
}
