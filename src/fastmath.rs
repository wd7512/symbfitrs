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
//! No per-element libm fallback branches (they scalarise tape loops; measured
//! in bench/trigexplore/micro/src/bin/alias.rs). Lanes outside each kernel's
//! domain (|x| huge for exp, x <= 0 for pow, non-finite for tanh/erf) may
//! return finite garbage instead of the libm value, so the tape evaluator
//! pairs each kernel with a separate fixup scan ([`exp_needs_fixup`] and
//! friends): the branchless kernel runs over all lanes first, then flagged
//! lanes are recomputed with libm into their output slots. In-domain lanes
//! match libm to kernel accuracy; flagged lanes match libm exactly.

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

/// exp-kernel safe range for its argument. The kernel clamps the binary
/// exponent k to [-1022, 1023], so it is faithful only while the unclamped
/// nearest k lies in that range, i.e. argument in [-1022.5, 1023.5] * ln2
/// = [-708.74, 709.44]; [-708, 709] sits strictly inside (Taylor argument
/// |r| <= ln2/2 there, subnormal results excluded). Lanes outside overflow
/// to +inf / underflow to 0 in libm but return finite garbage here.
const EXP_FIXUP_LO: f64 = -708.0;
const EXP_FIXUP_HI: f64 = 709.0;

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

/// Whether the tape fixup scan must recompute exp(x) with libm: x outside
/// [`EXP_FIXUP_LO`]..=[`EXP_FIXUP_HI`], or non-finite (NaN included: the
/// comparisons are false for NaN, so the negation flags it).
#[inline]
pub(crate) fn exp_needs_fixup(x: f64) -> bool {
    !(x >= EXP_FIXUP_LO && x <= EXP_FIXUP_HI)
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

/// Whether the tape fixup scan must recompute pow(x, y) with libm.
///
/// Flagged: base not a normal positive (x <= 0 incl. -0, NaN, or subnormal —
/// `log2_kernel`'s bit extraction assumes a normal mantissa), either operand
/// non-finite (covers pow(1, NaN) = 1 and pow(inf, 0) = 1), or the exp
/// argument z = y*log2(x)*ln2 leaving the exp kernel's safe range. The
/// overflow test uses the exponent interval log2(x) in [e, e+1) (e from the
/// bit pattern) instead of recomputing `log2_kernel` in the scan: it is
/// conservative only within one exponent step of the boundary, where the
/// flagged lane is recomputed exactly anyway.
#[inline]
pub(crate) fn pow_needs_fixup(x: f64, y: f64) -> bool {
    if !(x >= f64::MIN_POSITIVE) || !x.is_finite() || !y.is_finite() {
        return true;
    }
    let e = ((x.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    let lo = e as f64 * LN2;
    let hi = lo + LN2;
    let (zlo, zhi) = if y >= 0.0 {
        (y * lo, y * hi)
    } else {
        (y * hi, y * lo)
    };
    zlo < EXP_FIXUP_LO || zhi > EXP_FIXUP_HI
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

/// Whether the tape fixup scan must recompute erf/erfc(x) with libm. The v3
/// kernels are absolute-accurate (~9e-16) on all ordinary finite x — erf
/// saturates to +-1 and erfc's internal exp(-x*x) garbage stays below
/// ~1e-160 for |x| <= 1e6 — but at extreme finite |x| that exp argument
/// overflows the clamped exp kernel and resurrects garbage, so |x| > 1e6
/// (and non-finite x, where the kernels return NaN instead of +-1/0/2) is
/// flagged. -0 is flagged too: the sign branch returns +0 for erf(-0).
#[inline]
pub(crate) fn erf_needs_fixup(x: f64) -> bool {
    !(x.abs() <= 1e6) || (x == 0.0 && x.is_sign_negative())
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

/// Whether the tape fixup scan must recompute tanh(x) with libm. The kernel
/// saturates |x| >= 20 branchlessly and is correct for +-inf, but NaN lanes
/// return 1.0 (`NaN.min(20)` is 20 and the sign test is false), and -0
/// returns +0 — both are flagged here.
#[inline]
pub(crate) fn tanh_needs_fixup(x: f64) -> bool {
    !x.is_finite() || (x == 0.0 && x.is_sign_negative())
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
    fn fixup_predicates_cover_out_of_domain_lanes() {
        // exp: faithful on [-708, 709], garbage (clamped k) outside it.
        for x in [-708.0, -100.0, 0.0, 100.0, 709.0] {
            assert!(!exp_needs_fixup(x), "exp {x}");
        }
        for x in [-709.0, 710.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert!(exp_needs_fixup(x), "exp {x}");
        }
        assert_eq!(710.0f64.exp(), f64::INFINITY);
        assert_eq!((-800.0f64).exp(), 0.0);
        // tanh: only non-finite (NaN kernel lane returns 1.0) and -0 flagged.
        for x in [
            -100.0,
            -1.0,
            0.0,
            1.0,
            100.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_eq!(tanh_needs_fixup(x), !x.is_finite(), "tanh {x}");
        }
        assert!(tanh_needs_fixup(f64::NAN));
        assert!(tanh_needs_fixup(-0.0));
        assert_eq!(tanh_kernel(f64::NAN), 1.0);
        // erf/erfc: |x| > 1e6, non-finite, and -0 flagged.
        for x in [-1e6, -8.0, 0.0, 8.0, 1e6] {
            assert!(!erf_needs_fixup(x), "erf {x}");
        }
        for x in [
            -1e6 - 1.0,
            1e6 + 1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -0.0,
        ] {
            assert!(erf_needs_fixup(x), "erf {x}");
        }
        assert!(erf_kernel(f64::INFINITY).is_nan());
        // pow: base <= 0 / subnormal / non-finite operands / overflow lanes.
        for (x, y) in [(2.0, 3.0), (0.5, -2.0), (1.0, 0.0), (10.0, 2.5)] {
            assert!(!pow_needs_fixup(x, y), "pow {x}^{y}");
        }
        for (x, y) in [
            (0.0, 0.0),
            (0.0, -1.0),
            (-0.0, 2.0),
            (-8.0, 3.0),
            (f64::from_bits(1), 1.0), // smallest subnormal base
            (f64::NAN, 1.0),
            (2.0, f64::NAN),
            (1.0, f64::INFINITY),
            (f64::INFINITY, 0.0),
            (2.0, 2000.0),
            (2.0, -2000.0),
            (10.0, 400.0),
        ] {
            assert!(pow_needs_fixup(x, y), "pow {x}^{y}");
        }
    }

    #[test]
    fn pow_fixup_predicate_is_sound_on_grid() {
        // Unflagged lanes must have their exp argument inside the safe range;
        // lanes clearly outside it must be flagged (interval conservatism
        // only flagged some in-range lanes near the boundary, never missed).
        for ei in (-300..=300).step_by(7) {
            for frac in [0.0f64, 0.25, 0.5, 0.999999] {
                let x = f64::from_bits(
                    (((ei + 1023) as u64) << 52) | ((frac * (1u64 << 52) as f64) as u64),
                );
                for y in [-2500.0, -100.0, -3.0, -0.5, 0.0, 0.7, 3.0, 100.0, 2500.0] {
                    let z = y * log2_kernel(x) * LN2;
                    if !pow_needs_fixup(x, y) {
                        assert!(
                            z >= EXP_FIXUP_LO - 1e-6 && z <= EXP_FIXUP_HI + 1e-6,
                            "unflagged pow {x}^{y} z={z}"
                        );
                    }
                    if z > EXP_FIXUP_HI + 1.0 || z < EXP_FIXUP_LO - 1.0 {
                        assert!(pow_needs_fixup(x, y), "missed pow {x}^{y} z={z}");
                    }
                }
            }
        }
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
