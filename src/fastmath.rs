//! Fast-math kernel policies for tape execution (exploration prototype, round 2).
//!
//! Default policy is platform/libm, bit-identical to the historical code. Opt-in
//! Cargo features swap in branchless polynomial/rational kernels (measured in
//! bench/trigexplore/micro/src/bin/fastmath.rs):
//! * `fast-exp`:  Cody-Waite ln2 reduction + degree-12 Taylor exp (rel err ~3e-16).
//! * `fast-pow`:  exp2(y*log2(x)) via atanh-series log2 (rel err ~2e-15, x > 0).
//! * `fast-erf`:  erf/erfc via Taylor series (Estrin) on `[0,2]`, Chebyshev-fit
//!   erfcx polynomial on `[2,6]`, Pade[8/8] erfcx beyond (abs err ~9e-16).
//! * `fast-tanh`: tanh via the exp policy: sign(x)*(1-e)/(1+e), e = exp(-2|x|).
//! * `fast-log`:  ln via split-HI/LO ln2 + 9-term atanh (abs err ~4e-16), and
//!   log1p via the range-reduced rr9 kernel (atanh argument formed from x
//!   directly, so tiny-x relative accuracy survives; abs err ~4e-16).
//!
//! No per-element libm fallback branches (they scalarise tape loops; measured
//! in bench/trigexplore/micro/src/bin/alias.rs). Lanes outside each kernel's
//! domain (|x| huge for exp, x <= 0 for pow, non-finite for tanh/erf) may
//! return finite garbage instead of the libm value, so the tape evaluator
//! pairs each kernel with a separate fixup scan (`exp_needs_fixup` and
//! friends): the branchless kernel runs over all lanes first, then flagged
//! lanes are recomputed with libm into their output slots. In-domain lanes
//! match libm to kernel accuracy; flagged lanes match libm exactly.

#![allow(dead_code)]

const MAGIC: f64 = 6755399441055744.0; // 2^52 + 2^51
const INV_LOG2E: f64 = std::f64::consts::LOG2_E;
// Excessive-precision digits kept: they document the Cody-Waite HI/LO split.
#[allow(clippy::excessive_precision)]
const LN2_HI: f64 = 6.93147180369123816490e-01;
// Excessive-precision digits kept: they document the Cody-Waite HI/LO split.
#[allow(clippy::excessive_precision)]
const LN2_LO: f64 = 1.90821492927058770002e-10; // HI + LO == ln2 to 2e-22
const LN2: f64 = std::f64::consts::LN_2;
const SQRT_2: f64 = std::f64::consts::SQRT_2;
const TWO_OVER_LN2: f64 = 2.8853900817779268;
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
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

/// The branchless exp kernel unconditionally, for the `order-policy`
/// tape fixup dispatcher: identical to [`exp_eval`] under `fast-exp`, and
/// the kernel (rather than libm) when only `order-policy` is on. The tape
/// passes it as `unary_selected`'s kernel argument and only invokes it
/// when the per-instruction use-kernel selection is on, so widening
/// `exp_eval`'s own policy is unnecessary. Unused without `order-policy`
/// (or `fast-exp`, where `exp_eval` already reaches the same kernel).
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn exp_kernel_eval(x: f64) -> f64 {
    exp_kernel(x)
}

/// Whether the tape fixup scan must recompute exp(x) with libm: x outside
/// [`EXP_FIXUP_LO`]..=[`EXP_FIXUP_HI`], or non-finite (NaN included: the
/// comparisons are false for NaN, so the negation flags it).
#[inline]
pub(crate) fn exp_needs_fixup(x: f64) -> bool {
    !(EXP_FIXUP_LO..=EXP_FIXUP_HI).contains(&x)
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
// NaN-catching by design: `!(x >= MIN_POSITIVE)` must flag NaN bases.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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

// ---- ln / log1p (round-3 probe: bench/trigexplore/micro/src/bin/fastlog.rs) ----

/// atanh(u) = u(1 + z/3 + z^2/5 + ... + z^8/17), z = u^2, 9 terms. For
/// |u| <= (sqrt(2)-1)/(sqrt(2)+1) ~ 0.172 (the extraction below) the first
/// omitted term is ~2e-16 relative to u.
#[inline(always)]
fn atanh9(u: f64) -> f64 {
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
    u * p
}

#[inline(always)]
fn ln_kernel(x: f64) -> f64 {
    // Branchless extraction (micro `extract_bl`, bit-identical timing to the
    // floating-select form): x = mm * 2^ee with mm in [sqrt(1/2), sqrt(2)).
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant_bits = (bits & !(0x7ffu64 << 52)) | (1023u64 << 52); // [1,2)
    let big = mant_bits > SQRT_2.to_bits();
    let mask = 0u64.wrapping_sub(big as u64);
    let mm_bits = (mant_bits & !mask) | ((mant_bits - (1u64 << 52)) & mask);
    let ee = e + (mask >> 63) as i64;
    let mm = f64::from_bits(mm_bits);
    let u = (mm - 1.0) / (mm + 1.0);
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh9(u)))
}

/// ln under the active policy (libm by default).
#[inline(always)]
pub(crate) fn ln_eval(x: f64) -> f64 {
    #[cfg(feature = "fast-log")]
    {
        ln_kernel(x)
    }
    #[cfg(not(feature = "fast-log"))]
    {
        x.ln()
    }
}

/// Whether the tape fixup scan must recompute ln(x) with libm: x below the
/// smallest normal (subnormal/zero/negative — the bit extraction assumes a
/// normal mantissa) or non-finite. NaN is caught by the first clause
/// (`NaN >= MIN_POSITIVE` is false).
// NaN-catching by design: `!(x >= MIN_POSITIVE)` must flag NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[inline]
pub(crate) fn ln_needs_fixup(x: f64) -> bool {
    !(x >= f64::MIN_POSITIVE) || !x.is_finite()
}

/// Smallest x whose rr9 exponent ee would be >= 1023 (1+x >= 2^1023): the
/// denominator `x + (1 + 2^ee)` then overflows to +inf (and at ee == 1024
/// `pow2` itself is +inf), so the kernel collapses to ee*ln2 / NaN there.
/// Those lanes are flagged for the exact scan as well. (The micro probe's
/// specials stop at 1e300; at 1e308 the unflagged kernel is off by ~0.11 —
/// measured in-crate and covered by the fixup test below.)
const LOG1P_EE_OVERFLOW: f64 = f64::from_bits(2046u64 << 52); // 2^1023

#[inline(always)]
fn log1p_kernel(x: f64) -> f64 {
    // Range-reduced rr9 (micro `log1p_rr_bl`): with 1+x = m*2^ee,
    // m in [sqrt(1/2), sqrt(2)), ee comes from the bit pattern of (1+x) but
    // the atanh argument u = (m-1)/(m+1) is formed directly from x as
    // (x + (1-2^ee)) / (x + (1+2^ee)) — never from the rounded mantissa of
    // (1+x) — so for ee == 0 this is exactly x/(2+x) and tiny-x relative
    // accuracy is preserved. For large |ee| the low bits lost in
    // (1 -/+ 2^ee) are negligible because ulp(result) is then large.
    let bits = (1.0 + x).to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant_bits = (bits & !(0x7ffu64 << 52)) | (1023u64 << 52);
    let big = mant_bits > SQRT_2.to_bits();
    let ee = e + big as i64;
    let pow2 = f64::from_bits(((ee + 1023) as u64) << 52);
    let u = (x + (1.0 - pow2)) / (x + (1.0 + pow2));
    let ef = ee as f64;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, 2.0 * atanh9(u)))
}

/// log1p under the active policy (libm by default).
#[inline(always)]
pub(crate) fn log1p_eval(x: f64) -> f64 {
    #[cfg(feature = "fast-log")]
    {
        log1p_kernel(x)
    }
    #[cfg(not(feature = "fast-log"))]
    {
        x.ln_1p()
    }
}

/// Whether the tape fixup scan must recompute log1p(x) with libm: x <= -1
/// (result -inf/NaN; the kernel returns finite garbage there), non-finite
/// (the kernel maps +inf to NaN), |x| subnormal or zero (`x.abs() <
/// MIN_POSITIVE` includes +-0: the kernel returns +0 for -0 and loses
/// subnormal inputs entirely because 1+x rounds to 1), or x so large that
/// ee would be >= 1023 ([`LOG1P_EE_OVERFLOW`]).
#[inline]
pub(crate) fn log1p_needs_fixup(x: f64) -> bool {
    !x.is_finite() || x <= -1.0 || x.abs() < f64::MIN_POSITIVE || x >= LOG1P_EE_OVERFLOW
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
            arr[n] =
                (if n % 2 == 0 { 1.0 } else { -1.0 }) * TWO_OVER_SQRT_PI / (f * (2 * n + 1) as f64);
            n += 1;
        }
        arr
    }};
}

const ERF_TABLE_32: [f64; 33] = erf_table!(33);

// sqrt(pi) * x * erfcx(x) as a polynomial in w = 1/x^2 on w in [1/36, 1/4]
// (Chebyshev deg-18 fit in monomial basis; max err 5.2e-15 in g).
const ERFCX_MONO: [f64; 19] = [
    0.9999999999474705,
    -0.4999999866176107,
    0.7499984404249227,
    -1.8748891055675134,
    6.55708007624186,
    -29.336504156031992,
    157.03807904188588,
    -937.0591310266391,
    5762.376501793085,
    -33905.86816946367,
    179831.32990276496,
    -822264.5179013476,
    3131127.625151397,
    -9628993.152597878,
    23137117.88381654,
    -41628738.13971251,
    52579557.95028683,
    -41484149.31466196,
    15358486.618060771,
];

const ERFCX_PADE8_P: [f64; 9] = [
    1.0,
    67.5,
    1751.75,
    22361.625,
    149149.6875,
    509030.15625,
    803914.453125,
    456545.7421875,
    40320.0,
];
const ERFCX_PADE8_Q: [f64; 9] = [
    1.0,
    68.0,
    1785.0,
    23205.0,
    159534.375,
    574323.75,
    1005066.5625,
    717904.6875,
    134607.12890625,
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
// NaN-catching by design: `!(|x| <= 1e6)` must flag NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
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
        (0..n)
            .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
            .collect()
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
                            (EXP_FIXUP_LO - 1e-6..=EXP_FIXUP_HI + 1e-6).contains(&z),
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

    fn log_grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        let (a, b) = (lo.ln(), hi.ln());
        (0..n)
            .map(|i| (a + (b - a) * i as f64 / (n - 1) as f64).exp())
            .collect()
    }

    #[test]
    fn ln_log1p_accuracy_matches_the_survey() {
        // ln_split9 (micro fastlog.rs): max abs ~4.4e-16 on [1e-3, 1e4].
        for xs in [
            log_grid(1e-3, 1e4, 200_001),
            grid(1.0 - 1e-6, 1.0 + 1e-6, 200_001),
        ] {
            let e = xs
                .iter()
                .map(|&x| (ln_kernel(x) - x.ln()).abs())
                .fold(0.0, f64::max);
            assert!(e < 1e-14, "ln abs {e}");
        }
        // Wide range: abs error grows with ulp(ln x) (~1.1e-13 near ln ~ 690).
        let e = log_grid(1e-300, 1e300, 200_001)
            .iter()
            .map(|&x| (ln_kernel(x) - x.ln()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-12, "ln wide abs {e}");
        // log1p rr9 (micro): abs 4.4e-16 on [-0.9, 10], tiny-x relative kept.
        let e = grid(-0.9, 10.0, 200_001)
            .iter()
            .map(|&x| (log1p_kernel(x) - x.ln_1p()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-14, "log1p abs {e}");
        let e = grid(-1e-12, 1e-12, 200_001)
            .iter()
            .map(|&x| (log1p_kernel(x) - x.ln_1p()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-24, "log1p tiny abs {e}");
        let e = grid(-1e-4, 1e-4, 200_001)
            .iter()
            .map(|&x| (log1p_kernel(x) - x.ln_1p()).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-18, "log1p small abs {e}");
        // Wide log1p: rel err ~1e-15 (1+x log-spaced, micro rr9 sweep).
        let xs: Vec<f64> = {
            let (a, b) = ((0.1f64).ln(), (11.0f64).ln());
            (0..200_001)
                .map(|i| (a + (b - a) * i as f64 / 200_000.0).exp() - 1.0)
                .collect()
        };
        let (mut ea, mut er) = (0.0f64, 0.0f64);
        for &x in &xs {
            let d = (log1p_kernel(x) - x.ln_1p()).abs();
            ea = ea.max(d);
            er = er.max(d / x.ln_1p().abs());
        }
        assert!(ea < 1e-14 && er < 1e-12, "log1p wide abs {ea} rel {er}");
    }

    #[test]
    fn ln_log1p_fixup_predicates_cover_out_of_domain_lanes() {
        for x in [f64::MIN_POSITIVE, 0.5, 1.0, 2.0, 1e300, f64::MAX] {
            assert!(!ln_needs_fixup(x), "ln {x}");
        }
        for x in [
            0.0,
            -0.0,
            -1.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE / 2.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(ln_needs_fixup(x), "ln {x}");
        }
        for x in [1e-300, -0.5, -0.999999, 1.0, 10.0, 1e300] {
            assert!(!log1p_needs_fixup(x), "log1p {x}");
        }
        for x in [
            -1.0,
            -2.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(1),
            -f64::from_bits(1),
            0.0,
            -0.0,
            LOG1P_EE_OVERFLOW,
            f64::MAX,
        ] {
            assert!(log1p_needs_fixup(x), "log1p {x}");
        }
        // Just below the ee-overflow threshold the kernel is still faithful;
        // at/above it the denominator overflows (1e308: off by ~0.11 unflagged).
        assert!(log1p_needs_fixup(1e308));
        let x = f64::from_bits(LOG1P_EE_OVERFLOW.to_bits() - 1);
        assert!(!log1p_needs_fixup(x));
        assert!(
            (log1p_kernel(x) - x.ln_1p()).abs() < 1e-12,
            "log1p(2^1023-) kernel {} vs {}",
            log1p_kernel(x),
            x.ln_1p()
        );
    }

    #[test]
    fn ln_log1p_special_values_where_defined() {
        assert_eq!(ln_kernel(1.0), 0.0);
        assert!((ln_kernel(2.0) - 2.0f64.ln()).abs() < 1e-15);
        assert!((ln_kernel(f64::MAX) - f64::MAX.ln()).abs() < 1e-12);
        assert_eq!(log1p_kernel(0.0), 0.0);
        // -0 comes back +0 from the kernel; the fixup scan flags it (above).
        assert_eq!(log1p_kernel(-0.0), 0.0);
        assert!((log1p_kernel(1.0) - 1.0f64.ln_1p()).abs() < 1e-15);
        assert!((log1p_kernel(-0.5) - (-0.5f64).ln_1p()).abs() < 1e-15);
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
