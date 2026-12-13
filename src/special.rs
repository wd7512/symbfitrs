//! Special functions not in `libm`: the scaled complementary error function and
//! the overflow-safe product exp(a)·erfc(b) used by Mantid's BackToBackExponential.

use crate::tape::Un;

pub(crate) const FUNCS: &[(&str, Un)] = &[
    ("exp", Un::Exp),
    ("log", Un::Log),
    ("ln", Un::Log),
    ("sqrt", Un::Sqrt),
    ("sin", Un::Sin),
    ("cos", Un::Cos),
    ("tan", Un::Tan),
    ("tanh", Un::Tanh),
    ("sinh", Un::Sinh),
    ("cosh", Un::Cosh),
    ("atan", Un::Atan),
    ("arctan", Un::Atan),
    ("asin", Un::Asin),
    ("arcsin", Un::Asin),
    ("acos", Un::Acos),
    ("arccos", Un::Acos),
    ("abs", Un::Abs),
    ("sign", Un::Sign),
    ("erf", Un::Erf),
    ("erfc", Un::Erfc),
    ("step", Un::Step),
    ("wrap", Un::Wrap),
];

const SQRT_PI: f64 = 1.772_453_850_905_516;

/// erfcx(x) = exp(x²)·erfc(x): direct below 2, continued fraction (backward recurrence,
/// 80 terms for x ≥ 2, or 12 for x ≥ 8) above. With feature `erfcx-fast`, the
/// continued fraction is replaced by polynomial/Padé kernels (see below).
pub fn erfcx(x: f64) -> f64 {
    if x < ERFCX_CF_FROM {
        return (x * x).exp() * libm::erfc(x);
    }
    #[cfg(feature = "erfcx-fast")]
    {
        return erfcx_fast(x);
    }
    #[cfg(not(feature = "erfcx-fast"))]
    {
        let mut k = x;
        let terms = if x >= ERFCX_CF_SHORT_FROM {
            ERFCX_CF_SHORT_TERMS
        } else {
            ERFCX_CF_TERMS
        };
        for n in (1..=terms).rev() {
            k = x + (n as f64 * 0.5) / k;
        }
        1.0 / (SQRT_PI * k)
    }
}

/// exp(a)·erfc(b) without overflow.
pub fn expwerfc(a: f64, b: f64) -> f64 {
    if b >= 0.0 {
        (a - b * b).exp() * erfcx(b)
    } else {
        a.exp() * libm::erfc(b)
    }
}

pub(crate) fn sign(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x.signum()
    }
}

pub(crate) fn step(x: f64) -> f64 {
    x.partial_cmp(&0.0)
        .map_or(f64::NAN, |order| f64::from(order.is_ge()))
}

pub(crate) fn wrap(x: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    let y = x - TAU * ((x + PI) / TAU).floor();
    // Large quotients lose the phase. At the cut, rounding can also put y outside the interval.
    if x.abs() <= 1e6 && (-PI..PI).contains(&y) {
        y
    } else {
        x.sin().atan2(x.cos())
    }
}

// Feature `erfcx-fast` kernels for x ≥ 2. With g(w) = √π·x·erfcx(x), w = 1/x²:
// monomial degree 18 on [2, 6] (w ∈ [1/36, 1/4]) and Padé[8/8] on x > 6.
// The monomial coefficients are the monomial-basis conversion of a degree-18
// Chebyshev–Lobatto interpolant of g on w ∈ [1/36, 1/4] (19 nodes, 80-digit
// arithmetic); verified on a 400001-point grid: max |Δg| 4.1e-15, max rel.
// erfcx error 4.2e-15 on [2, 6]. The Padé coefficients are the exact rational
// [8/8] approximant matching the asymptotic series of g to order 16; verified
// on a 400001-point grid: max rel. error 5.7e-14 on [6, 26] (falling to
// ~1e-15 beyond). Combined on [2, 26]: max rel. error 5.7e-14, max abs. error
// 1.4e-15 vs exp(x²)·erfc(x). Huge x: x² overflows to ∞ for x ≳ 1.3e154, so
// w = 0 and P(0)/Q(0) = 1 gives the asymptotic limit 1/(√π·x) (true relative
// correction −w/2 is < 3e-309 there); x = ∞ gives 0, NaN gives NaN (the
// x ≤ 6 test is false, so NaN takes the Padé branch and propagates).
#[cfg(feature = "erfcx-fast")]
const ERFCX_FAST_MONO: [f64; 19] = [
    0.9999999999347648,
    -0.4999999839658928,
    0.7499981882233013,
    -1.8748745528605937,
    6.55650808917826,
    -29.320213912818396,
    156.68915298724679,
    -931.3046696857805,
    5688.226906292304,
    -33153.13942393576,
    173792.84130091622,
    -784050.3002141655,
    2941647.4245470474,
    -8902396.389489088,
    21028261.061804373,
    -37155492.682523385,
    46044569.33161468,
    -35612105.13486079,
    12914171.756172739,
];

#[cfg(feature = "erfcx-fast")]
const ERFCX_FAST_PADE_P: [f64; 9] = [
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

#[cfg(feature = "erfcx-fast")]
const ERFCX_FAST_PADE_Q: [f64; 9] = [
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

#[cfg(feature = "erfcx-fast")]
#[inline]
fn erfcx_fast(x: f64) -> f64 {
    let w = 1.0 / (x * x);
    if x <= 6.0 {
        let mut pv = ERFCX_FAST_MONO[18];
        for &c in ERFCX_FAST_MONO[..18].iter().rev() {
            pv = pv.mul_add(w, c);
        }
        pv / (SQRT_PI * x)
    } else {
        let mut pv = ERFCX_FAST_PADE_P[8];
        for &c in ERFCX_FAST_PADE_P[..8].iter().rev() {
            pv = pv.mul_add(w, c);
        }
        let mut qv = ERFCX_FAST_PADE_Q[8];
        for &c in ERFCX_FAST_PADE_Q[..8].iter().rev() {
            qv = qv.mul_add(w, c);
        }
        pv / qv / (SQRT_PI * x)
    }
}

// Imported here, after all production code, so that adding it moves no production line:
// panic locations, and so the build hash, stay unchanged.
#[allow(unused_imports)]
use crate::constants::{ERFCX_CF_FROM, ERFCX_CF_SHORT_FROM, ERFCX_CF_SHORT_TERMS, ERFCX_CF_TERMS};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn erfcx_continuity() {
        for x in [2.0f64, 3.0, 5.0, 10.0] {
            let direct = (x * x).exp() * libm::erfc(x);
            assert!(((erfcx(x) - direct) / direct).abs() < 1e-13, "x={x}");
        }
        let lo = erfcx(2.0 - 1e-12);
        assert!(((lo - erfcx(2.0)) / lo).abs() < 1e-11);
        assert!((erfcx(1e6) * 1e6 * SQRT_PI - 1.0).abs() < 1e-11);
        assert!((expwerfc(0.5, 0.3) - 0.5f64.exp() * libm::erfc(0.3)).abs() < 1e-15);
    }
    #[cfg(feature = "erfcx-fast")]
    #[test]
    fn erfcx_fast_matches_continued_fraction() {
        // Reference: the default continued fraction (80 terms, 12 from x ≥ 8).
        fn erfcx_cf(x: f64) -> f64 {
            let mut k = x;
            let terms = if x >= ERFCX_CF_SHORT_FROM {
                ERFCX_CF_SHORT_TERMS
            } else {
                ERFCX_CF_TERMS
            };
            for n in (1..=terms).rev() {
                k = x + (n as f64 * 0.5) / k;
            }
            1.0 / (SQRT_PI * k)
        }
        let mut max_cf = 0.0f64;
        let mut max_direct = 0.0f64;
        for i in 0..=24_000 {
            let x = 2.0 + i as f64 * 0.001;
            let fast = erfcx(x);
            max_cf = max_cf.max(((fast - erfcx_cf(x)) / fast).abs());
            // exp(x²) overflows beyond ~26.6; the grid stops at 26.
            let direct = (x * x).exp() * libm::erfc(x);
            max_direct = max_direct.max(((fast - direct) / direct).abs());
        }
        assert!(max_cf < 1e-12, "vs continued fraction: {max_cf:e}");
        assert!(max_direct < 1e-13, "vs exp(x²)*erfc(x): {max_direct:e}");
        // Huge / non-finite x: w underflows to 0, giving 1/(√π x).
        for x in [1e6, 1e100, 1e200] {
            let expected = 1.0 / (SQRT_PI * x);
            assert!(((erfcx(x) - expected) / expected).abs() < 1e-12, "x={x}");
        }
        assert_eq!(erfcx(f64::INFINITY), 0.0);
        assert!(erfcx(f64::NAN).is_nan());
    }
    #[test]
    fn wrap_matches_the_trigonometric_definition() {
        use std::f64::consts::PI;
        // The modulo form pins [-PI, PI); sin/atan2 pins (-PI, PI]. Away from
        // the cut they agree to rounding; at the cut they differ by 2*PI.
        for i in -200..=200 {
            let x = f64::from(i) * 0.37;
            let expected = x.sin().atan2(x.cos());
            let got = wrap(x);
            assert!((-PI..PI).contains(&got), "x={x} got={got}");
            if (expected.abs() - PI).abs() > 1e-9 {
                assert!(
                    (got - expected).abs() < 1e-10,
                    "x={x} got={got} expected={expected}"
                );
            }
        }
        assert_eq!(wrap(0.0), 0.0);
        assert_eq!(wrap(PI), -PI);
        assert_eq!(wrap(-PI), -PI);
        assert_eq!(wrap(2.0 * PI), 0.0);
        assert_eq!(wrap(-2.0 * PI), 0.0);
        assert!((wrap(PI - 1e-12) - (PI - 1e-12)).abs() < 1e-10);
        assert!((wrap(PI + 1e-12) - (-PI + 1e-12)).abs() < 1e-10);
        assert!((wrap(-PI - 1e-12) - (PI - 1e-12)).abs() < 1e-10);
        assert!((wrap(-PI + 1e-12) - (-PI + 1e-12)).abs() < 1e-10);
        for angle in [PI.next_down(), 1e16, -1e20, f64::MAX] {
            assert_eq!(wrap(angle), angle.sin().atan2(angle.cos()));
        }
        let big = 1e6;
        let got = wrap(big);
        assert!((-PI..PI).contains(&got), "got={got}");
        // Rounding in the reduction grows with |x|, hence the looser bound.
        assert!((got - big.sin().atan2(big.cos())).abs() < 1e-9, "got={got}");
        assert!(wrap(f64::NAN).is_nan());
        assert!(wrap(f64::INFINITY).is_nan());
        assert!(wrap(f64::NEG_INFINITY).is_nan());
    }
}
