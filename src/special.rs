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
/// 80 terms for x ≥ 2, or 12 for x ≥ 8) above.
pub fn erfcx(x: f64) -> f64 {
    if x < ERFCX_CF_FROM {
        return (x * x).exp() * libm::erfc(x);
    }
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

/// Euclidean modulo in `[0, period)` for a positive finite period.
pub(crate) fn modulo(x: f64, period: f64) -> f64 {
    let r = x - period * (x / period).floor();
    if r >= period {
        r - period
    } else {
        r
    }
}

// Imported here, after all production code, so that adding it moves no production line:
// panic locations, and so the build hash, stay unchanged.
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
