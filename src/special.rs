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
/// 80 terms; converges to full precision for x ≥ 2) above.
pub fn erfcx(x: f64) -> f64 {
    if x < 2.0 {
        return (x * x).exp() * libm::erfc(x);
    }
    let mut k = x;
    for n in (1..=80).rev() {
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
    if x >= 0.0 {
        1.0
    } else if x < 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// Fold `x` into `[−π, π)`.
///
/// This is exactly `sin(x).atan2(cos(x))`, but the modulo reduction costs a few flops
/// instead of two transcendental calls plus `atan2`. The symbolic derivative is 1 either
/// way, so only the value path changes.
pub(crate) fn wrap(x: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    x - two_pi * ((x + std::f64::consts::PI) / two_pi).floor()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_matches_the_trigonometric_definition() {
        for i in -2000..=2000 {
            let x = i as f64 * 0.37;
            let a = wrap(x);
            let b = x.sin().atan2(x.cos());
            // Away from the ±π branch cut the two agree to rounding.
            if (a.abs() - std::f64::consts::PI).abs() > 1e-9 {
                assert!((a - b).abs() < 1e-10, "wrap({x}) = {a} vs {b}");
            }
        }
    }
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
}
