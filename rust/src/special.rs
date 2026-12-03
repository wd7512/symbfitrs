//! Special functions not in `libm`: the scaled complementary error function and
//! the overflow-safe product exp(a)·erfc(b) used by Mantid's BackToBackExponential.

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
        // `b*b` rounds by up to half an ulp. When `a` is close to `b²` that error
        // is amplified by exp: e.g. b≈8e8, a≈6.7e17 has a true exponent of -57,
        // but `a - b*b` is exactly zero. Subtract the exact squared remainder
        // (obtained with one fused multiply-add) as well.
        let bb = b * b;
        let exponent = if bb.is_finite() {
            let bb_rem = b.mul_add(b, -bb);
            (a - bb) - bb_rem
        } else {
            // Preserve the previous inf/NaN behaviour when b² overflows.
            a - bb
        };
        exponent.exp() * erfcx(b)
    } else {
        a.exp() * libm::erfc(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_err(got: f64, expected: f64) -> f64 {
        ((got - expected) / expected).abs()
    }

    #[test]
    fn erfcx_continuity() {
        for x in [2.0f64, 3.0, 5.0, 10.0] {
            let direct = (x * x).exp() * libm::erfc(x);
            assert!(rel_err(erfcx(x), direct) < 1e-13, "x={x}");
        }
        let lo = erfcx(2.0 - 1e-12);
        assert!(rel_err(lo, erfcx(2.0)) < 1e-11);
        assert!((erfcx(1e6) * 1e6 * SQRT_PI - 1.0).abs() < 1e-11);
    }

    /// Reference values computed with mpmath at 150 decimal digits:
    /// `exp(x^2) * erfc(x)` with `x` exactly the f64 literal shown.
    #[test]
    fn erfcx_matches_high_precision_reference() {
        const CASES: &[(f64, f64)] = &[
            (0.0, 1.0),
            (0.5, 0.61569034419292587487),
            (1.0, 0.42758357615580700441),
            (1.5, 0.32158541645431750235),
            (2.0, 0.25539567631050574387),
            (2.5, 0.21080636406114358065),
            (3.0, 0.17900115118138995042),
            (5.0, 0.11070463773306862637),
            (10.0, 0.056140992743822585858),
            (26.0, 0.021683584850562906616),
            (1e6, 5.6418958354747419216e-7),
            (-0.5, 1.9523604891825570933),
            (-1.0, 5.0089800807622834663),
            (-2.0, 108.94090438997797241),
            (-10.0, 5.3762342836322708968e43),
            (-20.0, 1.0442939379528287901e174),
            // Negative x uses `exp(x*x)`, so the rounding of x*x is amplified
            // by exp; this is the accuracy contract of that branch.
            (-23.341, 8.0473772747451847090e236),
            (-26.5, 1.9245531624185688092e305),
        ];
        for &(x, expected) in CASES {
            let tol = if x >= 0.0 { 2e-15 } else { 1e-13 };
            assert!(
                rel_err(erfcx(x), expected) < tol,
                "erfcx({x}): expected {expected}"
            );
        }
    }

    #[test]
    fn erfcx_special_inputs() {
        assert_eq!(erfcx(0.0), 1.0);
        assert_eq!(erfcx(-0.0), 1.0);
        assert!(erfcx(f64::NAN).is_nan());
        assert_eq!(erfcx(f64::INFINITY), 0.0);
        assert_eq!(erfcx(f64::NEG_INFINITY), f64::INFINITY);
        assert!(erfcx(-27.0).is_infinite()); // genuine overflow of exp(27²)·2
    }

    /// When `a` is very close to `b*b`, `a - b*b` can be zero even when the
    /// correctly rounded difference between the real values is dozens of units.
    /// These cases used to return `erfcx(b)` (~6e-10) instead of values that
    /// differ by 25+ orders of magnitude. References: mpmath, 150 digits.
    #[test]
    fn expwerfc_squared_exponent_cancellation() {
        const CASES: &[(f64, f64, f64)] = &[
            (
                819456734.4630921,
                6.715093396569146e17,
                8.89871243819074963e-35,
            ),
            (
                882285433.1064066,
                7.784275854717594e17,
                1.28963089126730235e-36,
            ),
            (
                919983890.2562706,
                8.463703583310619e17,
                2.60148373913783096e14,
            ),
            (
                884116494.2362604,
                7.816619753806156e17,
                9.2180573490035038e15,
            ),
        ];
        for &(b, a, expected) in CASES {
            assert!(
                rel_err(expwerfc(a, b), expected) < 1e-12,
                "expwerfc({a}, {b}): expected {expected}, got {}",
                expwerfc(a, b)
            );
        }
    }

    #[test]
    fn expwerfc_special_inputs_and_contract() {
        for &(a, b) in &[(0.5f64, 0.3f64), (1.0, -0.5), (-2.0, 1.5), (5.0, -3.0)] {
            let direct = a.exp() * libm::erfc(b);
            assert!(rel_err(expwerfc(a, b), direct) < 1e-14, "a={a}, b={b}");
        }
        assert_eq!(expwerfc(0.0, -0.0), 1.0);
        assert!(expwerfc(800.0, 0.0).is_infinite()); // exp(800) overflows
        assert_eq!(expwerfc(-800.0, -2.0), 0.0);
        assert_eq!(expwerfc(-1000.0, 1e6), 0.0);
        assert_eq!(expwerfc(1e308, 2e154), 0.0); // b² overflows; erfc(b) dominates
        assert_eq!(expwerfc(f64::INFINITY, 2.0), f64::INFINITY);
        assert_eq!(expwerfc(2.0, f64::INFINITY), 0.0);
        assert!(expwerfc(f64::INFINITY, f64::INFINITY).is_nan());
        assert!(expwerfc(f64::NAN, 0.0).is_nan());
        assert!(expwerfc(0.0, f64::NAN).is_nan());
    }
}
