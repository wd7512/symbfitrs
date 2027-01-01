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
    // `floor` without its call, which x86-64 has no instruction for and which ran at every data
    // point. Exact wherever `y` is kept, as `turns` is small there.
    let turns = (x + PI) / TAU;
    let whole = turns as i64 as f64;
    let y = x - TAU * (whole - f64::from(u8::from(whole > turns)));
    // Large quotients lose the phase. At the cut, rounding can also put y outside the interval.
    if x.abs() <= 1e6 && (-PI..PI).contains(&y) {
        y
    } else {
        x.sin().atan2(x.cos())
    }
}

/// Euclidean modulo in `[0, period)` for a positive finite period. `%` is exact; only adding
/// the period to a tiny negative remainder can round up to `period`, which wraps to 0.
pub(crate) fn modulo(x: f64, period: f64) -> f64 {
    if !x.is_finite() || !(period > 0.0 && period.is_finite()) {
        return f64::NAN;
    }
    let r = x % period;
    let r = if r < 0.0 { r + period } else { r };
    if r == 0.0 || r >= period {
        0.0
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
    fn wrap_is_bit_for_bit_what_floor_gave() {
        use std::f64::consts::{PI, TAU};
        let with_floor = |x: f64| {
            let y = x - TAU * ((x + PI) / TAU).floor();
            if x.abs() <= 1e6 && (-PI..PI).contains(&y) {
                y
            } else {
                x.sin().atan2(x.cos())
            }
        };
        let mut xs = vec![
            0.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            1e6,
            1.5e6,
            1e18,
            1e300,
        ];
        xs.extend([f64::MAX, f64::INFINITY, f64::NAN]);
        // Every cut near zero and at the far end, and its neighbours.
        for k in (-2001_i32..=2001).chain(318_000..318_320) {
            let cut = f64::from(k) * PI;
            xs.extend([cut, cut.next_up(), cut.next_down(), cut / 7.0]);
        }
        let mut seed = 1_u64;
        for _ in 0..200_000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            xs.push(f64::from_bits(seed));
            xs.push((seed >> 11) as f64 / 4e9 - 1e6);
        }
        for x in xs.iter().flat_map(|&x| [x, -x]) {
            assert_eq!(wrap(x).to_bits(), with_floor(x).to_bits(), "{x:e}");
        }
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
    #[test]
    fn modulo_is_exact_and_in_range() {
        assert_eq!(modulo(1e20, 3.0), 1.0); // 10^20 = 1 (mod 3)
        assert_eq!(modulo(1e20, 3.0), 1e20_f64 % 3.0);
        assert_eq!(modulo(-1e20, 3.0), 2.0);
        assert_eq!(modulo(-1e-17, 360.0), 0.0);
        assert_eq!(modulo(-1e-300, 3.0), 0.0); // tiny negative remainder rounds to period
        assert_eq!(modulo(-360.0, 360.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(modulo(-0.0, 3.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(modulo(-370.0, 360.0), 350.0);
        // x / period overflows to infinity, but fmod is exact without forming the quotient.
        assert!((1e20_f64 / 1e-300).is_infinite());
        assert_eq!(modulo(1e20, 1e-300), 6.999974332962256e-301);
        assert_eq!(modulo(1e300, 1e-300), 4.891554850853602e-301);
        assert_eq!(modulo(-1e20, 1e-300), 3.000025667037744e-301);
        for (x, period) in [
            (1e300, 1e-300),
            (f64::MAX, 3.0),
            (-f64::MAX, 3.0),
            (-1e-320, 3.0),
            (1e-320, 1e300),
            (-1e-320, 1e300),
        ] {
            let got = modulo(x, period);
            assert!(
                got.is_finite() && (0.0..period).contains(&got),
                "x={x} p={period} got={got}"
            );
        }
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(modulo(x, 3.0).is_nan());
        }
        for period in [0.0, -0.0, -3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(modulo(1.0, period).is_nan(), "period={period}");
        }
    }

    #[test]
    fn constant_folded_modulo_matches_runtime() {
        use crate::expr::compile;
        use crate::tape::{Bin, Bound, Op};
        let vars = ["x".to_string()];
        let theta = [2.5, -3.0];
        let eval = |c: &crate::expr::Compiled, x: f64| {
            let mut bound = Bound::new(c.fj.clone(), &[vec![x]], 1, theta.len()).unwrap();
            bound.eval(&theta);
            (0..bound.n_outputs())
                .map(|k| {
                    let mut out = vec![0.0; 1];
                    bound.output_into(k, &mut out);
                    out[0]
                })
                .collect::<Vec<_>>()
        };
        for (constant, x, period) in [
            (1e20, 1e20, 3.0),
            (-1e20, -1e20, 3.0),
            (-1e-300, -1e-300, 3.0),
            (1e20, 1e20, 1e-300),
        ] {
            let folded =
                compile(&format!("a + b*mod({constant:?}, {period:?})"), &vars, None).unwrap();
            let runtime = compile(&format!("a + b*mod(x, {period:?})"), &vars, None).unwrap();
            assert!(folded
                .f
                .ops
                .iter()
                .all(|op| !matches!(op, Op::Bin(Bin::Mod, _, _))));
            assert!(runtime
                .f
                .ops
                .iter()
                .any(|op| matches!(op, Op::Bin(Bin::Mod, _, _))));
            assert_eq!(
                eval(&folded, 0.0),
                eval(&runtime, x),
                "x={x} period={period}"
            );
        }
        let folded = compile("a + mod(1e999, 3)", &vars, None).unwrap();
        let runtime = compile("a + mod(x, 3)", &vars, None).unwrap();
        assert!(eval(&folded, 0.0)[0].is_nan());
        assert!(eval(&runtime, f64::INFINITY)[0].is_nan());
    }
}
