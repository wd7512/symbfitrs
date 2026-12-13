//! Trigonometric evaluation policies for tape execution (exploration prototype).
//!
//! The default policy is the platform libm, bit-identical to the historical code.
//! Opt-in Cargo features swap in approximations (never combined in production use):
//! * `trig-approx`:   branchless Taylor sin/cos on a Cody-Waite pi/2 reduction,
//!   full precision (<= ~5 ulp), vectorises in the tape's slice loops.
//! * `trig-cheap`:    the same machinery truncated (sin/cos through degree 5 in
//!   z = r^2; residual model error ~1e-10). The pair is derivative-consistent:
//!   cos is exactly d(sin)/dr, so LM sees a consistent (residual, Jacobian) pair
//!   for the perturbed model.
//! * `trig-bhaskara`: Bhaskara I's rational sine with its exact derivative as
//!   the cosine (model error ~1.6e-3; coarse-phase only, needs an exact polish).
//!
//! Policies are branchless kernels with no per-element libm fallback (that
//! branch scalarises the tape loop). Accuracy is flat to |x| = 1e6; beyond
//! that the reduction garbage is finite but wrong — a production version pairs
//! the kernel with a fixup scan over |x| > 1e6 lanes (bucket 7 counts them).
//! Argument magnitudes are counted into 8 buckets (exploration diagnostics).

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};

const INV_PIO2: f64 = std::f64::consts::FRAC_2_PI;
// Excessive-precision digits kept: they document the Cody-Waite HI/LO split.
#[allow(clippy::excessive_precision)]
const PIO2_HI: f64 = 1.57079632673412561417e00;
// Excessive-precision digits kept: they document the Cody-Waite HI/LO split.
#[allow(clippy::excessive_precision)]
const PIO2_LO: f64 = 6.07710050650619224932e-11; // HI + LO == pi/2 to 4e-21
const MAGIC: f64 = 6755399441055744.0; // 2^52 + 2^51, round-to-nearest

pub(crate) const FALLBACK_ABS: f64 = 1e6;

static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[allow(dead_code)]
fn record(x: f64) {
    #[cfg(not(feature = "trig-stats"))]
    {
        let _ = x;
        return;
    }
    #[allow(unreachable_code)]
    let a = x.abs();
    let b = if !a.is_finite() || a > FALLBACK_ABS {
        7
    } else if a < 0.01 {
        0
    } else if a < PI / 4.0 {
        1
    } else if a < PI {
        2
    } else if a < 4.0 * PI {
        3
    } else if a < 100.0 {
        4
    } else if a < 1e4 {
        5
    } else {
        6
    };
    STATS[b].fetch_add(1, Ordering::Relaxed);
}

/// Bucket counts of evaluated arguments: [0,.01) [.01,pi/4) [pi/4,pi) [pi,4pi)
/// [4pi,100) [100,1e4) [1e4,1e6] (>1e6 or non-finite).
pub fn stats_snapshot() -> [u64; 8] {
    STATS.each_ref().map(|s| s.load(Ordering::Relaxed))
}

pub fn stats_reset() {
    for s in &STATS {
        s.store(0, Ordering::Relaxed);
    }
}

#[allow(dead_code)]
#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}

#[allow(dead_code)]
#[inline(always)]
fn blend(cond: bool, a: f64, b: f64) -> f64 {
    let m = 0u64.wrapping_sub(cond as u64);
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}

/// Quadrant reconstruction without branches: swap s/c on odd k, negate on k>=2.
#[allow(dead_code)]
#[inline(always)]
fn quad(k: f64, sr: f64, cr: f64) -> (f64, f64) {
    let ki = k as i64;
    let swap = ki & 1 != 0;
    let neg = ki & 2 != 0;
    let s = blend(swap, cr, sr);
    let c = blend(swap, -sr, cr);
    (blend(neg, -s, s), blend(neg, -c, c))
}

#[allow(dead_code)]
#[inline(always)]
fn sin_poly<const K: usize>(r: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = 2 * i + 1;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        (if i.is_multiple_of(2) { 1.0 } else { -1.0 }) / f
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

#[allow(dead_code)]
#[inline(always)]
fn cos_poly<const K: usize>(r: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = 2 * i;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        (if i.is_multiple_of(2) { 1.0 } else { -1.0 }) / f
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

#[allow(dead_code)]
#[inline(always)]
fn taylor_pair<const KS: usize, const KC: usize>(x: f64) -> (f64, f64) {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    quad(k, sin_poly::<KS>(r), cos_poly::<KC>(r))
}

/// Bhaskara I pair: sin from 16u(pi-u)/(5pi^2-4u(pi-u)) on the pi-reduced
/// argument, cos as its exact derivative (see module docs / exploration report).
#[allow(dead_code)]
#[inline(always)]
fn bhaskara_pair(x: f64) -> (f64, f64) {
    let kp = nearest(x / PI);
    let t = x - kp * PI;
    let sk = if (kp as i64 & 1) != 0 { -1.0 } else { 1.0 };
    let st = if t < 0.0 { -1.0 } else { 1.0 };
    let u = t.abs();
    let w = u * (PI - u);
    let d = 49.34802200544679 - 4.0 * w; // 5*pi^2 - 4w
    let b = 16.0 * w / d;
    let db = 16.0 * (PI - 2.0 * u) * 49.34802200544679 / (d * d);
    (sk * st * b, sk * db)
}

#[allow(dead_code)]
#[inline(always)]
fn pair(x: f64) -> (f64, f64) {
    record(x);
    // No per-element libm fallback branch: measured to scalarise the tape loop
    // (3.0 vs 1.5 ns/elem). Production design: branchless kernel plus a fixup
    // scan for |x| > FALLBACK_ABS lanes (validated in explore/trig-micro).
    // Non-finite x still propagates NaN through the arithmetic below.
    #[cfg(feature = "trig-bhaskara")]
    {
        bhaskara_pair(x)
    }
    #[cfg(all(feature = "trig-cheap", not(feature = "trig-bhaskara")))]
    {
        taylor_pair::<5, 5>(x)
    }
    #[cfg(all(
        feature = "trig-approx",
        not(feature = "trig-bhaskara"),
        not(feature = "trig-cheap")
    ))]
    {
        taylor_pair::<7, 8>(x)
    }
    #[cfg(not(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    )))]
    {
        (x.sin(), x.cos())
    }
}

/// Sine under the active policy (libm directly by default: no pair, no stats).
#[inline(always)]
pub(crate) fn sin_eval(x: f64) -> f64 {
    #[cfg(not(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    )))]
    {
        x.sin()
    }
    #[cfg(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    ))]
    {
        pair(x).0
    }
}

/// Fused sine+cosine pair under the active policy, for the decode-time
/// fused SinCos tape instruction (`fused-sincos` feature). Kernel policies
/// compute the Taylor/Bhaskara pair once instead of twice discarding half.
/// The libm policy uses `f64::sin_cos`: measured bit-identical to separate
/// `sin`/`cos` calls on this platform (0 mismatches over 8M random points
/// in [-1e6, 1e6] plus inf/NaN/-0/subnormal edges; see tape tests) — that
/// is a platform property, not a Rust guarantee, so other libms may differ
/// by <=1 ulp.
#[inline(always)]
pub(crate) fn sincos_eval(x: f64) -> (f64, f64) {
    #[cfg(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    ))]
    {
        pair(x)
    }
    #[cfg(not(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    )))]
    {
        record(x);
        x.sin_cos()
    }
}

/// Cosine under the active policy (libm directly by default).
#[inline(always)]
pub(crate) fn cos_eval(x: f64) -> f64 {
    #[cfg(not(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    )))]
    {
        x.cos()
    }
    #[cfg(any(
        feature = "trig-approx",
        feature = "trig-cheap",
        feature = "trig-bhaskara"
    ))]
    {
        pair(x).1
    }
}

/// Branchless full-precision Taylor kernels for the `order-policy`
/// tape fixup dispatcher (`tape::unary_selected`): always Taylor 7/8
/// (<= ~5 ulp to |x| = 1e6, see module docs), independent of the
/// compile-time `trig-*` policies above. Unused (`dead_code`) without
/// `order-policy`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn sin_kernel(x: f64) -> f64 {
    taylor_pair::<7, 8>(x).0
}

/// Cosine counterpart of [`sin_kernel`].
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn cos_kernel(x: f64) -> f64 {
    taylor_pair::<7, 8>(x).1
}

/// Whether the tape fixup scan must recompute sin/cos(x) with libm: |x| beyond
/// the kernel's validated range, or non-finite (NaN included: the `<=`
/// comparison is false for NaN, so the negation flags it).
// NaN-catching by design: `!(|x| <= FALLBACK_ABS)` must flag NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[allow(dead_code)]
#[inline]
pub(crate) fn trig_needs_fixup(x: f64) -> bool {
    !(x.abs() <= FALLBACK_ABS)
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
    fn bhaskara_pair_is_derivative_consistent() {
        for x in grid(-20.0, 20.0, 4001) {
            let h = 1e-6;
            let num = (bhaskara_pair(x + h).0 - bhaskara_pair(x - h).0) / (2.0 * h);
            let ana = bhaskara_pair(x).1;
            assert!((num - ana).abs() < 1e-5, "x={x} num={num} ana={ana}");
        }
    }

    #[test]
    fn taylor_pairs_are_derivative_consistent() {
        for x in grid(-20.0, 20.0, 4001) {
            let h = 1e-6;
            let num = (taylor_pair::<5, 5>(x + h).0 - taylor_pair::<5, 5>(x - h).0) / (2.0 * h);
            let ana = taylor_pair::<5, 5>(x).1;
            assert!((num - ana).abs() < 1e-7, "x={x} num={num} ana={ana}");
        }
    }

    #[test]
    fn accuracy_orders_match_the_survey() {
        let xs = grid(-1000.0, 1000.0, 200_001);
        let e_full = xs
            .iter()
            .map(|&x| (taylor_pair::<7, 8>(x).0 - x.sin()).abs())
            .fold(0.0, f64::max);
        assert!(e_full < 5e-15, "full {e_full}");
        let e_cheap = xs
            .iter()
            .map(|&x| (taylor_pair::<5, 5>(x).0 - x.sin()).abs())
            .fold(0.0, f64::max);
        assert!(e_cheap < 5e-10, "cheap {e_cheap}");
        let e_bh = xs
            .iter()
            .map(|&x| (bhaskara_pair(x).0 - x.sin()).abs())
            .fold(0.0, f64::max);
        assert!(e_bh > 1e-3 && e_bh < 3e-3, "bhaskara {e_bh}");
    }

    #[test]
    fn sincos_eval_matches_separate_evals() {
        // Under kernel policies sincos_eval is exactly the pair sin_eval/
        // cos_eval dispatch to; under libm it is sin_cos, bit-identical to
        // separate calls on this platform. Assert <=1e-12 abs so the test
        // also holds on a libm where sin_cos differs by an ulp.
        for x in grid(-1000.0, 1000.0, 20_001) {
            let (s, c) = sincos_eval(x);
            assert!(
                (s - sin_eval(x)).abs() <= 1e-12,
                "sin x={x} {s} vs {}",
                sin_eval(x)
            );
            assert!(
                (c - cos_eval(x)).abs() <= 1e-12,
                "cos x={x} {c} vs {}",
                cos_eval(x)
            );
        }
    }

    #[test]
    fn non_finite_and_zero_propagate() {
        assert_eq!(bhaskara_pair(0.0).0, 0.0);
        assert!((taylor_pair::<7, 8>(0.0).1 - 1.0).abs() < 1e-16);
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (s, c) = pair(x);
            assert!(s.is_nan() && c.is_nan(), "x={x} s={s} c={c}");
            let (bs, bc) = bhaskara_pair(x);
            assert!(bs.is_nan() && bc.is_nan(), "bhaskara x={x}");
        }
    }
}
