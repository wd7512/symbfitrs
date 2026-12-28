//! Sine and cosine of a column in blocks the compiler vectorises, one pass giving both.
//! Within 1 ulp of std. The reduction and the polynomials are fdlibm's, under its notice:

// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

const BLOCK: usize = 8;
/// Adding and subtracting it rounds to an integer, which the low bits then hold.
const SHIFT: f64 = 6_755_399_441_055_744.0;
/// Beyond this, and for NaN, the reduction below loses digits, and std takes over.
const REDUCIBLE: f64 = 1e5;
/// pi / 2 in three parts; the first two are short enough that n times them is exact.
const PIO2: [f64; 3] = [
    1.570_796_326_734_125_6,
    6.077_100_506_303_966e-11,
    2.022_266_248_795_950_6e-21,
];

/// The sine and cosine of one value, `|x| <= REDUCIBLE`.
#[inline(always)]
fn kernel(x: f64) -> (f64, f64) {
    // x = n pi / 2 + y + lo
    let t = x * std::f64::consts::FRAC_2_PI + SHIFT;
    let n = t - SHIFT;
    let a = x - n * PIO2[0];
    let w = n * PIO2[1];
    let r = a - w;
    let tail = n * PIO2[2] - ((a - r) - w);
    let y = r - tail;
    let lo = (r - y) - tail;
    let z = y * y;
    let v = z * y;
    let p = 8.333_333_333_322_49e-3
        + z * (-1.984_126_982_985_795e-4
            + z * (2.755_731_370_707_006_8e-6
                + z * (-2.505_076_025_340_686_3e-8 + z * 1.589_690_995_211_55e-10)));
    let s = y - ((z * (0.5 * lo - v * p) - lo) - v * -1.666_666_666_666_663_2e-1);
    let q = z
        * (4.166_666_666_666_66e-2
            + z * (-1.388_888_888_887_411e-3
                + z * (2.480_158_728_947_673e-5
                    + z * (-2.755_731_435_139_066_3e-7
                        + z * (2.087_572_321_298_175e-9 + z * -1.135_964_755_778_819_5e-11)))));
    let half = 0.5 * z;
    let one = 1.0 - half;
    let c = one + (((1.0 - one) - half) + (z * q - y * lo));
    // The quarter turn n picks which is which, and the signs.
    let turns = t.to_bits();
    let swap = (turns & 1).wrapping_neg();
    let pick = |a: f64, b: f64, turns: u64| {
        f64::from_bits((a.to_bits() & !swap | b.to_bits() & swap) ^ ((turns & 2) << 62))
    };
    (pick(s, c, turns), pick(c, s, turns.wrapping_add(1)))
}

/// The sines and cosines of one block. Never inlined, so that the loop is vectorised once
/// and every caller gets the same numbers.
#[inline(never)]
fn block(x: &[f64; BLOCK], sin: &mut [f64; BLOCK], cos: &mut [f64; BLOCK]) {
    for i in 0..BLOCK {
        (sin[i], cos[i]) = kernel(x[i]);
    }
    // Values the kernel can't reduce are rare.
    let reducible = |v: f64| v.abs() <= REDUCIBLE;
    if !x.iter().fold(true, |all, &v| all & reducible(v)) {
        for (i, &v) in x.iter().enumerate() {
            if !reducible(v) {
                (sin[i], cos[i]) = (v.sin(), v.cos());
            }
        }
    }
}

/// Writes the sines of `x` to `sin` and the cosines to `cos`; an empty one is not wanted.
#[inline(never)]
pub(crate) fn sin_cos(x: &[f64], sin: &mut [f64], cos: &mut [f64]) {
    let (mut s, mut c) = ([0.0; BLOCK], [0.0; BLOCK]);
    for (i, chunk) in x.chunks(BLOCK).enumerate() {
        let mut of = [0.0; BLOCK];
        of[..chunk.len()].copy_from_slice(chunk);
        block(&of, &mut s, &mut c);
        for (to, from) in [(&mut *sin, &s), (&mut *cos, &c)] {
            if !to.is_empty() {
                let to = &mut to[i * BLOCK..];
                // A whole block is copied in place, not through a call to copy memory.
                match to.first_chunk_mut() {
                    Some(whole) => *whole = *from,
                    None => to.copy_from_slice(&from[..to.len()]),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(x: &[f64]) {
        let (mut s, mut c) = (x.to_vec(), x.to_vec());
        sin_cos(x, &mut s, &mut c);
        let (mut alone_s, mut alone_c) = (x.to_vec(), x.to_vec());
        sin_cos(x, &mut alone_s, &mut []);
        sin_cos(x, &mut [], &mut alone_c);
        for (got, alone, std) in [
            (&s, &alone_s, f64::sin as fn(f64) -> f64),
            (&c, &alone_c, f64::cos),
        ] {
            for ((&v, &got), &alone) in x.iter().zip(got).zip(alone) {
                let want = std(v);
                assert_eq!(got.to_bits(), alone.to_bits(), "paired or not: {v:e}");
                assert!(
                    got.to_bits().abs_diff(want.to_bits()) <= 1 || got.is_nan() && want.is_nan(),
                    "{v:e}: {got:e}, std {want:e}"
                );
            }
        }
    }

    #[test]
    fn within_an_ulp_of_std_at_every_multiple_of_half_pi() {
        let near: Vec<f64> = (-63_700..=63_700)
            .flat_map(|k| {
                let x = f64::from(k) * std::f64::consts::FRAC_PI_2;
                [-2_i64, -1, 0, 1, 2].map(|d| f64::from_bits(x.to_bits().wrapping_add_signed(d)))
            })
            .collect();
        check(&near);
    }

    #[test]
    fn within_an_ulp_of_std_for_special_huge_and_ordinary_values() {
        let mut x = vec![
            0.0, -0.0, 5e-324, -5e-324, 1e-300, 0.5, -2.0, REDUCIBLE, -REDUCIBLE,
        ];
        x.extend([
            REDUCIBLE + 1e-9,
            1e22,
            f64::MAX,
            f64::MIN,
            f64::INFINITY,
            f64::NAN,
        ]);
        x.extend((-200_000..200_000).map(|k| f64::from(k) * 0.499_999_7));
        check(&x);
    }
}
