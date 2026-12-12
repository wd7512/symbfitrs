//! Does the tape's same-buffer loop shape (split_at_mut + input() helper)
//! block auto-vectorisation of a branchless polynomial sine, vs disjoint slices?

use std::hint::black_box;
use std::time::Instant;

const INV_PIO2: f64 = 0.6366197723675814;
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const MAGIC: f64 = 6755399441055744.0;

#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}
#[inline(always)]
fn blend(cond: bool, a: f64, b: f64) -> f64 {
    let m = 0u64.wrapping_sub(cond as u64);
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}
#[inline(always)]
fn quad(k: f64, sr: f64, cr: f64) -> (f64, f64) {
    let ki = k as i64;
    let swap = ki & 1 != 0;
    let neg = ki & 2 != 0;
    let s = blend(swap, cr, sr);
    let c = blend(swap, -sr, cr);
    (blend(neg, -s, s), blend(neg, -c, c))
}
#[inline(always)]
fn sin_poly7(r: f64) -> f64 {
    let z = r * r;
    let mut p: f64 = -1.0 / 1307674368000.0;
    p = f64::mul_add(1.0 / 6227020800.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 39916800.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 362880.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 5040.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 120.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 6.0, 1.0, p * z);
    p = f64::mul_add(1.0, 1.0, p * z);
    r * p
}
#[inline(always)]
fn cos_poly8(r: f64) -> f64 {
    let z = r * r;
    let mut p: f64 = 1.0 / 20922789888000.0;
    p = f64::mul_add(-1.0 / 87178291200.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 479001600.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 3628800.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 40320.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 720.0, 1.0, p * z);
    p = f64::mul_add(1.0 / 24.0, 1.0, p * z);
    p = f64::mul_add(-1.0 / 2.0, 1.0, p * z);
    p = f64::mul_add(1.0, 1.0, p * z);
    p
}
#[inline(always)]
fn sin_bl(x: f64) -> f64 {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    quad(k, sin_poly7(r), cos_poly8(r)).0
}

// A: disjoint slices
#[inline(never)]
fn map_distinct(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sin_bl(s);
    }
}
// B: one buffer, split_at_mut(m): src in pre, dst in tail
#[inline(never)]
fn map_split(buf: &mut [f64], m: usize) {
    let (pre, tail) = buf.split_at_mut(m);
    for (d, &s) in tail.iter_mut().zip(pre.iter()) {
        *d = sin_bl(s);
    }
}
// C: tape.rs replica (unary + input + split_at_mut(out) + split_at_mut(w))
#[inline(always)]
fn input<'a>(
    pre: &'a [f64],
    post: &'a [f64],
    output_width: usize,
    (offset, width): (usize, usize),
) -> &'a [f64] {
    if offset < pre.len() {
        &pre[offset..offset + width]
    } else {
        let start = offset - pre.len() - output_width;
        &post[start..start + width]
    }
}
#[inline(always)]
fn unary_tape(buf: &mut [f64], out: usize, a: usize, w: usize, f: impl Fn(f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    for (d, &s) in dst.iter_mut().zip(input(pre, post, w, (a, w))) {
        *d = f(s);
    }
}
#[inline(never)]
fn map_tape(buf: &mut [f64], m: usize) {
    // src register at offset 0 (width m), dst at offset m
    unary_tape(buf, m, 0, m, sin_bl);
}
// D: disjoint slices but with explicit index loop + bounds (control)
#[inline(never)]
fn map_distinct_idx(xs: &[f64], out: &mut [f64]) {
    for i in 0..xs.len() {
        out[i] = sin_bl(xs[i]);
    }
}


// C2: tape replica WITH per-element fallback branch (libm calls in loop)
#[inline(never)]
fn map_tape_fallback(buf: &mut [f64], m: usize) {
    unary_tape(buf, m, 0, m, |x| {
        if !x.is_finite() || x.abs() > 1e6 {
            x.sin()
        } else {
            sin_bl(x)
        }
    });
}
// E: branchless kernel for all + fixup scan for |x|>1e6/non-finite
#[inline(never)]
fn map_tape_fixup(buf: &mut [f64], m: usize, idx: &mut Vec<usize>) {
    unary_tape(buf, m, 0, m, sin_bl);
    idx.clear();
    for i in 0..m {
        let x = buf[i];
        if !x.is_finite() || x.abs() > 1e6 {
            idx.push(i);
        }
    }
    for &i in idx.iter() {
        buf[m + i] = buf[i].sin();
    }
}

fn bench<F: FnMut()>(name: &str, mut f: F) {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9);
    }
    println!("{name:28} {:8.2} ns/elem", best / (8.0 * (1 << 18) as f64));
}

fn main() {
    let n = 1usize << 18;
    let mut s = 0x12345678u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let xs: Vec<f64> = (0..n).map(|i| 4.0 * std::f64::consts::PI * i as f64 / n as f64).collect();
    let _ = &mut next;
    let mut out = vec![0.0f64; n];
    bench("A distinct slices", || {
        map_distinct(&xs, &mut out);
        black_box(out[0]);
    });
    bench("D distinct indexed", || {
        map_distinct_idx(&xs, &mut out);
        black_box(out[0]);
    });
    let mut buf = vec![0.0f64; 2 * n];
    buf[..n].copy_from_slice(&xs);
    bench("B split_at_mut simple", || {
        map_split(&mut buf, n);
        black_box(buf[n]);
    });
    bench("C tape replica unary", || {
        map_tape(&mut buf, n);
        black_box(buf[n]);
    });
    bench("C2 tape + fallback call", || {
        map_tape_fallback(&mut buf, n);
        black_box(buf[n]);
    });
    let mut idx: Vec<usize> = Vec::new();
    bench("E branchless + fixup scan", || {
        map_tape_fixup(&mut buf, n, &mut idx);
        black_box(buf[n] + idx.len() as f64);
    });
    // correctness spot check
    map_tape(&mut buf, n);
    let mut maxe = 0.0f64;
    for i in 0..n {
        maxe = maxe.max((buf[n + i] - xs[i].sin()).abs());
    }
    println!("C max err vs sin: {maxe:.3e}");
}
