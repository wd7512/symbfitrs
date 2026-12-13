//! Sortedness crossover: slice-map ns/elem for libm vs branchless kernels
//! (sin Taylor-7, exp deg-12, pow via exp/log2) as argument order goes from
//! fully monotonic to fully shuffled, plus the cost of a cheap monotonicity
//! statistic (fraction of adjacent ascents/descents) usable at bind time.
//!
//! Disorder levels are built from one sorted base array per function:
//! block-shuffles keep within-block order and permute blocks, sawtooth is a
//! repeated ramp (periodic resets, like wrapped/repeated-phase arguments),
//! reversed is anti-sorted (what b*x gives when b < 0 and x ascends).

use std::hint::black_box;
use std::time::Instant;

// ---- kernels copied from src/trig.rs / src/fastmath.rs -----------------------

const INV_PIO2: f64 = 0.6366197723675814;
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const MAGIC: f64 = 6755399441055744.0;

const INV_LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const LN2: f64 = 0.6931471805599453;
const SQRT_2: f64 = 1.4142135623730951;
const TWO_OVER_LN2: f64 = 2.8853900817779268;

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
fn sin_poly<const K: usize>(r: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = 2 * i + 1;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        (if i % 2 == 0 { 1.0 } else { -1.0 }) / f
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

/// Branchless Taylor-7 sin: faithful copy of trig.rs `taylor_pair::<7, 8>.0`
/// (cos poly is computed and discarded by the caller, as in `sin_eval`).
#[inline(always)]
fn sin_kernel(x: f64) -> f64 {
    sin_kernel_pair::<7, 8>(x).0
}

#[inline(always)]
fn cos_poly<const K: usize>(r: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = 2 * i;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        (if i % 2 == 0 { 1.0 } else { -1.0 }) / f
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

#[inline(always)]
fn sin_kernel_pair<const KS: usize, const KC: usize>(x: f64) -> (f64, f64) {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    let (sr, cr) = (sin_poly::<KS>(r), cos_poly::<KC>(r));
    let ki = k as i64;
    let swap = ki & 1 != 0;
    let neg = ki & 2 != 0;
    let s = blend(swap, cr, sr);
    let c = blend(swap, -sr, cr);
    (blend(neg, -s, s), blend(neg, -c, c))
}

#[inline(always)]
fn exp_kernel<const K: usize>(x: f64) -> f64 {
    const fn coef(i: usize) -> f64 {
        let mut f = 1.0f64;
        let mut n = i;
        while n > 1 {
            f *= n as f64;
            n -= 1;
        }
        1.0 / f
    }
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let mut p = coef(K);
    let mut i = K;
    while i > 0 {
        i -= 1;
        p = coef(i).mul_add(1.0, p * r);
    }
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

#[inline(always)]
fn log2_kernel(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mant = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1023u64 << 52));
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
    exp_kernel::<12>(y * log2_kernel(x) * LN2)
}

// ---- disorder generators ------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn sorted_xs(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn block_shuffle(base: &[f64], block: usize, seed: u64) -> Vec<f64> {
    let nb = base.len() / block;
    let mut idx: Vec<usize> = (0..nb).collect();
    let mut rng = Rng(seed);
    for i in (1..nb).rev() {
        let j = rng.below(i + 1);
        idx.swap(i, j);
    }
    let mut out = Vec::with_capacity(base.len());
    for &b in &idx {
        out.extend_from_slice(&base[b * block..(b + 1) * block]);
    }
    out.extend_from_slice(&base[nb * block..]);
    out
}

fn full_shuffle(base: &[f64], seed: u64) -> Vec<f64> {
    let mut out = base.to_vec();
    let mut rng = Rng(seed);
    for i in (1..out.len()).rev() {
        let j = rng.below(i + 1);
        out.swap(i, j);
    }
    out
}

fn sawtooth(n: usize, lo: f64, hi: f64, period: usize) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * (i % period) as f64 / (period - 1) as f64)
        .collect()
}

fn levels(n: usize, lo: f64, hi: f64) -> Vec<(&'static str, Vec<f64>)> {
    let base = sorted_xs(n, lo, hi);
    let mut reversed = base.clone();
    reversed.reverse();
    let negated: Vec<f64> = base.iter().map(|x| -x).collect();
    let mut v: Vec<(&'static str, Vec<f64>)> = vec![
        ("sorted", base.clone()),
        ("negated(b<0)", negated),
        ("reversed", reversed),
        ("block1024", block_shuffle(&base, 1024, 0x5eed_0001)),
        ("block128", block_shuffle(&base, 128, 0x5eed_0002)),
        ("block16", block_shuffle(&base, 16, 0x5eed_0003)),
        ("block4", block_shuffle(&base, 4, 0x5eed_0004)),
        ("sawtooth64", sawtooth(n, lo, hi, 64)),
        ("shuffled", full_shuffle(&base, 0x5eed_0005)),
    ];
    v.retain(|(name, _)| *name != "negated(b<0)" || lo >= 0.0);
    v
}

// ---- bench harness (slice-map, best of 7x8, as in fastmath.rs) ----------------

#[inline(never)]
fn bench_map1(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    let mut out = vec![0.0f64; xs.len()];
    let kern = |out: &mut [f64]| {
        for (d, &s) in out.iter_mut().zip(xs.iter()) {
            *d = f(s);
        }
    };
    kern(&mut out);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            kern(&mut out);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64));
    }
    black_box(out[0]);
    best
}

#[inline(never)]
fn bench_map_pow<const LIBM: bool>(xs: &[f64], y: f64) -> f64 {
    let mut out = vec![0.0f64; xs.len()];
    let kern = |out: &mut [f64]| {
        for (d, &s) in out.iter_mut().zip(xs.iter()) {
            *d = if LIBM { s.powf(y) } else { pow_kernel(s, y) };
        }
    };
    kern(&mut out);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            kern(&mut out);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64));
    }
    black_box(out[0]);
    best
}

// ---- detection statistic -------------------------------------------------------

/// (ascents, descents) over adjacent pairs.
fn counts(xs: &[f64]) -> (u64, u64) {
    let mut a = 0u64;
    let mut d = 0u64;
    for w in xs.windows(2) {
        a += (w[1] > w[0]) as u64;
        d += (w[1] < w[0]) as u64;
    }
    (a, d)
}

fn mono_frac(xs: &[f64]) -> f64 {
    let (a, d) = counts(xs);
    let n = (xs.len() - 1) as f64;
    (a.max(d) as f64) / n
}

/// Sampled variant: at most `k` strided adjacent pairs.
fn mono_frac_sampled(xs: &[f64], k: usize) -> f64 {
    if xs.len() < 2 {
        return 1.0;
    }
    let stride = ((xs.len() - 1) / k).max(1);
    let (mut a, mut d, mut cnt) = (0u64, 0u64, 0u64);
    let mut i = 0usize;
    while i + 1 < xs.len() && cnt < k as u64 {
        a += (xs[i + 1] > xs[i]) as u64;
        d += (xs[i + 1] < xs[i]) as u64;
        cnt += 1;
        i += stride;
    }
    (a.max(d) as f64) / cnt.max(1) as f64
}

#[inline(never)]
fn bench_counts(xs: &[f64]) -> f64 {
    // ns/elem, best of 7x8 full scans
    black_box(counts(xs));
    let mut best = f64::INFINITY;
    let mut acc = 0u64;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            let (a, d) = counts(xs);
            acc = acc.wrapping_add(a.wrapping_mul(31).wrapping_add(d));
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64));
    }
    black_box(acc);
    best
}

#[inline(never)]
fn bench_sampled_call(xs: &[f64], k: usize) -> f64 {
    // ns per CALL, best of 7 rounds x 2000 calls
    black_box(mono_frac_sampled(xs, k));
    let mut best = f64::INFINITY;
    let mut acc = 0f64;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..2000 {
            acc += mono_frac_sampled(xs, k);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / 2000.0);
    }
    black_box(acc);
    best
}

fn main() {
    let n = 1usize << 18;
    let two_pi = std::f64::consts::TAU;

    // accuracy sanity of copied kernels
    let grid_sin = sorted_xs(200_001, -100.0, 100.0);
    let es = grid_sin
        .iter()
        .map(|&x| (sin_kernel(x) - x.sin()).abs())
        .fold(0.0, f64::max);
    let grid_exp = sorted_xs(200_001, -40.0, 40.0);
    let ee = grid_exp
        .iter()
        .map(|&x| {
            let r = x.exp();
            ((exp_kernel::<12>(x)) - r).abs() / r.abs()
        })
        .fold(0.0, f64::max);
    println!("kernel sanity: sinK7 max|err| vs libm on [-100,100] = {es:.2e}; exp12 max rel on [-40,40] = {ee:.2e}\n");

    println!("== sin slice-map ns/elem, args sorted base [0,4pi] (mono = max(ascent,descent) adjacent frac) ==");
    println!("{:<16} {:>7} {:>10} {:>10} {:>10}", "order", "mono", "libm", "kernT7", "best");
    let sin_levels = levels(n, 0.0, 2.0 * two_pi);
    for (name, xs) in &sin_levels {
        let libm = bench_map1(f64::sin, xs);
        let kern = bench_map1(sin_kernel, xs);
        println!(
            "{:<16} {:7.4} {:10.2} {:10.2} {:>10}  {}",
            name,
            mono_frac(xs),
            libm,
            kern,
            libm.min(kern),
            if libm <= kern { "libm" } else { "kernel" }
        );
    }

    println!("\n== exp slice-map ns/elem, args sorted base [-20,20] (negated==reversed for symmetric range, dropped) ==");
    println!("{:<16} {:>7} {:>10} {:>10} {:>10}", "order", "mono", "libm", "kern12", "best");
    let exp_levels = levels(n, -20.0, 20.0);
    for (name, xs) in &exp_levels {
        let libm = bench_map1(f64::exp, xs);
        let kern = bench_map1(|x: f64| exp_kernel::<12>(x), xs);
        println!(
            "{:<16} {:7.4} {:10.2} {:10.2} {:>10}  {}",
            name,
            mono_frac(xs),
            libm,
            kern,
            libm.min(kern),
            if libm <= kern { "libm" } else { "kernel" }
        );
    }

    println!("\n== pow slice-map ns/elem, x base [0.05,10] sorted, scalar exponent 1.7 (tape binary shape) ==");
    println!("{:<16} {:>7} {:>10} {:>10}", "order", "mono", "libm", "kern");
    let pow_base_levels = levels(n, 0.05, 10.0);
    for (name, xs) in &pow_base_levels {
        if !matches!(*name, "sorted" | "block16" | "block4" | "shuffled") {
            continue;
        }
        let libm = bench_map_pow::<true>(xs, 1.7);
        let kern = bench_map_pow::<false>(xs, 1.7);
        println!("{:<16} {:7.4} {:10.2} {:10.2}", name, mono_frac(xs), libm, kern);
    }

    println!("\n== detection cost ==");
    let sorted_sin = &sin_levels[0].1;
    let shuffled_sin = &sin_levels[sin_levels.len() - 1].1;
    for (label, xs) in [("sorted", sorted_sin), ("shuffled", shuffled_sin)] {
        let full = bench_counts(xs);
        println!(
            "full O(m) scan ({label}): {full:.3} ns/elem  => one pass over m={n} costs {:.0} ns",
            full * n as f64
        );
    }
    for k in [64usize, 256, 1024] {
        let per_call = bench_sampled_call(sorted_sin, k);
        let per_call_shuf = bench_sampled_call(shuffled_sin, k);
        println!(
            "sampled k={k:5} pairs: {per_call:.0} ns/call (sorted) {per_call_shuf:.0} ns/call (shuffled); est at m=5000: {:.3} ns/elem equiv",
            per_call / 5000.0
        );
    }
    // reference: cost of one single-op slice-map eval over the same m
    for (label, xs) in [("sorted", sorted_sin), ("shuffled", shuffled_sin)] {
        let l = bench_map1(f64::sin, xs);
        let kk = bench_map1(sin_kernel, xs);
        println!(
            "reference one sin map eval ({label}): libm {l:.2} ns/elem ({:.0} ns over m), kernel {kk:.2} ({:.0} ns)",
            l * n as f64,
            kk * n as f64
        );
    }
    println!("\nsampled mono estimates (k=256) per sin level:");
    for (name, xs) in &sin_levels {
        println!(
            "  {:<16} full={:.4} sampled256={:.4}",
            name,
            mono_frac(xs),
            mono_frac_sampled(xs, 256)
        );
    }
}
