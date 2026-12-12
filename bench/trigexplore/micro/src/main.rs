//! Micro-benchmarks + error survey for sine/cosine approximations. (v2)
//! Candidates: system libm, libm crate, Bhaskara I, Pade rationals, Taylor
//! polynomials (Horner / Estrin), fused sincos pairs, small-argument shortcuts.
//! Range reduction: Cody-Waite pi/2 split (glibc constants), magic-number
//! round-to-nearest. Bench forms: (a) scalar accumulation loop, (b) tape-shaped
//! slice maps (the form tape.rs `unary` uses), fused vs separate passes via
//! #[inline(never)] kernels, (c) sorted inputs (bench x-columns are linspace).

use std::f64::consts::{PI, TAU};
use std::hint::black_box;
use std::time::Instant;

// ---- range reduction -------------------------------------------------------

const INV_PIO2: f64 = 0.6366197723675814; // 2/pi
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const MAGIC: f64 = 6755399441055744.0; // 2^52 + 2^51

#[inline(always)]
fn nearest(y: f64) -> f64 {
    (y + MAGIC) - MAGIC
}

#[inline(always)]
fn reduce_pio2(x: f64) -> (f64, f64) {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO; // HI+LO == pi/2 to 4e-21 (decimal-verified); no lo2 term
    (k, r)
}

// Quadrant reconstruction, branchy (match) and branchless (bit blends).
// k mod 4: 0:(s,c) 1:(c,-s) 2:(-s,-c) 3:(-c,s)
#[inline(always)]
fn quad_branchy(k: f64, sr: f64, cr: f64) -> (f64, f64) {
    match k as i64 & 3 {
        0 => (sr, cr),
        1 => (cr, -sr),
        2 => (-sr, -cr),
        _ => (-cr, sr),
    }
}

#[inline(always)]
fn blend(cond: bool, a: f64, b: f64) -> f64 {
    // cond ? a : b, via bit masks (vectorizable, no branch)
    let m = 0u64.wrapping_sub(cond as u64);
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}

#[inline(always)]
fn quad_branchless(k: f64, sr: f64, cr: f64) -> (f64, f64) {
    let ki = k as i64;
    let swap = ki & 1 != 0;
    let neg = ki & 2 != 0;
    let s = blend(swap, cr, sr);
    let c = blend(swap, -sr, cr);
    (blend(neg, -s, s), blend(neg, -c, c))
}

// ---- Taylor polynomials on [-pi/4, pi/4] (Horner in z = r^2, mul_add)ning

#[inline(always)]
fn taylor_sin<const K: usize>(r: f64) -> f64 {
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

#[inline(always)]
fn taylor_cos<const K: usize>(r: f64) -> f64 {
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

// Estrin form for the full-precision pair (fixed: cos low group includes -z^3/720).
#[inline(always)]
fn estrin_sin7_cos8(r: f64) -> (f64, f64) {
    let z = r * r;
    let z2 = z * z;
    let z4 = z2 * z2;
    let s = r * (((1.0 - z / 6.0) + z2 * (1.0 / 120.0 - z / 5040.0))
        + z4 * ((1.0 / 362880.0 - z / 39916800.0)
            + z2 * (1.0 / 6227020800.0 - z / 1307674368000.0)));
    let c = (1.0 - z / 2.0 + z2 * (1.0 / 24.0 - z / 720.0))
        + z4 * ((1.0 / 40320.0 - z / 3628800.0)
            + z2 * (1.0 / 479001600.0 - z / 87178291200.0));
    (s, c)
}

// ---- Pade rationals on [-pi/4, pi/4] ---------------------------------------
// Coefficients computed exactly (rational arithmetic) from the Taylor series.

#[inline(always)]
fn pade_sin_32(r: f64) -> f64 {
    let z = r * r;
    let p = (((-5.3350970017636685e-05) * z + 0.005058922558922559) * z - 0.14606060606060606) * z + 1.0;
    let q = (0.00015993265993265992 * z + 0.020606060606060607) * z + 1.0;
    r * p / q
}
#[inline(always)]
fn pade_sin_43(r: f64) -> f64 {
    let z = r * r;
    let p = ((((3.7132553630384177e-07) * z - 7.684313822323735e-05) * z + 0.005602105354297501) * z
        - 0.14948350670805874)
        * z
        + 1.0;
    let q = ((4.818962119762729e-07 * z + 0.00013263201406548718) * z + 0.01718315995860792) * z + 1.0;
    r * p / q
}
#[inline(always)]
fn pade_cos_44(r: f64) -> f64 {
    let z = r * r;
    let p = ((((3.421843486182193e-06) * z - 0.0005871465444196315) * z + 0.03084243505437066) * z
        - 0.47786220648500444)
        * z
        + 1.0;
    let q = ((((6.237544679486808e-09) * z + 1.6668539453293901e-06) * z + 0.00024466514520177457) * z
        + 0.022137793514995566)
        * z
        + 1.0;
    p / q
}

// ---- composite candidates ---------------------------------------------------

#[inline(always)]
fn sincos_taylor<const KS: usize, const KC: usize>(x: f64) -> (f64, f64) {
    let (k, r) = reduce_pio2(x);
    quad_branchy(k, taylor_sin::<KS>(r), taylor_cos::<KC>(r))
}
#[inline(always)]
fn sincos_taylor_bl<const KS: usize, const KC: usize>(x: f64) -> (f64, f64) {
    let (k, r) = reduce_pio2(x);
    quad_branchless(k, taylor_sin::<KS>(r), taylor_cos::<KC>(r))
}
#[inline(always)]
fn sin_taylor7_branchy(x: f64) -> f64 {
    let (k, r) = reduce_pio2(x);
    match k as i64 & 3 {
        0 => taylor_sin::<7>(r),
        1 => taylor_cos::<8>(r),
        2 => -taylor_sin::<7>(r),
        _ => -taylor_cos::<8>(r),
    }
}
#[inline(always)]
fn sin_taylor7_branchless(x: f64) -> f64 {
    sincos_taylor_bl::<7, 8>(x).0
}
#[inline(always)]
fn cos_taylor8_branchy(x: f64) -> f64 {
    let (k, r) = reduce_pio2(x);
    match k as i64 & 3 {
        0 => taylor_cos::<8>(r),
        1 => -taylor_sin::<7>(r),
        2 => -taylor_cos::<8>(r),
        _ => taylor_sin::<7>(r),
    }
}
#[inline(always)]
fn sin_pade43_branchless(x: f64) -> f64 {
    let (k, r) = reduce_pio2(x);
    quad_branchless(k, pade_sin_43(r), taylor_cos::<8>(r)).0
}
#[inline(always)]
fn sincos_pade43_pair(x: f64) -> (f64, f64) {
    let (k, r) = reduce_pio2(x);
    quad_branchless(k, pade_sin_43(r), pade_cos_44(r))
}
#[inline(always)]
fn sincos_estrin_bl(x: f64) -> (f64, f64) {
    let (k, r) = reduce_pio2(x);
    let (s, c) = estrin_sin7_cos8(r);
    quad_branchless(k, s, c)
}

// Bhaskara I: reduce mod pi, formula on [0, pi/2] subset of [0, pi].
#[inline(always)]
fn bhaskara_sin(x: f64) -> f64 {
    let kp = nearest(x / PI);
    let mut t = x - kp * PI;
    let mut sign = 1.0f64;
    if (kp as i64 & 1) != 0 {
        sign = -1.0;
    }
    if t < 0.0 {
        t = -t;
        sign = -sign;
    }
    let u = t * (PI - t);
    sign * (16.0 * u) / (49.34802200544679 - 4.0 * u) // 5*pi^2
}

#[inline(always)]
fn hybrid_sin(x: f64, s: fn(f64) -> f64, c: fn(f64) -> f64) -> f64 {
    if x.abs() > 1e6 || !x.is_finite() {
        x.sin()
    } else {
        let (k, r) = reduce_pio2(x);
        quad_branchless(k, s(r), c(r)).0
    }
}

// ---- bench harness ----------------------------------------------------------

#[inline(never)]
fn bench_scalar(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for &x in xs {
        acc += f(x);
    }
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        let mut a = 0.0f64;
        for _ in 0..8 {
            for &x in xs {
                a += f(x);
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64);
        acc += a;
        best = best.min(dt);
    }
    black_box(acc);
    best
}

#[inline(never)]
fn bench_pair(f: impl Fn(f64) -> (f64, f64), xs: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for &x in xs {
        let (s, c) = f(x);
        acc += s + c;
    }
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        let mut a = 0.0f64;
        for _ in 0..8 {
            for &x in xs {
                let (s, c) = f(x);
                a += s + c;
            }
        }
        let dt = t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64);
        acc += a;
        best = best.min(dt);
    }
    black_box(acc);
    best
}

// Tape-shaped slice kernels: #[inline(never)] so separate passes cannot be
// merged/CSEd across kernels (mirrors distinct register slots in tape.rs).
#[inline(never)]
fn map_f64_sin(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = s.sin();
    }
}
#[inline(never)]
fn map_f64_cos(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = s.cos();
    }
}
#[inline(never)]
fn map_sin_taylor7_branchy(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sin_taylor7_branchy(s);
    }
}
#[inline(never)]
fn map_sin_taylor7_branchless(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sin_taylor7_branchless(s);
    }
}
#[inline(never)]
fn map_sin_pade43_bl(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sin_pade43_branchless(s);
    }
}
#[inline(never)]
fn map_sin_bhaskara(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = bhaskara_sin(s);
    }
}
#[inline(never)]
fn map_sincos_taylor6_fused(xs: &[f64], os: &mut [f64], oc: &mut [f64]) {
    for ((ds, dc), &s) in os.iter_mut().zip(oc.iter_mut()).zip(xs) {
        let (a, b) = sincos_taylor_bl::<6, 6>(s);
        *ds = a;
        *dc = b;
    }
}
#[inline(never)]
fn map_sin_taylor6(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sincos_taylor_bl::<6, 6>(s).0;
    }
}
#[inline(never)]
fn map_cos_taylor6(xs: &[f64], out: &mut [f64]) {
    for (d, &s) in out.iter_mut().zip(xs) {
        *d = sincos_taylor_bl::<6, 6>(s).1;
    }
}
#[inline(never)]
fn map_sincos_estrin_fused(xs: &[f64], os: &mut [f64], oc: &mut [f64]) {
    for ((ds, dc), &s) in os.iter_mut().zip(oc.iter_mut()).zip(xs) {
        let (a, b) = sincos_estrin_bl(s);
        *ds = a;
        *dc = b;
    }
}

fn bench_map(name: &str, kern: fn(&[f64], &mut [f64]), xs: &[f64]) -> f64 {
    let mut out = vec![0.0f64; xs.len()];
    kern(xs, &mut out);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            kern(xs, &mut out);
        }
        let dt = t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64);
        best = best.min(dt);
    }
    black_box(out[0] + out[out.len() / 2]);
    println!("  {name:34} {:8.2} ns/elem", best);
    best
}

fn bench_map_pair(name: &str, fused: fn(&[f64], &mut [f64], &mut [f64]), xs: &[f64]) -> f64 {
    let mut os = vec![0.0f64; xs.len()];
    let mut oc = vec![0.0f64; xs.len()];
    fused(xs, &mut os, &mut oc);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            fused(xs, &mut os, &mut oc);
        }
        let dt = t0.elapsed().as_secs_f64() * 1e9 / (8.0 * xs.len() as f64);
        best = best.min(dt);
    }
    black_box(os[0] + oc[0]);
    println!("  {name:34} {:8.2} ns/pair", best);
    best
}

fn bench_map_sep2(
    name: &str,
    ks: fn(&[f64], &mut [f64]),
    kc: fn(&[f64], &mut [f64]),
    xs: &[f64],
) -> f64 {
    let mut os = vec![0.0f64; xs.len()];
    let mut oc = vec![0.0f64; xs.len()];
    ks(xs, &mut os);
    kc(xs, &mut oc);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..8 {
            ks(xs, &mut os);
            kc(xs, &mut oc);
        }
        let dt = t0.elapsed().as_secs_f64() * 1e9 / (16.0 * xs.len() as f64);
        best = best.min(dt);
    }
    black_box(os[0] + oc[0]);
    println!("  {name:34} {:8.2} ns/pair", best);
    best
}

fn rng_xs(n: usize, lo: f64, hi: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(|_| lo + (hi - lo) * next()).collect()
}

fn sorted_xs(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
}

fn max_err(f: impl Fn(f64) -> f64, xs: &[f64]) -> f64 {
    xs.iter().map(|&x| (f(x) - x.sin()).abs()).fold(0.0f64, f64::max)
}

fn main() {
    let n = 1usize << 18;
    let ranges: [(f64, f64); 6] = [
        (0.0, 0.01),
        (0.0, PI / 4.0),
        (0.0, TAU),
        (0.0, 100.0),
        (0.0, 1e4),
        (0.0, 1e6),
    ];
    let sets: Vec<Vec<f64>> = ranges
        .iter()
        .enumerate()
        .map(|(i, &(lo, hi))| rng_xs(n, lo, hi, 0x9e3779b97f4a7c15 ^ (i as u64 + 1)))
        .collect();
    let err_sets: Vec<Vec<f64>> = ranges
        .iter()
        .enumerate()
        .map(|(i, &(lo, hi))| rng_xs(200_000, lo, hi, 12345 + i as u64))
        .collect();

    println!("== max |err| vs f64::sin ==");
    print!("candidate                 ");
    for &(lo, hi) in &ranges {
        print!("  [{lo},{hi}]");
    }
    println!();
    let sin_cands: Vec<(&str, Box<dyn Fn(f64) -> f64>)> = vec![
        ("libm-sin", Box::new(libm::sin)),
        ("bhaskara", Box::new(bhaskara_sin)),
        ("taylor5_h", Box::new(|x| hybrid_sin(x, taylor_sin::<5>, taylor_cos::<5>))),
        ("taylor6", Box::new(|x: f64| sin_taylor7_branchy(x) * 0.0 + sincos_taylor_bl::<6, 6>(x).0)),
        ("taylor7_h", Box::new(|x| hybrid_sin(x, taylor_sin::<7>, taylor_cos::<7>))),
        ("pade32_h", Box::new(|x| hybrid_sin(x, pade_sin_32, taylor_cos::<7>))),
        ("pade43_h", Box::new(|x| hybrid_sin(x, pade_sin_43, taylor_cos::<8>))),
        ("estrin7_h", Box::new(|x: f64| sincos_estrin_bl(x).0)),
    ];
    for (name, f) in &sin_cands {
        print!("{name:24}");
        for xs in &err_sets {
            print!("  {:10.3e}", max_err(f, xs));
        }
        println!();
    }
    println!("cos errs (taylor8 branchy, pade44 pair):");
    for (name, f) in [
        ("taylor8cos", cos_taylor8_branchy as fn(f64) -> f64),
        ("pade44cos", |x: f64| sincos_pade43_pair(x).1),
    ] {
        print!("{name:24}");
        for xs in &err_sets {
            let e = xs.iter().map(|&x| (f(x) - x.cos()).abs()).fold(0.0f64, f64::max);
            print!("  {:10.3e}", e);
        }
        println!();
    }

    println!("\n== scalar ns/elem (sin) ==");
    print!("candidate                 ");
    for &(lo, hi) in &ranges {
        print!("  [{lo},{hi}]");
    }
    println!();
    let timed: Vec<(&str, Box<dyn Fn(f64) -> f64>)> = vec![
        ("f64::sin", Box::new(f64::sin)),
        ("libm::sin", Box::new(libm::sin)),
        ("bhaskara", Box::new(bhaskara_sin)),
        ("taylor7_branchy", Box::new(sin_taylor7_branchy)),
        ("taylor7_branchless", Box::new(sin_taylor7_branchless)),
        ("taylor6_bl", Box::new(|x: f64| sincos_taylor_bl::<6, 6>(x).0)),
        ("pade43_branchless", Box::new(sin_pade43_branchless)),
        ("estrin_bl", Box::new(|x: f64| sincos_estrin_bl(x).0)),
    ];
    for (name, f) in &timed {
        print!("{name:24}");
        for xs in &sets {
            print!("  {:10.2}", bench_scalar(f, xs));
        }
        println!();
    }

    println!("\n== scalar ns/pair sin+cos (fused; compiler may CSE 'separate') ==");
    print!("candidate                 ");
    for &(lo, hi) in &ranges {
        print!("  [{lo},{hi}]");
    }
    println!();
    let pairs: Vec<(&str, Box<dyn Fn(f64) -> (f64, f64)>)> = vec![
        ("f64 separate", Box::new(|x: f64| (x.sin(), x.cos())) as Box<dyn Fn(f64) -> (f64, f64)>),
        ("taylor6 fused_bl", Box::new(|x: f64| sincos_taylor_bl::<6, 6>(x)) as Box<dyn Fn(f64) -> (f64, f64)>),
        ("taylor7+8 fused_bl", Box::new(|x: f64| sincos_taylor_bl::<7, 8>(x)) as Box<dyn Fn(f64) -> (f64, f64)>),
        ("pade43 pair bl", Box::new(sincos_pade43_pair) as Box<dyn Fn(f64) -> (f64, f64)>),
        ("estrin fused_bl", Box::new(sincos_estrin_bl) as Box<dyn Fn(f64) -> (f64, f64)>),
    ];
    for (name, f) in &pairs {
        print!("{name:24}");
        for xs in &sets {
            print!("  {:10.2}", bench_pair(f, xs));
        }
        println!();
    }

    // --- tape-shaped map benches on key ranges ---
    for (label, xs) in [
        ("random [0,2pi]", &sets[2]),
        ("random [0,100]", &sets[3]),
        ("random [0,1e4]", &sets[4]),
    ] {
        println!("\n== tape-shaped slice maps, {label} (ns/elem or /pair) ==");
        bench_map("f64 sin map", map_f64_sin, xs);
        bench_map("taylor7 sin branchy", map_sin_taylor7_branchy, xs);
        bench_map("taylor7 sin branchless", map_sin_taylor7_branchless, xs);
        bench_map("pade43 sin branchless", map_sin_pade43_bl, xs);
        bench_map("bhaskara sin", map_sin_bhaskara, xs);
        bench_map_pair("taylor6 sincos fused", map_sincos_taylor6_fused, xs);
        bench_map_sep2("taylor6 sin+cos separate", map_sin_taylor6, map_cos_taylor6, xs);
        bench_map_sep2("f64 sin+cos separate", map_f64_sin, map_f64_cos, xs);
        bench_map_pair("estrin sincos fused", map_sincos_estrin_fused, xs);
    }

    // --- sorted inputs (linspace x like the bench suites) ---
    for (label, hi) in [("sorted [0,4pi]", 4.0 * PI), ("sorted [0,100]", 100.0)] {
        let xs = sorted_xs(n, 0.0, hi);
        println!("\n== sorted inputs, {label} ==");
        bench_map("f64 sin map", map_f64_sin, &xs);
        bench_map("taylor7 sin branchy", map_sin_taylor7_branchy, &xs);
        bench_map("taylor7 sin branchless", map_sin_taylor7_branchless, &xs);
        bench_map_pair("taylor6 sincos fused", map_sincos_taylor6_fused, &xs);
        bench_map_sep2("f64 sin+cos separate", map_f64_sin, map_f64_cos, &xs);
    }

    // --- small-argument shortcuts ---
    println!("\n== small-arg shortcuts, scalar ==");
    let f_small: Box<dyn Fn(f64) -> f64> = Box::new(|x: f64| {
        if x.abs() < 0.01 {
            x
        } else {
            sin_taylor7_branchy(x)
        }
    });
    let f_small3: Box<dyn Fn(f64) -> f64> = Box::new(|x: f64| {
        if x.abs() < 0.03 {
            x - x * x * x / 6.0
        } else {
            sin_taylor7_branchy(x)
        }
    });
    println!(
        "sin=x if |x|<0.01:   [0,0.01]={:.2} [0,2pi]={:.2}",
        bench_scalar(&f_small, &sets[0]),
        bench_scalar(&f_small, &sets[2])
    );
    println!(
        "sin=x-x3/6 if <0.03: [0,0.01]={:.2} [0,2pi]={:.2}",
        bench_scalar(&f_small3, &sets[0]),
        bench_scalar(&f_small3, &sets[2])
    );
    println!(
        "f64::sin:            [0,0.01]={:.2} [0,2pi]={:.2}",
        bench_scalar(f64::sin, &sets[0]),
        bench_scalar(f64::sin, &sets[2])
    );
    let _ = TAU;
}
