//! Grid-recurrence exploration: sin/cos and exp on an exactly equally spaced
//! sequence `a_i = a0 + i*d` (i.e. `b*x_i` for a linspace column `x_i`).
//!
//! sin/cos: complex rotation by the precomputed step `(sin d, cos d)`.
//! exp: geometric multiplication by `r = exp(d)`.
//! Variants: scalar serial recurrence; reseeded-block sequential (blocks are
//! independent scalar chains run one after another); block-parallel across
//! blocks in the two literal layouts (strided stores into row order, and a
//! step-major scratch buffer + transpose back to row order). Seeds via libm
//! or via the branchless Taylor pair copied from src/trig.rs. Timings are
//! tape-shaped slice maps (best of 7 rounds, ~200k elems/round), seeds and
//! step coefficients included in every timed call; scratch allocated outside.

use std::hint::black_box;
use std::time::Instant;

// ---- Taylor pair copied from src/trig.rs (via sortedness.rs) -----------------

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
fn taylor_pair<const KS: usize, const KC: usize>(x: f64) -> (f64, f64) {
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

// ---- rng ---------------------------------------------------------------------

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
    fn unit(&mut self) -> f64 {
        // [0,1)
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn sym(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
}

// ---- bench harness -----------------------------------------------------------

#[inline(never)]
fn bench<F: FnMut()>(mut f: F, reps: usize) -> f64 {
    // ns per call, best of 7 rounds x reps calls
    f();
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
    }
    best
}

fn reps_for(m: usize) -> usize {
    (200_000 / m).max(1)
}

// ---- sin/cos rotation kernels ------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Seed {
    Libm,
    Taylor,
}

#[inline(always)]
fn seed_pair(a: f64, mode: Seed) -> (f64, f64) {
    match mode {
        Seed::Libm => (a.sin(), a.cos()),
        Seed::Taylor => taylor_pair::<7, 8>(a),
    }
}

/// Scalar serial recurrence. a_i = a0 + i*d.
#[inline(never)]
fn sin_scalar(out: &mut [f64], a0: f64, d: f64) {
    let (mut s, mut c) = (a0.sin(), a0.cos());
    let (sd, cd) = (d.sin(), d.cos());
    for o in out.iter_mut() {
        *o = s;
        let ns = sd.mul_add(c, cd * s);
        let nc = cd.mul_add(c, -(sd * s));
        s = ns;
        c = nc;
    }
    black_box((s, c));
}

/// Scalar recurrence with amplitude renormalisation every `every` steps
/// (fixes |z| drift, not angle drift).
#[inline(never)]
fn sin_scalar_renorm(out: &mut [f64], a0: f64, d: f64, every: usize) {
    let (mut s, mut c) = (a0.sin(), a0.cos());
    let (sd, cd) = (d.sin(), d.cos());
    for chunk in out.chunks_mut(every) {
        for o in chunk.iter_mut() {
            *o = s;
            let ns = sd.mul_add(c, cd * s);
            let nc = cd.mul_add(c, -(sd * s));
            s = ns;
            c = nc;
        }
        let nrm = (s * s + c * c).sqrt();
        s /= nrm;
        c /= nrm;
    }
    black_box((s, c));
}

/// Reseeded blocks run sequentially: one scalar chain per block, in order.
/// Seeds at true angles a0 + (b*K)*d.
#[inline(never)]
fn sin_block_seq(out: &mut [f64], a0: f64, d: f64, k: usize, mode: Seed) {
    let (sd, cd) = (d.sin(), d.cos());
    for (bi, chunk) in out.chunks_mut(k).enumerate() {
        let (mut s, mut c) = seed_pair(a0 + (bi * k) as f64 * d, mode);
        for o in chunk.iter_mut() {
            *o = s;
            let ns = sd.mul_add(c, cd * s);
            let nc = cd.mul_add(c, -(sd * s));
            s = ns;
            c = nc;
        }
        black_box((s, c));
    }
}

fn sin_seeds(ss: &mut [f64], cc: &mut [f64], a0: f64, d: f64, k: usize, mode: Seed) {
    for b in 0..ss.len() {
        let (s, c) = seed_pair(a0 + (b * k) as f64 * d, mode);
        ss[b] = s;
        cc[b] = c;
    }
}

/// Block-parallel, literal strided form: recurrence state per block (lane =
/// block), step-major loop order, stores land at out[b*K + j] (stride K).
/// `out` must have length NB*K (padded); first m entries are the sequence.
#[inline(never)]
fn sin_block_direct(
    out: &mut [f64],
    ss: &mut [f64],
    cc: &mut [f64],
    a0: f64,
    d: f64,
    k: usize,
    mode: Seed,
) {
    let nb = ss.len();
    debug_assert_eq!(out.len(), nb * k);
    sin_seeds(ss, cc, a0, d, k, mode);
    let (sd, cd) = (d.sin(), d.cos());
    for j in 0..k.saturating_sub(1) {
        for b in 0..nb {
            out[b * k + j] = ss[b];
            let s = ss[b];
            let c = cc[b];
            ss[b] = sd.mul_add(c, cd * s);
            cc[b] = cd.mul_add(c, -(sd * s));
        }
    }
    if k > 0 {
        for b in 0..nb {
            out[b * k + (k - 1)] = ss[b];
        }
    }
    black_box(ss[0] + cc[0]);
}

fn transpose(out: &mut [f64], tmp: &[f64], nb: usize, k: usize) {
    // tmp[j*NB + b] -> out[b*K + j], tiled 32x32
    const T: usize = 32;
    let mut jb = 0;
    while jb < k {
        let je = (jb + T).min(k);
        let mut bb = 0;
        while bb < nb {
            let be = (bb + T).min(nb);
            for j in jb..je {
                let row = &tmp[j * nb..j * nb + be];
                for b in bb..be {
                    out[b * k + j] = row[b];
                }
            }
            bb = be;
        }
        jb = je;
    }
}

/// Block-parallel buffered form: step-major scratch `tmp[j*NB+b]` (contiguous
/// over blocks, vectorises), then tiled transpose into row-order `out`.
/// `out` and `tmp` must have length NB*K.
#[inline(never)]
fn sin_block_buffered(
    out: &mut [f64],
    tmp: &mut [f64],
    ss: &mut [f64],
    cc: &mut [f64],
    a0: f64,
    d: f64,
    k: usize,
    mode: Seed,
) {
    let nb = ss.len();
    debug_assert_eq!(out.len(), nb * k);
    debug_assert_eq!(tmp.len(), nb * k);
    sin_seeds(ss, cc, a0, d, k, mode);
    let (sd, cd) = (d.sin(), d.cos());
    for j in 0..k.saturating_sub(1) {
        let row = &mut tmp[j * nb..(j + 1) * nb];
        for b in 0..nb {
            row[b] = ss[b];
            let s = ss[b];
            let c = cc[b];
            ss[b] = sd.mul_add(c, cd * s);
            cc[b] = cd.mul_add(c, -(sd * s));
        }
    }
    if k > 0 {
        let row = &mut tmp[(k - 1) * nb..k * nb];
        for b in 0..nb {
            row[b] = ss[b];
        }
    }
    transpose(out, tmp, nb, k);
    black_box(ss[0] + cc[0]);
}

// ---- exp geometric kernels ---------------------------------------------------

/// Scalar geometric recurrence. args a_i = a0 + i*da, out_i = exp(a_i).
#[inline(never)]
fn exp_scalar(out: &mut [f64], a0: f64, da: f64) {
    let mut v = a0.exp();
    let r = da.exp();
    for o in out.iter_mut() {
        *o = v;
        v *= r;
    }
    black_box(v);
}

#[inline(never)]
fn exp_block_seq(out: &mut [f64], a0: f64, da: f64, k: usize) {
    let r = da.exp();
    for (bi, chunk) in out.chunks_mut(k).enumerate() {
        let mut v = (a0 + (bi * k) as f64 * da).exp();
        for o in chunk.iter_mut() {
            *o = v;
            v *= r;
        }
        black_box(v);
    }
}

fn exp_seeds(ss: &mut [f64], a0: f64, da: f64, k: usize) {
    for b in 0..ss.len() {
        ss[b] = (a0 + (b * k) as f64 * da).exp();
    }
}

#[inline(never)]
fn exp_block_direct(
    out: &mut [f64],
    ss: &mut [f64],
    a0: f64,
    da: f64,
    k: usize,
) {
    let nb = ss.len();
    debug_assert_eq!(out.len(), nb * k);
    exp_seeds(ss, a0, da, k);
    let r = da.exp();
    for j in 0..k.saturating_sub(1) {
        for b in 0..nb {
            out[b * k + j] = ss[b];
            ss[b] *= r;
        }
    }
    if k > 0 {
        for b in 0..nb {
            out[b * k + (k - 1)] = ss[b];
        }
    }
    black_box(ss[0]);
}

#[inline(never)]
fn exp_block_buffered(
    out: &mut [f64],
    tmp: &mut [f64],
    ss: &mut [f64],
    a0: f64,
    da: f64,
    k: usize,
) {
    let nb = ss.len();
    debug_assert_eq!(out.len(), nb * k);
    debug_assert_eq!(tmp.len(), nb * k);
    exp_seeds(ss, a0, da, k);
    let r = da.exp();
    for j in 0..k.saturating_sub(1) {
        let row = &mut tmp[j * nb..(j + 1) * nb];
        for b in 0..nb {
            row[b] = ss[b];
            ss[b] *= r;
        }
    }
    if k > 0 {
        let row = &mut tmp[(k - 1) * nb..k * nb];
        for b in 0..nb {
            row[b] = ss[b];
        }
    }
    transpose(out, tmp, nb, k);
    black_box(ss[0]);
}

// ---- error helpers -----------------------------------------------------------

fn sin_max_err(out: &[f64], a0: f64, d: f64) -> f64 {
    out.iter()
        .enumerate()
        .map(|(i, &o)| (o - (a0 + i as f64 * d).sin()).abs())
        .fold(0.0, f64::max)
}

fn sin_prefix_errs(out: &[f64], a0: f64, d: f64, checkpoints: &[usize]) -> Vec<f64> {
    let mut res = Vec::with_capacity(checkpoints.len());
    let mut mx = 0.0f64;
    let mut ci = 0usize;
    for (i, &o) in out.iter().enumerate() {
        mx = mx.max((o - (a0 + i as f64 * d).sin()).abs());
        if ci < checkpoints.len() && i + 1 == checkpoints[ci] {
            res.push(mx);
            ci += 1;
        }
    }
    res
}

fn exp_rel_err(out: &[f64], a0: f64, da: f64, upto: usize) -> f64 {
    out[..upto.min(out.len())]
        .iter()
        .enumerate()
        .map(|(i, &o)| {
            let r = (a0 + i as f64 * da).exp();
            if r == 0.0 || !r.is_finite() {
                0.0
            } else {
                ((o - r) / r).abs()
            }
        })
        .fold(0.0, f64::max)
}

fn exp_prefix_rel(out: &[f64], a0: f64, da: f64, checkpoints: &[usize]) -> Vec<f64> {
    let mut res = Vec::with_capacity(checkpoints.len());
    let mut mx = 0.0f64;
    let mut ci = 0usize;
    for (i, &o) in out.iter().enumerate() {
        let r = (a0 + i as f64 * da).exp();
        if r != 0.0 && r.is_finite() {
            mx = mx.max(((o - r) / r).abs());
        }
        if ci < checkpoints.len() && i + 1 == checkpoints[ci] {
            res.push(mx);
            ci += 1;
        }
    }
    res
}

// ---- nonuniform-grid helpers -------------------------------------------------

/// Block-reseeded scalar recurrence against arbitrary stored x: seeds are the
/// exact libm sin/cos at each block-start x, nominal step d = b*h_nom between.
fn sin_block_seq_true(out: &mut [f64], xs: &[f64], b: f64, d: f64, k: usize) {
    let (sd, cd) = (d.sin(), d.cos());
    for (bi, chunk) in out.chunks_mut(k).enumerate() {
        let a_seed = b * xs[bi * k];
        let (mut s, mut c) = (a_seed.sin(), a_seed.cos());
        for o in chunk.iter_mut() {
            *o = s;
            let ns = sd.mul_add(c, cd * s);
            let nc = cd.mul_add(c, -(sd * s));
            s = ns;
            c = nc;
        }
        black_box((s, c));
    }
}

fn err_vs_xs(out: &[f64], xs: &[f64], b: f64) -> f64 {
    out.iter()
        .zip(xs.iter())
        .map(|(&o, &x)| (o - (b * x).sin()).abs())
        .fold(0.0, f64::max)
}

fn scan_mismatches(xs: &[f64], tol_rel: f64) -> usize {
    if xs.len() < 2 {
        return 0;
    }
    let h = (xs[xs.len() - 1] - xs[0]) / (xs.len() - 1) as f64;
    let tol = tol_rel * h.abs();
    xs.windows(2)
        .filter(|w| (w[1] - w[0] - h).abs() > tol)
        .count()
}

// ---- main --------------------------------------------------------------------

fn main() {
    let a0 = 0.7f64; // b*x0
    let checkpoints = [100usize, 1_000, 5_000, 50_000];

    // Taylor sanity (copied kernel)
    {
        let mut mx = 0.0f64;
        for i in 0..200_001 {
            let x = -100.0 + 200.0 * i as f64 / 200_000.0;
            mx = mx.max((taylor_pair::<7, 8>(x).0 - x.sin()).abs());
            mx = mx.max((taylor_pair::<7, 8>(x).1 - x.cos()).abs());
        }
        println!("taylor_pair<7,8> copied-kernel sanity: max|s,c err| vs libm on [-100,100] = {mx:.3e}\n");
    }

    // ===== 1. sin scalar recurrence: error growth =====
    println!("== sin scalar recurrence: max abs err vs libm (prefix), a0={a0} ==");
    println!("{:<10} {:>10} {:>10} {:>10} {:>10}   {:>11} {:>11}", "dh", "n=100", "n=1k", "n=5k", "n=50k", "amp_drift/step", "angle_drift/step");
    for dh in [0.01f64, 0.1, 0.5, 1.0] {
        let dh = black_box(dh);
        let mut out = vec![0.0f64; 50_000];
        sin_scalar(&mut out, a0, dh);
        let errs = sin_prefix_errs(&out, a0, dh, &checkpoints);
        let (sd, cd) = (dh.sin(), dh.cos());
        let amp = cd * cd + sd * sd - 1.0;
        let mut ang = (sd.atan2(cd) - dh) % (2.0 * std::f64::consts::PI);
        if ang > std::f64::consts::PI {
            ang -= 2.0 * std::f64::consts::PI;
        }
        if ang < -std::f64::consts::PI {
            ang += 2.0 * std::f64::consts::PI;
        }
        println!(
            "{:<10.2} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e}   {:>11.3e} {:>11.3e}",
            dh, errs[0], errs[1], errs[2], errs[3], amp, ang
        );
    }
    println!("renormalised-every-256 variant (amp drift removed, angle drift remains):");
    for dh in [0.01f64, 0.1, 1.0] {
        let dh = black_box(dh);
        let mut out = vec![0.0f64; 50_000];
        sin_scalar_renorm(&mut out, a0, dh, 256);
        let errs = sin_prefix_errs(&out, a0, dh, &checkpoints);
        println!(
            "  dh={dh:<5} n=100 {:.3e}  n=1k {:.3e}  n=5k {:.3e}  n=50k {:.3e}",
            errs[0], errs[1], errs[2], errs[3]
        );
    }
    // reseed interval implied: scan scalar prefix for first n where err > 1e-12 at dh=0.1
    for dh in [0.01f64, 0.1, 1.0] {
        let dh = black_box(dh);
        let mut out = vec![0.0f64; 50_000];
        sin_scalar(&mut out, a0, dh);
        let first_over = (0..out.len()).find(|&i| {
            (out[i] - (a0 + i as f64 * dh).sin()).abs() > 1e-12
        });
        match first_over {
            Some(i) => println!("  scalar dh={dh}: first index with |err|>1e-12 at n={} (value {:.3e})",
                i + 1, (out[i] - (a0 + i as f64 * dh).sin()).abs()),
            None => println!("  scalar dh={dh}: never exceeds 1e-12 up to 50000"),
        }
    }
    println!();

    // ===== 2. sin block-parallel: error vs K =====
    println!("== sin block recurrence: max abs err, m=50000, seeds libm vs Taylor ==");
    println!("{:<8} {:>10} {:>12} {:>12}", "dh", "K", "libm seeds", "taylor seeds");
    for dh in [0.01f64, 0.1, 1.0] {
        let dh = black_box(dh);
        for k in [32usize, 64, 256, 1024] {
            let nb = 50_000usize.div_ceil(k);
            let mut out = vec![0.0f64; nb * k];
            let mut ss = vec![0.0f64; nb];
            let mut cc = vec![0.0f64; nb];
            let mut tmp = vec![0.0f64; nb * k];
            sin_block_buffered(&mut out, &mut tmp, &mut ss, &mut cc, a0, dh, k, Seed::Libm);
            let e_libm = sin_max_err(&out[..50_000], a0, dh);
            sin_block_buffered(&mut out, &mut tmp, &mut ss, &mut cc, a0, dh, k, Seed::Taylor);
            let e_tay = sin_max_err(&out[..50_000], a0, dh);
            println!("{:<8.2} {:>10} {:>12.3e} {:>12.3e}", dh, k, e_libm, e_tay);
        }
    }
    println!();

    // ===== 4 (error part). exp scalar: relative error growth =====
    println!("== exp scalar geometric: max rel err vs libm (prefix), a0=0 ==");
    println!("{:<10} {:>10} {:>10} {:>10} {:>10}   {:>14}", "da", "n=100", "n=1k", "n=5k", "n=50k", "log(r)-da /step");
    for da in [-0.01f64, 0.01, -0.1] {
        let da = black_box(da);
        let mut out = vec![0.0f64; 50_000];
        exp_scalar(&mut out, 0.0, da);
        let errs = exp_prefix_rel(&out, 0.0, da, &checkpoints);
        let r = da.exp();
        println!(
            "{:<10.2} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e}   {:>14.3e}",
            da, errs[0], errs[1], errs[2], errs[3], r.ln() - da
        );
    }
    println!("  (da=-0.1 prefix stops being meaningful once exp underflows at n~7450; rel err there is over normal values only)");
    // exp block errors
    println!("exp block (buffered) max rel err, m=50000, da=-0.01:");
    for k in [32usize, 64, 256, 1024] {
        let nb = 50_000usize.div_ceil(k);
        let mut out = vec![0.0f64; nb * k];
        let mut tmp = vec![0.0f64; nb * k];
        let mut ss = vec![0.0f64; nb];
        exp_block_buffered(&mut out, &mut tmp, &mut ss, 0.0, -0.01, k);
        println!("  K={k:<5} max rel {:.3e}", exp_rel_err(&out[..50_000], 0.0, -0.01, 50_000));
    }
    // exp overflow / underflow behaviour
    println!("exp overflow/underflow (scalar, a0=0):");
    for da in [-0.1f64, 0.1, -20.0, 20.0] {
        let da = black_box(da);
        let m = 10_000usize;
        let mut out = vec![0.0f64; m];
        exp_scalar(&mut out, 0.0, da);
        let refs: Vec<f64> = (0..m).map(|i| (i as f64 * da).exp()).collect();
        let first_out0 = out.iter().position(|&v| v == 0.0);
        let first_ref0 = refs.iter().position(|&v| v == 0.0);
        let first_outinf = out.iter().position(|&v| v.is_infinite());
        let first_refinf = refs.iter().position(|&v| v.is_infinite());
        let maxrel_normal = (0..m)
            .filter(|&i| refs[i] != 0.0 && refs[i].is_finite() && refs[i].abs() >= 2.2250738585072014e-308)
            .map(|i| ((out[i] - refs[i]) / refs[i]).abs())
            .fold(0.0, f64::max);
        let maxrel_sub = (0..m)
            .filter(|&i| refs[i] != 0.0 && refs[i].is_finite() && refs[i].abs() < 2.2250738585072014e-308)
            .map(|i| ((out[i] - refs[i]) / refs[i]).abs())
            .fold(0.0, f64::max);
        println!(
            "  da={da:<6} first0 out/ref {:?}/{:?}  firstInf out/ref {:?}/{:?}  maxrel(normal) {:.3e}  maxrel(subnormal ref) {:.3e}",
            first_out0, first_ref0, first_outinf, first_refinf, maxrel_normal, maxrel_sub
        );
    }
    println!();

    // ===== timings: sin =====
    println!("== sin timings ns/elem (tape-shaped maps; recurrence incl. coeff+seed per call) ==");
    println!("{:<28} {:>10} {:>10}", "kernel", "m=5000 dh=0.1", "m=50000 dh=0.01");
    for (m, dh) in [(5_000usize, 0.1f64), (50_000, 0.01)] {
        let dh = black_box(dh);
        let reps = reps_for(m);
        let args: Vec<f64> = (0..m).map(|i| a0 + i as f64 * dh).collect();
        let mut out = vec![0.0f64; m];
        let t = bench(|| {
            for (o, &a) in out.iter_mut().zip(args.iter()) {
                *o = a.sin();
            }
        }, reps);
        black_box(out[0]);
        println!("{:<28} {:>10.3}   (m={m}, libm map)", "libm sin map", t / m as f64);

        let mut out2 = vec![0.0f64; m];
        let t = bench(|| sin_scalar(&mut out2, a0, dh), reps);
        black_box(out2[0]);
        println!("{:<28} {:>10.3}   (m={m}, scalar recurrence)", "scalar recurrence", t / m as f64);

        let mut out3 = vec![0.0f64; m];
        let t = bench(|| sin_scalar_renorm(&mut out3, a0, dh, 256), reps);
        black_box(out3[0]);
        println!("{:<28} {:>10.3}   (m={m}, renorm256)", "scalar renorm/256", t / m as f64);
    }
    // dh sweep for libm vs scalar at m=5000 (libm cost depends on arg range)
    println!("-- dh sweep at m=5000: libm map vs scalar recurrence --");
    for dh in [0.01f64, 0.1, 1.0] {
        let dh = black_box(dh);
        let m = 5_000usize;
        let reps = reps_for(m);
        let args: Vec<f64> = (0..m).map(|i| a0 + i as f64 * dh).collect();
        let mut out = vec![0.0f64; m];
        let t_libm = bench(|| {
            for (o, &a) in out.iter_mut().zip(args.iter()) {
                *o = a.sin();
            }
        }, reps) / m as f64;
        black_box(out[0]);
        let mut out2 = vec![0.0f64; m];
        let t_sc = bench(|| sin_scalar(&mut out2, a0, dh), reps) / m as f64;
        black_box(out2[0]);
        println!("  dh={dh:<5} libm {t_libm:.3} ns/elem   scalar {t_sc:.3} ns/elem");
    }
    // block variants at dh=0.1
    println!("-- sin block variants, dh=0.1 --");
    println!("{:<40} {:>10} {:>10}", "kernel", "m=5000", "m=50000");
    for m in [5_000usize, 50_000] {
        let dh = black_box(0.1f64);
        let reps = reps_for(m);
        for (label, k, mode) in [
            ("block_seq libm K=64", 64usize, Seed::Libm),
            ("block_seq libm K=32", 32, Seed::Libm),
            ("block_direct libm K=64", 64, Seed::Libm),
            ("block_buffered libm K=64", 64, Seed::Libm),
            ("block_buffered libm K=32", 32, Seed::Libm),
            ("block_buffered libm K=256", 256, Seed::Libm),
            ("block_buffered taylor K=64", 64, Seed::Taylor),
            ("block_buffered taylor K=32", 32, Seed::Taylor),
        ] {
            let nb = m.div_ceil(k);
            let mut outp = vec![0.0f64; nb * k];
            let mut tmp = vec![0.0f64; nb * k];
            let mut ss = vec![0.0f64; nb];
            let mut cc = vec![0.0f64; nb];
            let mut out = vec![0.0f64; m];
            let t = match label {
                s if s.starts_with("block_seq") => bench(|| sin_block_seq(&mut out, a0, dh, k, mode), reps),
                s if s.starts_with("block_direct") => {
                    bench(|| sin_block_direct(&mut outp, &mut ss, &mut cc, a0, dh, k, mode), reps)
                }
                _ => bench(
                    || sin_block_buffered(&mut outp, &mut tmp, &mut ss, &mut cc, a0, dh, k, mode),
                    reps,
                ),
            };
            black_box(outp[0] + out[0]);
            println!("{:<40} {:>10.3}   (m={m})", label, t / m as f64);
        }
    }
    println!();

    // ===== timings: exp =====
    println!("== exp timings ns/elem ==");
    println!("{:<40} {:>10} {:>10}", "kernel", "m=5000 da=-0.1", "m=50000 da=-0.01");
    for (m, da) in [(5_000usize, -0.1f64), (50_000, -0.01)] {
        let da = black_box(da);
        let reps = reps_for(m);
        let args: Vec<f64> = (0..m).map(|i| i as f64 * da).collect();
        let mut out = vec![0.0f64; m];
        let t = bench(|| {
            for (o, &a) in out.iter_mut().zip(args.iter()) {
                *o = a.exp();
            }
        }, reps);
        black_box(out[0]);
        println!("{:<40} {:>10.3}   (m={m})", "libm exp map", t / m as f64);

        let mut out2 = vec![0.0f64; m];
        let t = bench(|| exp_scalar(&mut out2, 0.0, da), reps);
        black_box(out2[0]);
        println!("{:<40} {:>10.3}   (m={m})", "scalar geometric", t / m as f64);
    }
    for m in [5_000usize, 50_000] {
        let da = black_box(if m == 5_000 { -0.1 } else { -0.01 });
        let reps = reps_for(m);
        for (label, k) in [
            ("block_seq K=64", 64usize),
            ("block_direct K=64", 64),
            ("block_buffered K=64", 64),
            ("block_buffered K=32", 32),
            ("block_buffered K=256", 256),
        ] {
            let nb = m.div_ceil(k);
            let mut outp = vec![0.0f64; nb * k];
            let mut tmp = vec![0.0f64; nb * k];
            let mut ss = vec![0.0f64; nb];
            let mut out = vec![0.0f64; m];
            let t = match label {
                s if s.starts_with("block_seq") => bench(|| exp_block_seq(&mut out, 0.0, da, k), reps),
                s if s.starts_with("block_direct") => {
                    bench(|| exp_block_direct(&mut outp, &mut ss, 0.0, da, k), reps)
                }
                _ => bench(|| exp_block_buffered(&mut outp, &mut tmp, &mut ss, 0.0, da, k), reps),
            };
            black_box(outp[0] + out[0]);
            println!("{:<40} {:>10.3}   (m={m})", label, t / m as f64);
        }
    }
    println!();

    // ===== small-m sanity (panel m is mostly <=2000) =====
    println!("== small-m sanity, m=512: libm vs scalar vs block_buffered K=64 ==");
    {
        let m = 512usize;
        let reps = reps_for(m);
        let dh = black_box(0.1f64);
        let args: Vec<f64> = (0..m).map(|i| a0 + i as f64 * dh).collect();
        let mut out = vec![0.0f64; m];
        let t = bench(|| {
            for (o, &a) in out.iter_mut().zip(args.iter()) {
                *o = a.sin();
            }
        }, reps) / m as f64;
        black_box(out[0]);
        let mut out2 = vec![0.0f64; m];
        let t2 = bench(|| sin_scalar(&mut out2, a0, dh), reps) / m as f64;
        black_box(out2[0]);
        let k = 64usize;
        let nb = m.div_ceil(k);
        let mut outp = vec![0.0f64; nb * k];
        let mut tmp = vec![0.0f64; nb * k];
        let mut ss = vec![0.0f64; nb];
        let mut cc = vec![0.0f64; nb];
        let t3 = bench(|| sin_block_buffered(&mut outp, &mut tmp, &mut ss, &mut cc, a0, dh, k, Seed::Libm), reps) / m as f64;
        black_box(outp[0]);
        println!("  sin m=512: libm {t:.3}  scalar {t2:.3}  bufferedK64 {t3:.3} ns/elem");

        let da = black_box(-0.1f64);
        let eargs: Vec<f64> = (0..m).map(|i| i as f64 * da).collect();
        let mut eout = vec![0.0f64; m];
        let t = bench(|| {
            for (o, &a) in eout.iter_mut().zip(eargs.iter()) {
                *o = a.exp();
            }
        }, reps) / m as f64;
        black_box(eout[0]);
        let mut eout2 = vec![0.0f64; m];
        let t2 = bench(|| exp_scalar(&mut eout2, 0.0, da), reps) / m as f64;
        black_box(eout2[0]);
        let mut ess = vec![0.0f64; nb];
        let t3 = bench(|| exp_block_buffered(&mut outp, &mut tmp, &mut ess, 0.0, da, k), reps) / m as f64;
        black_box(outp[0]);
        println!("  exp m=512: libm {t:.3}  scalar {t2:.3}  bufferedK64 {t3:.3} ns/elem");
    }
    println!();

    // ===== 6. nonuniform fallback =====
    println!("== nonuniform spacing: scalar / block-reseed(K=64,K=8) sin error, n=5000, b=50, h=0.002 (dh=0.1) ==");
    println!("{:<34} {:>11} {:>11} {:>11} {:>13}", "case", "scalar", "K=64", "K=8", "b*maxdev_from_AP");
    {
        let n = 5_000usize;
        let b = 50.0f64;
        let h = 0.002f64;
        let mut cases: Vec<(String, Vec<f64>)> = Vec::new();
        cases.push(("exact AP i*h".to_string(), (0..n).map(|i| i as f64 * h).collect()));
        {
            let lo = 0.13f64;
            let step = 10.0 / (n - 1) as f64;
            cases.push((
                "fl linspace(0.13,10.13)".to_string(),
                (0..n).map(|i| lo + step * i as f64).collect(),
            ));
        }
        for sigma in [1e-12f64, 1e-9, 1e-6, 1e-3] {
            let mut rng = Rng(0x5eed_0001);
            let xs: Vec<f64> = (0..n)
                .map(|i| if i == 0 { 0.0 } else { i as f64 * h + rng.sym() * sigma * h })
                .collect();
            cases.push((format!("position jitter sigma_rel={sigma:.0e}"), xs));
        }
        for sigma in [1e-12f64, 1e-9, 1e-6, 1e-3] {
            let mut rng = Rng(0x5eed_0002);
            let mut xs = vec![0.0f64; n];
            for i in 1..n {
                xs[i] = xs[i - 1] + h * (1.0 + rng.sym() * sigma);
            }
            cases.push((format!("step jitter (cum.) sigma_rel={sigma:.0e}"), xs));
        }
        {
            let mut rng = Rng(0x5eed_0003);
            let mut xs: Vec<f64> = (0..n).map(|_| 10.0 * rng.unit()).collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cases.push(("sorted uniform [0,10]".to_string(), xs));
        }
        for (name, xs) in &cases {
            let h_nom = (xs[xs.len() - 1] - xs[0]) / (n - 1) as f64;
            let d = b * h_nom;
            let maxdev = xs
                .iter()
                .enumerate()
                .map(|(i, &x)| (x - xs[0] - i as f64 * h_nom).abs())
                .fold(0.0, f64::max);
            let mut out = vec![0.0f64; n];
            sin_scalar(&mut out, b * xs[0], d);
            let e_sc = err_vs_xs(&out, xs, b);
            sin_block_seq_true(&mut out, xs, b, d, 64);
            let e_64 = err_vs_xs(&out, xs, b);
            sin_block_seq_true(&mut out, xs, b, d, 8);
            let e_8 = err_vs_xs(&out, xs, b);
            println!(
                "{:<34} {:>11.3e} {:>11.3e} {:>11.3e} {:>13.3e}",
                name, e_sc, e_64, e_8, b * maxdev
            );
        }
    }
    println!();
    println!("analytic reseed budget, cumulative step-jitter model: phaseRMS(K)~dh*sigma*sqrt(K);");
    println!("Kmax for RMS phase err 1e-12 (seed fraction ~1/Kmax, floored at 100%):");
    for sigma in [1e-12f64, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0] {
        let mut line = format!("  sigma_rel={sigma:<7.0e}");
        for dh in [0.01f64, 0.1, 1.0] {
            let kmax = (1e-12 / (dh * sigma)).powi(2);
            let frac = if kmax >= 1.0 { 1.0 / kmax } else { 1.0 };
            line.push_str(&format!("  dh={dh}: Kmax={kmax:.3e} seedfrac={frac:.3e} |"));
        }
        println!("{line}");
    }
    println!("position-jitter model: err ~ dh*sigma_x regardless of K (reseeding cannot beat jitter at j>=1);");
    println!("  need sigma_x < 1e-12/dh  (dh=0.01 -> 1e-10, dh=0.1 -> 1e-11, dh=1 -> 1e-12, relative to h).");
    println!();

    // grid-detection scan cost + mismatch counts
    println!("== equal-spacing scan (endpoint h, count |diff-h| > tol*|h|) ==");
    {
        let n = 50_000usize;
        let lo = 0.13f64;
        let step = 10.0 / (n - 1) as f64;
        let xs_ls: Vec<f64> = (0..n).map(|i| lo + step * i as f64).collect();
        let mut rng = Rng(0x5eed_0004);
        let mut xs_su: Vec<f64> = (0..n).map(|_| 10.0 * rng.unit()).collect();
        xs_su.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for tol in [1e-12f64, 1e-9, 1e-6] {
            println!(
                "  tol_rel={tol:.0e}: mismatches linspace {}/{}  sorted-uniform {}/{}",
                scan_mismatches(&xs_ls, tol),
                n - 1,
                scan_mismatches(&xs_su, tol),
                n - 1
            );
        }
        let reps = reps_for(n);
        let mut acc = 0usize;
        let t = bench(|| {
            acc += scan_mismatches(&xs_ls, 1e-9);
        }, reps);
        black_box(acc);
        println!("  full scan cost: {:.3} ns/elem (one-off at bind; m=5000 -> {:.0} ns)", t / n as f64, t * 5_000.0 / n as f64);
    }
    println!("\ndone");
}
