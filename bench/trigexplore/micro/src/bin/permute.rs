//! Row-permutation probe: if a data column `x` is shuffled, permute ROWS at
//! bind time so the (single-variable) argument column is monotonic, evaluate
//! with libm (fast branch prediction / small-arg paths: sin 5.0 -> 1.7 ns/elem),
//! then un-permute the tape OUTPUT before any order-sensitive reduction, so
//! the floating-point summation order - and hence the loss - is bit-identical
//! to the unpermuted run.
//!
//! Measured per m in {512, 2000, 5000, 50000}:
//!   (1) libm map on shuffled args                     (baseline)
//!   (2) argsort cost (own pair sort) + inverse perm
//!   (3) gather  `out[i] = xs[perm[i]]`  and scatter/gather-back (inverse)
//!   (4) libm map on the permuted (monotonic) column
//!   (5) un-permute + sequential SSE in original order (1 pass, as in
//!       `Problem::residual`: r = f - y, sse += r*r, in row order)
//! Two regimes are timed for the shuffled baseline, because they differ:
//! (A) repeated-array: the SAME shuffled column every rep, cache-resident
//!     (L1 at m<=5000). The shuffled penalty is then small (~2.1-2.4 ns/elem
//!     for sin) - and the regime probe at the end (16384 unpredictable
//!     branches between reps) shows it stays small (2.12-2.28): intervening
//!     branches alone do NOT restore the penalty at small m.
//! (B) rotating-shuffle: K distinct shuffles cycled rep by rep; the working
//!     set exceeds L1, so the argument stream is re-fetched at random
//!     addresses (L2/TLB) every rep - shuffled sin ~4.1-5.4 ns/elem,
//!     comparable to the 262144-point numbers in TRIG_APPROX_EXPLORATION.md.
//! Read together: most of the small-m shuffled penalty is memory-hierarchy
//! (streaming random addresses through L1/L2/TLB), not branch prediction -
//! at m=50000 both regimes agree (4.4-5.3 shuffled vs 1.8 mono) because the
//! column no longer fits L1 either way. Production sits between A and B:
//! the same x is re-evaluated every iteration, but the LM algebra between
//! evals touches J/Phi (much larger than x at panel m) and evicts L1 lines.
//! Which bound is closer at m~1712 (Stringer) is NOT decided by this micro -
//! it needs an in-tape A/B on a Stringer-like case.
//!
//! Composites actually timed end-to-end:
//!   base1   = map_shuf + SSE
//!   bind1   = map_mono + scatter + SSE          (gather/argsort amortised away)
//!   geval1  = gather + map_mono + scatter + SSE (gather charged per eval)
//!   base2/bind2/geval2 = same with TWO transcendental ops on the same column
//!       (f(x) and f(a2*x+b2) summed into one residual; the scatter is paid
//!        once for both ops - the "fj tape with 2 trig ops" shape)
//! Scenarios computed from the primitives:
//!   cold / break-even: bind-time overhead (argsort + invert + 2 gathers for
//!       x and y) divided by the per-eval saving -> break-even #evals;
//!   Jacobian: a Jacobian eval un-permutes p columns, cost p*scatter, against
//!       2 trig maps saved (sin in f, cos in fj is the canonical pair).
//!
//! Bit-identity is CHECKED, not assumed (see `verify`): every tape op is
//! row-wise, so permuted execution reproduces each row's bits exactly under
//! the permuted index; scattering the output back and summing in the original
//! order therefore reproduces the original SSE bit for bit. Summing in
//! permuted order is also computed to show it is (usually) NOT bit-identical.

use std::hint::black_box;
use std::time::Instant;

// ---- rng / data ------------------------------------------------------------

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
    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
    }
}

fn sorted_xs(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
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

// ---- own argsort: sort (order-preserving key, index) pairs ------------------

#[inline(always)]
fn ord_key(x: f64) -> u64 {
    // Order-preserving map f64 -> u64 (sign-flip trick); total on all inputs.
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

/// perm p such that xs[p[0]] <= xs[p[1]] <= ... (ascending). Ties: ascending
/// original index (tuple order on the pair). Correctness of the scheme does
/// not depend on tie order (see verify), only speed.
fn argsort_own(xs: &[f64]) -> Vec<u32> {
    let mut v: Vec<(u64, u32)> = xs
        .iter()
        .enumerate()
        .map(|(i, &x)| (ord_key(x), i as u32))
        .collect();
    v.sort_unstable();
    v.into_iter().map(|(_, i)| i).collect()
}

fn invert_perm(p: &[u32]) -> Vec<u32> {
    let mut inv = vec![0u32; p.len()];
    for (i, &pi) in p.iter().enumerate() {
        inv[pi as usize] = i as u32;
    }
    inv
}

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

// ---- kernels (one pass each, tape-shaped) ------------------------------------

#[inline(never)]
fn checksum(v: &[f64]) -> f64 {
    v.iter().step_by(1024).sum()
}

#[inline(never)]
fn map1(out: &mut [f64], xs: &[f64], f: impl Fn(f64) -> f64) {
    for (d, &s) in out.iter_mut().zip(xs.iter()) {
        *d = f(s);
    }
}

#[inline(never)]
fn map2(
    o1: &mut [f64],
    o2: &mut [f64],
    xs: &[f64],
    f1: impl Fn(f64) -> f64,
    f2: impl Fn(f64) -> f64,
) {
    for ((a, b), &s) in o1.iter_mut().zip(o2.iter_mut()).zip(xs.iter()) {
        *a = f1(s);
        *b = f2(s);
    }
}

#[inline(never)]
fn add_into(out: &mut [f64], a: &[f64], b: &[f64]) {
    for ((d, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = x + y;
    }
}

#[inline(never)]
fn gather(out: &mut [f64], xs: &[f64], p: &[u32]) {
    for (d, &pi) in out.iter_mut().zip(p.iter()) {
        *d = xs[pi as usize];
    }
}

/// Un-permute by scattering through p: orig[p[i]] = vals[i].
#[inline(never)]
fn scatter_back(orig: &mut [f64], vals: &[f64], p: &[u32]) {
    for (i, &pi) in p.iter().enumerate() {
        orig[pi as usize] = vals[i];
    }
}

/// Un-permute by gathering through the inverse: orig[i] = vals[inv[i]].
#[inline(never)]
fn gather_back(orig: &mut [f64], vals: &[f64], inv: &[u32]) {
    for (d, &ii) in orig.iter_mut().zip(inv.iter()) {
        *d = vals[ii as usize];
    }
}

/// Sequential SSE in the given row order (same loop shape as
/// `Problem::residual`, src/problem.rs:168-172).
#[inline(never)]
fn sse_seq(vals: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (&v, &yy) in vals.iter().zip(y.iter()) {
        let r = v - yy;
        s += r * r;
    }
    s
}

// ---- bench harness: ns per invocation, best of 7 rounds -----------------------

#[inline(never)]
fn bench_ns<F: FnMut() -> f64>(mut f: F, reps: usize) -> f64 {
    black_box(f());
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for _ in 0..reps {
            acc += f();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / reps as f64);
        black_box(acc);
    }
    best
}

fn reps_for(m: usize, target_elems: usize) -> usize {
    (target_elems / m).clamp(4, 8192)
}

// ---- function bundles ----------------------------------------------------------

struct FuncSpec {
    name: &'static str,
    lo: f64,
    hi: f64,
    // 1-op and 2-op maps on the argument column x
    f1: fn(f64) -> f64,
    f2: fn(f64) -> f64,
    // correctness model: f(a*x+b) (+ second op for the 2-op check)
    a: f64,
    b: f64,
    a2: f64,
    b2: f64,
    y_lo: f64,
    y_hi: f64,
}

fn sin1(x: f64) -> f64 {
    x.sin()
}
fn sin2(x: f64) -> f64 {
    (1.7 * x + 0.3).sin()
}
fn exp1(x: f64) -> f64 {
    x.exp()
}
fn exp2(x: f64) -> f64 {
    (0.37 * x).exp()
}
fn erf1(x: f64) -> f64 {
    libm::erf(x)
}
fn erf2(x: f64) -> f64 {
    libm::erf(0.61 * x + 0.13)
}

const SPECS: [FuncSpec; 3] = [
    FuncSpec {
        name: "sin",
        lo: 0.0,
        hi: 4.0 * std::f64::consts::PI,
        f1: sin1,
        f2: sin2,
        a: 2.3,
        b: 0.7,
        a2: 3.1,
        b2: -0.4,
        y_lo: -1.0,
        y_hi: 1.0,
    },
    FuncSpec {
        name: "exp",
        lo: -20.0,
        hi: 20.0,
        f1: exp1,
        f2: exp2,
        a: 0.31,
        b: 0.2,
        a2: 0.19,
        b2: 0.05,
        y_lo: -1.0,
        y_hi: 10.0,
    },
    FuncSpec {
        name: "erf",
        lo: -4.0,
        hi: 4.0,
        f1: erf1,
        f2: erf2,
        a: 0.9,
        b: 0.1,
        a2: 0.53,
        b2: -0.07,
        y_lo: -1.0,
        y_hi: 1.0,
    },
];

// ---- bit-identity verification -------------------------------------------------

fn ulp_diff(a: f64, b: f64) -> i64 {
    if a == b {
        return 0;
    }
    // Both non-negative here (SSEs); use ordered transform diff.
    (ord_key(a) as i128 - ord_key(b) as i128) as i64
}

fn verify(m: usize, spec: &FuncSpec, xs_shuf: &[f64], perm: &[u32]) -> bool {
    let mut rng = Rng(0x9e37_79b9 ^ m as u64);
    let y: Vec<f64> = (0..m).map(|_| rng.f64_range(spec.y_lo, spec.y_hi)).collect();
    let w: Vec<f64> = (0..m).map(|i| 0.5 + (i % 7) as f64 * 0.13).collect();

    let g = |dst: &mut [f64], xs: &[f64], a: f64, b: f64, f: fn(f64) -> f64| {
        for (d, &x) in dst.iter_mut().zip(xs.iter()) {
            *d = f(a * x + b);
        }
    };
    let mut f_orig = vec![0.0; m];
    g(&mut f_orig, xs_shuf, spec.a, spec.b, spec.f1);
    let mut f2_orig = vec![0.0; m];
    g(&mut f2_orig, xs_shuf, spec.a2, spec.b2, spec.f2);

    // Permuted pathway: gather x and y (bind time), evaluate, scatter residual.
    let mut x_mono = vec![0.0; m];
    gather(&mut x_mono, xs_shuf, perm);
    let mut y_mono = vec![0.0; m];
    gather(&mut y_mono, &y, perm);
    let mut w_mono = vec![0.0; m];
    gather(&mut w_mono, &w, perm);

    let mut f_mono = vec![0.0; m];
    g(&mut f_mono, &x_mono, spec.a, spec.b, spec.f1);
    let mut f2_mono = vec![0.0; m];
    g(&mut f2_mono, &x_mono, spec.a2, spec.b2, spec.f2);

    // (i) elementwise bit identity under the permutation
    let elem_ok = (0..m).all(|i| f_mono[i].to_bits() == f_orig[perm[i] as usize].to_bits())
        && (0..m).all(|i| f2_mono[i].to_bits() == f2_orig[perm[i] as usize].to_bits());

    // (ii) 1-op unweighted SSE: scatter residual, sum in original order
    let r_mono: Vec<f64> = f_mono.iter().zip(&y_mono).map(|(&f, &yy)| f - yy).collect();
    let mut r_back = vec![0.0; m];
    scatter_back(&mut r_back, &r_mono, perm);
    let sse_orig: f64 = {
        let mut s = 0.0;
        for i in 0..m {
            let r = f_orig[i] - y[i];
            s += r * r;
        }
        s
    };
    let sse_back: f64 = {
        let mut s = 0.0;
        for &r in &r_back {
            s += r * r;
        }
        s
    };

    // (iii) weighted variant: w*(f-y) elementwise in permuted order, scatter, SSE
    let rw_mono: Vec<f64> = f_mono
        .iter()
        .zip(&y_mono)
        .zip(&w_mono)
        .map(|((&f, &yy), &ww)| ww * (f - yy))
        .collect();
    let mut rw_back = vec![0.0; m];
    scatter_back(&mut rw_back, &rw_mono, perm);
    let sse_w_orig: f64 = {
        let mut s = 0.0;
        for i in 0..m {
            let r = w[i] * (f_orig[i] - y[i]);
            s += r * r;
        }
        s
    };
    let sse_w_back: f64 = rw_back.iter().map(|r| r * r).fold(0.0, |s, q| s + q);

    // (iv) 2-op tape output (elementwise sum of two transcendentals)
    let mut sse2_orig = 0.0f64;
    for i in 0..m {
        let r = (f_orig[i] + f2_orig[i]) - y[i];
        sse2_orig += r * r;
    }
    let mut sse2_back = 0.0f64;
    {
        let mut tmp = vec![0.0; m];
        let summed: Vec<f64> = f_mono
            .iter()
            .zip(&f2_mono)
            .map(|(&u, &v)| u + v)
            .collect();
        scatter_back(&mut tmp, &summed, perm);
        for i in 0..m {
            let r = tmp[i] - y[i];
            sse2_back += r * r;
        }
    }

    // (v) what goes wrong WITHOUT the un-permute: SSE summed in permuted order
    let sse_perm_order: f64 = r_mono.iter().map(|r| r * r).fold(0.0, |s, q| s + q);

    let ok = elem_ok
        && sse_back.to_bits() == sse_orig.to_bits()
        && sse_w_back.to_bits() == sse_w_orig.to_bits()
        && sse2_back.to_bits() == sse2_orig.to_bits();
    println!(
        "  verify[{:>4} {}]: elem_bits={} sse1_bits={} sseW_bits={} sse2_bits={} | sse_perm_order ulp_diff_vs_orig={} ({})",
        m,
        spec.name,
        elem_ok,
        sse_back.to_bits() == sse_orig.to_bits(),
        sse_w_back.to_bits() == sse_w_orig.to_bits(),
        sse2_back.to_bits() == sse2_orig.to_bits(),
        ulp_diff(sse_perm_order, sse_orig),
        if sse_perm_order.to_bits() == sse_orig.to_bits() {
            "coincidentally equal"
        } else {
            "DIFFERS without un-permute"
        }
    );
    ok
}

// ---- main -----------------------------------------------------------------------

struct Res {
    base_map: f64,
    mono_map: f64,
    rot_map: f64,
    base1: f64,
    bind1: f64,
    geval1: f64,
    rot1: f64,
    base2: f64,
    bind2: f64,
    geval2: f64,
    rot2: f64,
}

/// Branch-predictor pollution: unpredictable data-dependent branches, like
/// the LM algebra (pivoting, comparisons, trial acceptance) that intervenes
/// between two residual evals of a real fit. Used to locate the production
/// regime between back-to-back repetition and rotating shuffles.
#[inline(never)]
fn pollute(seed: &[u8], rounds: usize) -> u64 {
    let mut s: u64 = 0;
    let mut k = 0usize;
    for _ in 0..rounds {
        let b = seed[k % seed.len()] as u64;
        if b & 1 == 0 {
            s = s.wrapping_add(b);
        } else {
            s ^= b << 3;
        }
        k += 1;
    }
    s
}

/// Time ONLY the map, with `pollute` between reps. Best of 7 rounds.
fn bench_map_interleaved(xs: &[f64], f: fn(f64) -> f64, seed: &[u8]) -> f64 {
    let m = xs.len();
    let mut out = vec![0.0f64; m];
    let reps = reps_for(m, 1_048_576).max(8);
    black_box(pollute(seed, 16384));
    map1(&mut out, xs, f);
    let mut best = f64::INFINITY;
    for _ in 0..7 {
        let mut tot = std::time::Duration::ZERO;
        let mut acc = 0u64;
        for _ in 0..reps {
            acc = acc.wrapping_add(pollute(seed, 16384));
            let t0 = Instant::now();
            map1(&mut out, xs, f);
            tot += t0.elapsed();
        }
        black_box(acc);
        black_box(checksum(&out));
        best = best.min(tot.as_secs_f64() * 1e9 / reps as f64 / m as f64);
    }
    best
}

fn main() {
    println!("permute: row-permutation probe (bind-time permute, un-permute before SSE)");
    println!("machine: Apple M5 Pro (sysctl), generic aarch64 release; benches best-of-7 rounds\n");

    let mut all_ok = true;
    for &m in &[512usize, 2000, 5000, 50000] {
        println!("===== m = {m} =====");
        // Data for the common perm primitives: sin range shuffled column.
        let sin_spec = &SPECS[0];
        let sin_base = sorted_xs(m, sin_spec.lo, sin_spec.hi);
        let sin_shuf = full_shuffle(&sin_base, 0x5eed_0005);
        let perm = argsort_own(&sin_shuf);
        let inv = invert_perm(&perm);
        // sanity: permuted column is sorted, inv is a real inverse
        let mut mono_check = vec![0.0; m];
        gather(&mut mono_check, &sin_shuf, &perm);
        assert!(mono_check.windows(2).all(|w| w[0] <= w[1]), "argsort wrong");
        assert!(
            (0..m).all(|i| inv[perm[i] as usize] as usize == i),
            "invert wrong"
        );

        let reps = reps_for(m, 1_048_576);
        let bufs = |n: usize| vec![0.0f64; n];

        // ---- primitives independent of the function ----
        let mut out_g = bufs(m);
        let mut out_s = bufs(m);
        let mut vals = bufs(m);
        gather(&mut vals, &sin_shuf, &perm); // sorted values for SSE bench
        let mut yv = bufs(m);
        {
            let mut rng = Rng(1234 + m as u64);
            for v in yv.iter_mut() {
                *v = rng.f64_range(-1.0, 1.0);
            }
        }
        let gather_ns = bench_ns(
            || {
                gather(&mut out_g, &sin_shuf, &perm);
                checksum(&out_g)
            },
            reps,
        ) / m as f64;
        let scatter_ns = bench_ns(
            || {
                scatter_back(&mut out_s, &vals, &perm);
                checksum(&out_s)
            },
            reps,
        ) / m as f64;
        let gatherback_ns = bench_ns(
            || {
                gather_back(&mut out_s, &vals, &inv);
                checksum(&out_s)
            },
            reps,
        ) / m as f64;
        // Anti-hoist: toggle one input bit per rep so LTO cannot LICM the
        // (pure, read-only) SSE loop out of the timed loop - an earlier
        // untoggled version measured 0.00 ns/elem, a compiler artifact.
        let sse_ns = bench_ns(
            || {
                vals[0] = f64::from_bits(vals[0].to_bits() ^ 1);
                sse_seq(&vals, &yv)
            },
            reps,
        ) / m as f64;

        // argsort: fresh allocation + pair sort per rep
        let sort_reps = reps_for(m, 2_097_152).max(8);
        let argsort_ns = bench_ns(
            || {
                let p = argsort_own(&sin_shuf);
                p[m / 2] as f64 + p[0] as f64
            },
            sort_reps,
        ) / m as f64;
        let invert_ns = bench_ns(
            || {
                let iv = invert_perm(&perm);
                iv[m / 2] as f64
            },
            sort_reps,
        ) / m as f64;
        // detection: sampled monotonicity, k=256 pairs, per CALL (bind-time)
        let detect_ns_call = bench_ns(|| mono_frac_sampled(&sin_shuf, 256), 20000);
        let detect_mono = mono_frac_sampled(&sin_shuf, 256);

        println!(
            "prim: gather={gather_ns:.2} scatter(perm)={scatter_ns:.2} gather_back(inv)={gatherback_ns:.2} \
             sse_seq={sse_ns:.2} argsort={argsort_ns:.2} invert={invert_ns:.2} ns/elem | \
             detect256={detect_ns_call:.0} ns/call ({:.3} ns/elem @m, mono_sampled={detect_mono:.3})",
            detect_ns_call / m as f64
        );

        // bind-time one-off overhead per elem: argsort + invert + gather x + gather y
        let bind_overhead = argsort_ns + invert_ns + 2.0 * gather_ns;

        for spec in &SPECS {
            let base = sorted_xs(m, spec.lo, spec.hi);
            let xs_shuf = full_shuffle(&base, 0x5eed_0005);
            let p = if spec.name == "sin" {
                perm.clone()
            } else {
                argsort_own(&xs_shuf)
            };
            all_ok &= verify(m, spec, &xs_shuf, &p);

            let xs_mono: Vec<f64> = {
                let mut v = bufs(m);
                gather(&mut v, &xs_shuf, &p);
                v
            };
            let mut y = bufs(m);
            {
                let mut rng = Rng(777 + m as u64);
                for v in y.iter_mut() {
                    *v = rng.f64_range(spec.y_lo, spec.y_hi);
                }
            }
            let (f1, f2) = (spec.f1, spec.f2);
            // Rotating-shuffle regime: K distinct shuffles cycled per rep, so
            // the predictor cannot learn one period-m branch pattern.
            let k_rot = if m <= 2000 { 64 } else { 32 };
            let shuffles: Vec<Vec<f64>> = (0..k_rot)
                .map(|k| full_shuffle(&base, 0x5eed_1000 + (k as u64) * 7919))
                .collect();

            let mut o1 = bufs(m);
            let mut o2 = bufs(m);
            let mut o_sum = bufs(m);
            let mut o_orig = bufs(m);
            let mut o_tmp = bufs(m);

            let base_map = bench_ns(
                || {
                    map1(&mut o1, &xs_shuf, f1);
                    checksum(&o1)
                },
                reps,
            ) / m as f64;
            let mono_map = bench_ns(
                || {
                    map1(&mut o1, &xs_mono, f1);
                    checksum(&o1)
                },
                reps,
            ) / m as f64;
            let mut ridx = 0usize;
            let rot_map = bench_ns(
                || {
                    let xs = &shuffles[ridx % shuffles.len()];
                    ridx += 1;
                    map1(&mut o1, xs, f1);
                    checksum(&o1)
                },
                reps,
            ) / m as f64;
            let mut ridx1 = 0usize;
            let rot1 = bench_ns(
                || {
                    let xs = &shuffles[ridx1 % shuffles.len()];
                    ridx1 += 1;
                    map1(&mut o1, xs, f1);
                    sse_seq(&o1, &y)
                },
                reps,
            ) / m as f64;

            let base1 = bench_ns(
                || {
                    map1(&mut o1, &xs_shuf, f1);
                    sse_seq(&o1, &y)
                },
                reps,
            ) / m as f64;
            let bind1 = bench_ns(
                || {
                    map1(&mut o1, &xs_mono, f1);
                    scatter_back(&mut o_orig, &o1, &p);
                    sse_seq(&o_orig, &y)
                },
                reps,
            ) / m as f64;
            let geval1 = bench_ns(
                || {
                    gather(&mut o_tmp, &xs_shuf, &p);
                    map1(&mut o1, &o_tmp, f1);
                    scatter_back(&mut o_orig, &o1, &p);
                    sse_seq(&o_orig, &y)
                },
                reps,
            ) / m as f64;

            let base2 = bench_ns(
                || {
                    map2(&mut o1, &mut o2, &xs_shuf, f1, f2);
                    add_into(&mut o_sum, &o1, &o2);
                    sse_seq(&o_sum, &y)
                },
                reps,
            ) / m as f64;
            let bind2 = bench_ns(
                || {
                    map2(&mut o1, &mut o2, &xs_mono, f1, f2);
                    add_into(&mut o_sum, &o1, &o2);
                    scatter_back(&mut o_orig, &o_sum, &p);
                    sse_seq(&o_orig, &y)
                },
                reps,
            ) / m as f64;
            let geval2 = bench_ns(
                || {
                    gather(&mut o_tmp, &xs_shuf, &p);
                    map2(&mut o1, &mut o2, &o_tmp, f1, f2);
                    add_into(&mut o_sum, &o1, &o2);
                    scatter_back(&mut o_orig, &o_sum, &p);
                    sse_seq(&o_orig, &y)
                },
                reps,
            ) / m as f64;

            let mut ridx2 = 0usize;
            let rot2 = bench_ns(
                || {
                    let xs = &shuffles[ridx2 % shuffles.len()];
                    ridx2 += 1;
                    map2(&mut o1, &mut o2, xs, f1, f2);
                    add_into(&mut o_sum, &o1, &o2);
                    sse_seq(&o_sum, &y)
                },
                reps,
            ) / m as f64;

            let r = Res {
                base_map,
                mono_map,
                rot_map,
                base1,
                bind1,
                geval1,
                rot1,
                base2,
                bind2,
                geval2,
                rot2,
            };
            println!(
                "{:>4} m={m:<6} map_shuf={:5.2} map_mono={:5.2} map_rot={:5.2} | 1op: base={:5.2} bind={:5.2} ({:.2}x) geval={:5.2} ({:.2}x) rotbase={:5.2} ({:.2}x) \
                 | 2op: base={:5.2} bind={:5.2} ({:.2}x) geval={:5.2} ({:.2}x) rotbase={:5.2} ({:.2}x) ns/elem",
                spec.name,
                r.base_map,
                r.mono_map,
                r.rot_map,
                r.base1,
                r.bind1,
                r.base1 / r.bind1,
                r.geval1,
                r.base1 / r.geval1,
                r.rot1,
                r.rot1 / r.bind1,
                r.base2,
                r.bind2,
                r.base2 / r.bind2,
                r.geval2,
                r.base2 / r.geval2,
                r.rot2,
                r.rot2 / r.bind2,
            );

            // --- scenario arithmetic from timed composites ---
            let be = |base: f64, per: f64| -> f64 {
                if base - per > 0.0 {
                    bind_overhead / (base - per)
                } else {
                    f64::INFINITY
                }
            };
            let at_n = |per: f64, n: f64| per + bind_overhead / n;
            println!(
                "     bind_overhead={bind_overhead:.2} ns/elem once (argsort {:.2}+invert {:.2}+2*gather {:.2}); \
                 break-even evals: 1op={:.1} 2op={:.1}; amortised speedup @N=10: 1op={:.2}x 2op={:.2}x; @N=100: 1op={:.2}x 2op={:.2}x; cold single eval: 1op={:.2}x 2op={:.2}x",
                argsort_ns,
                invert_ns,
                gather_ns,
                be(r.base1, r.bind1),
                be(r.base2, r.bind2),
                r.base1 / at_n(r.bind1, 10.0),
                r.base2 / at_n(r.bind2, 10.0),
                r.base1 / at_n(r.bind1, 100.0),
                r.base2 / at_n(r.bind2, 100.0),
                r.base1 / (r.bind1 + bind_overhead),
                r.base2 / (r.bind2 + bind_overhead),
            );
            let be_rot = |base: f64, per: f64| -> f64 {
                if base - per > 0.0 {
                    bind_overhead / (base - per)
                } else {
                    f64::INFINITY
                }
            };
            println!(
                "     rotating-regime break-even evals (bind overhead / (rotbase-bind)): 1op={:.1} 2op={:.1}; \
                 rotating jac trig-only speedup p=3: {:.2}x (vs repeated-array jac below)",
                be_rot(r.rot1, r.bind1),
                be_rot(r.rot2, r.bind2),
                (2.0 * r.rot_map) / (2.0 * r.mono_map + 3.0 * scatter_ns),
            );
            // Jacobian eval: 2 trig maps vs 2 trig maps + p un-permutes (no SSE in a jac eval)
            for pj in [2usize, 3, 5, 10] {
                let jac_base = 2.0 * r.base_map;
                let jac_bind = 2.0 * r.mono_map + pj as f64 * scatter_ns;
                let jac_geval = jac_bind + gather_ns;
                println!(
                    "     jac p={pj:<2}: trig-only base={jac_base:5.2} bind_perm={jac_bind:5.2} ({:.2}x) geval={jac_geval:5.2} ({:.2}x) ns/elem",
                    jac_base / jac_bind,
                    jac_base / jac_geval,
                );
            }
        }
        println!();
    }
    // ---- regime probe: same shuffled array, predictor polluted between reps ----
    println!("== regime probe (sin map, ns/elem): back-to-back vs polluted-between-reps ==");
    {
        let mut seed_rng = Rng(4242);
        let seed: Vec<u8> = (0..4096).map(|_| seed_rng.next_u64() as u8).collect();
        for &m in &[512usize, 2000, 5000, 50000] {
            let base = sorted_xs(m, 0.0, 4.0 * std::f64::consts::PI);
            let shuf = full_shuffle(&base, 0x5eed_0005);
            let mono = base.clone();
            let shuf_poll = bench_map_interleaved(&shuf, sin1, &seed);
            let mono_poll = bench_map_interleaved(&mono, sin1, &seed);
            println!(
                "  m={m:<6} shuffled+polluted={shuf_poll:5.2} mono+polluted={mono_poll:5.2} ns/elem \
                 (cf. back-to-back shuffled ~2.1-2.4 at m<=5000 (L1-resident), rotating ~4.1-5.4 (evicted); mono ~1.8-2.1)",
            );
        }
    }
    println!(
        "BIT-IDENTITY VERIFICATION: {}",
        if all_ok {
            "ALL PASS (element bits, SSE, weighted SSE, 2-op SSE identical after un-permute)"
        } else {
            "FAILURES PRESENT - see above"
        }
    );
    assert!(all_ok);
}
