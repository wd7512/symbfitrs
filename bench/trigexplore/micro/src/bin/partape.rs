//! Intra-fit parallelism probe: row-parallel evaluation of one tape register.
//!
//! Question: gate timing runs one fit at a time per process
//! (`bench/gate/timing.py`), so splitting a single m-length register across
//! threads inside one fit is a lever orthogonal to every kernel explored in
//! rounds 1-3. Is the speedup real after spawn/sync costs, and where?
//!
//! Method: replicate the `src/tape.rs` tape shape (`input`/`unary`/`binary`
//! split_at_mut plumbing over one flat buffer `[src | src2 | dst]`, one
//! elementwise pass per op) and measure four ops:
//!   sin_libm  `f64::sin` (the production default),
//!   sin_kern  branchless Taylor pair (sin_poly7/cos_poly8, copied from
//!             fusion.rs == src/trig.rs trig-approx; the pair is computed
//!             and cos discarded, exactly like `trig::sin_eval`),
//!   exp_kern  degree-12 Cody-Waite exp (fusion.rs == src/fastmath.rs),
//!   mul       vector*vector binary pass (the (false,false) tape shape).
//! Arguments are sorted/monotonic like real fits (x columns monotonic =>
//! per-column arguments monotonic): sin on [0,4pi], exp on [-1.5,1],
//! mul on [0,10]x[1,2].
//!
//! Parallel forms, all element-wise with the SAME per-element code in every
//! chunk (hence bit-identical outputs by construction; verified below):
//!   spawn   std::thread::scope per evaluation, C-1 spawned threads + main
//!           thread computes the last chunk (C workers total, C chunks).
//!           Spawn+join paid on EVERY evaluation.
//!   pool    persistent workers (created once, per-worker mpsc channels +
//!           ack channel; raw slice pointers in jobs - bench-only unsafe,
//!           buffers provably alive until all acks arrive). Models a pool
//!           created once per FIT and reused for every evaluation. Note a
//!           production std-only pool borrowing caller buffers faces the
//!           same lifetime problem (scoped threads cannot outlive the call),
//!           so this measures the *overhead ceiling* of pooling, not a
//!           drop-in design.
//!   spin    busy-wait barrier pool (workers spin on an atomic generation,
//!           ack via atomic counter). Not a sane idle design - it burns
//!           cores between evaluations - but it bounds dispatch latency
//!           from below for ANY pool synchronisation, so it decides
//!           whether m=2000..5000 is reachable at all. Subset grid only.
//!   align64 spawn with chunk boundaries rounded up to 64-row multiples
//!           (fewer, larger chunks when m/C < 64) vs equal chunks.
//!
//! C in {2,4,8,15}, m in {128,512,2000,5000,50000,500000}.
//! Machine: Apple M5 Pro, 15 logical CPUs = 5 performance + 10 efficiency
//! (sysctl hw.perflevel0/1) - equal chunks beyond ~5 threads are
//! straggler-limited by E-cores; `available_parallelism` reports 15.
//! Each cell: calibrate reps to ~20 ms, then best of 3 rounds (min is the
//! defence against co-resident load on this shared 15-core box).
//!
//! Also measured: empty spawn/join and empty pool-wakeup overheads; the
//! serial residual-SSE reduction cost (what remains serial if reductions
//! stay in row order on the main thread); bit-identity of outputs and of
//! serial-order SSE, plus a deliberately chunk-partial SSE for contrast.

use std::hint::black_box;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Instant;

// ------------------------------------------------------------------ kernels

const INV_PIO2: f64 = 0.6366197723675814;
const PIO2_HI: f64 = 1.57079632673412561417e00;
const PIO2_LO: f64 = 6.07710050650619224932e-11;
const MAGIC: f64 = 6755399441055744.0;
const INV_LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;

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
fn sin_k(x: f64) -> f64 {
    let k = nearest(x * INV_PIO2);
    let r = (x - k * PIO2_HI) - k * PIO2_LO;
    quad(k, sin_poly7(r), cos_poly8(r)).0
}
#[inline(always)]
fn exp_k(x: f64) -> f64 {
    let k = nearest(x * INV_LOG2E).clamp(-1022.0, 1023.0);
    let r = (-k).mul_add(LN2_HI, x);
    let r = (-k).mul_add(LN2_LO, r);
    let mut p = 1.0 / 479001600.0;
    p = f64::mul_add(1.0 / 39916800.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 3628800.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 362880.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 40320.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 5040.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 720.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 120.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 24.0, 1.0, p * r);
    p = f64::mul_add(1.0 / 6.0, 1.0, p * r);
    p = f64::mul_add(0.5, 1.0, p * r);
    p = f64::mul_add(1.0, 1.0, p * r);
    p = f64::mul_add(1.0, 1.0, p * r);
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

// ------------------------------------------------------------- tape replicas
// input/unary/binary from src/tape.rs:149-205, restricted to width-m
// operands (the shape parallelised here). Buffer layout: [src|src2|dst].

#[inline(always)]
fn input<'a>(pre: &'a [f64], post: &'a [f64], width: usize, offset: usize) -> &'a [f64] {
    if offset < pre.len() {
        &pre[offset..offset + width]
    } else {
        let start = offset - pre.len() - width;
        &post[start..start + width]
    }
}

#[inline(always)]
fn unary_tape(buf: &mut [f64], out: usize, a: usize, w: usize, f: impl Fn(f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    for (d, &s) in dst.iter_mut().zip(input(pre, post, w, a)) {
        *d = f(s);
    }
}

#[inline(always)]
fn binary_tape(buf: &mut [f64], out: usize, a: usize, b: usize, w: usize, f: impl Fn(f64, f64) -> f64) {
    let (pre, tail) = buf.split_at_mut(out);
    let (dst, post) = tail.split_at_mut(w);
    let av = input(pre, post, w, a);
    let bv = input(pre, post, w, b);
    for ((d, &x), &y) in dst.iter_mut().zip(av).zip(bv) {
        *d = f(x, y);
    }
}

#[inline(always)]
fn unary_chunk<F: Fn(f64) -> f64>(src: &[f64], dst: &mut [f64], f: &F) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f(s);
    }
}
#[inline(always)]
fn binary_chunk<F: Fn(f64, f64) -> f64>(a: &[f64], b: &[f64], dst: &mut [f64], f: &F) {
    for ((d, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = f(x, y);
    }
}

// ------------------------------------------------------------------- chunks

fn bounds(m: usize, c: usize, align64: bool) -> Vec<(usize, usize)> {
    if c <= 1 || m == 0 {
        return vec![(0, m)];
    }
    if align64 {
        let target = (m.div_ceil(c).div_ceil(64)) * 64;
        let mut v = Vec::new();
        let mut lo = 0;
        while lo < m {
            let hi = (lo + target).min(m);
            v.push((lo, hi));
            lo = hi;
        }
        v
    } else {
        let base = m / c;
        let rem = m % c;
        let mut v = Vec::with_capacity(c);
        let mut lo = 0;
        for i in 0..c {
            let hi = lo + base + usize::from(i < rem);
            v.push((lo, hi));
            lo = hi;
        }
        v
    }
}

fn split_chunks_mut<'a>(s: &'a mut [f64], b: &[(usize, usize)]) -> Vec<&'a mut [f64]> {
    let mut out = Vec::with_capacity(b.len());
    let mut rest = s;
    for &(lo, hi) in b {
        debug_assert_eq!(lo + (hi - lo), hi);
        let (chunk, tail) = rest.split_at_mut(hi - lo);
        out.push(chunk);
        rest = tail;
    }
    out
}

fn checksum(buf: &[f64], m: usize) -> f64 {
    buf[2 * m] + buf[2 * m + m / 2] + buf[3 * m - 1]
}

// ---------------------------------------------------------------------- ops

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Op {
    SinLibm,
    SinKern,
    ExpKern,
    Mul,
}
impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::SinLibm => "sin_libm",
            Op::SinKern => "sin_kern",
            Op::ExpKern => "exp_kern",
            Op::Mul => "mul",
        }
    }
    fn id(self) -> u8 {
        match self {
            Op::SinLibm => 0,
            Op::SinKern => 1,
            Op::ExpKern => 2,
            Op::Mul => 3,
        }
    }
}

fn eval_serial(op: Op, buf: &mut [f64], m: usize) -> f64 {
    match op {
        Op::SinLibm => unary_tape(buf, 2 * m, 0, m, |x| x.sin()),
        Op::SinKern => unary_tape(buf, 2 * m, 0, m, |x| sin_k(x)),
        Op::ExpKern => unary_tape(buf, 2 * m, 0, m, |x| exp_k(x)),
        Op::Mul => binary_tape(buf, 2 * m, 0, m, m, |x, y| x * y),
    }
    checksum(buf, m)
}

fn unary_par_spawn<F: Fn(f64) -> f64 + Sync>(buf: &mut [f64], m: usize, b: &[(usize, usize)], f: &F) {
    let (pre, tail) = buf.split_at_mut(2 * m);
    let (dst, post) = tail.split_at_mut(m);
    let src = input(pre, post, m, 0);
    let src_chunks: Vec<&[f64]> = b.iter().map(|&(lo, hi)| &src[lo..hi]).collect();
    let dst_chunks = split_chunks_mut(dst, b);
    if dst_chunks.len() == 1 {
        unary_chunk(src_chunks[0], dst_chunks.into_iter().next().unwrap(), f);
        return;
    }
    std::thread::scope(|s| {
        let mut it = dst_chunks.into_iter().zip(src_chunks);
        let (last_dst, last_src) = it.next_back().unwrap();
        for (d, sc) in it {
            s.spawn(move || unary_chunk(sc, d, f));
        }
        unary_chunk(last_src, last_dst, f);
    });
}

fn binary_par_spawn<F: Fn(f64, f64) -> f64 + Sync>(
    buf: &mut [f64],
    m: usize,
    b: &[(usize, usize)],
    f: &F,
) {
    let (pre, tail) = buf.split_at_mut(2 * m);
    let (dst, post) = tail.split_at_mut(m);
    let av = input(pre, post, m, 0);
    let bv = input(pre, post, m, m);
    let a_chunks: Vec<&[f64]> = b.iter().map(|&(lo, hi)| &av[lo..hi]).collect();
    let b_chunks: Vec<&[f64]> = b.iter().map(|&(lo, hi)| &bv[lo..hi]).collect();
    let dst_chunks = split_chunks_mut(dst, b);
    if dst_chunks.len() == 1 {
        binary_chunk(a_chunks[0], b_chunks[0], dst_chunks.into_iter().next().unwrap(), f);
        return;
    }
    std::thread::scope(|s| {
        let mut it = dst_chunks.into_iter().zip(a_chunks).zip(b_chunks);
        let ((last_dst, last_a), last_b) = it.next_back().unwrap();
        for ((d, ac), bc) in it {
            s.spawn(move || binary_chunk(ac, bc, d, f));
        }
        binary_chunk(last_a, last_b, last_dst, f);
    });
}

fn eval_spawn(op: Op, buf: &mut [f64], m: usize, c: usize, align64: bool) -> f64 {
    let b = bounds(m, c, align64);
    if b.len() <= 1 {
        return eval_serial(op, buf, m);
    }
    match op {
        Op::SinLibm => {
            let f = |x: f64| x.sin();
            unary_par_spawn(buf, m, &b, &f);
        }
        Op::SinKern => {
            let f = |x: f64| sin_k(x);
            unary_par_spawn(buf, m, &b, &f);
        }
        Op::ExpKern => {
            let f = |x: f64| exp_k(x);
            unary_par_spawn(buf, m, &b, &f);
        }
        Op::Mul => {
            let f = |x: f64, y: f64| x * y;
            binary_par_spawn(buf, m, &b, &f);
        }
    }
    checksum(buf, m)
}

// ------------------------------------------------------------- persistent pool
// Bench-only: jobs carry raw base pointers; the submitting thread owns the
// buffer and does not touch it again until every ack has arrived, so the
// slices reconstructed in compute_job cannot alias live references.

struct Job {
    op: u8,
    a: usize,
    b: usize,
    d: usize,
    lo: usize,
    hi: usize,
}

fn compute_job(job: &Job) {
    let len = job.hi - job.lo;
    if len == 0 {
        return;
    }
    // SAFETY: see Pool comment; lo/hi are within the 3m buffer by construction.
    let a = unsafe { std::slice::from_raw_parts((job.a as *const f64).add(job.lo), len) };
    let bv = unsafe { std::slice::from_raw_parts((job.b as *const f64).add(job.lo), len) };
    let d = unsafe { std::slice::from_raw_parts_mut((job.d as *mut f64).add(job.lo), len) };
    match job.op {
        0 => {
            let f = |x: f64| x.sin();
            unary_chunk(a, d, &f);
        }
        1 => {
            let f = |x: f64| sin_k(x);
            unary_chunk(a, d, &f);
        }
        2 => {
            let f = |x: f64| exp_k(x);
            unary_chunk(a, d, &f);
        }
        _ => {
            let f = |x: f64, y: f64| x * y;
            binary_chunk(a, bv, d, &f);
        }
    }
}

struct Pool {
    txs: Vec<Sender<Job>>,
    ack_rx: Receiver<()>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    fn new(workers: usize) -> Self {
        let (ack_tx, ack_rx) = channel::<()>();
        let mut txs = Vec::with_capacity(workers);
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let (tx, rx) = channel::<Job>();
            let ack = ack_tx.clone();
            handles.push(std::thread::spawn(move || {
                while let Ok(job) = rx.recv() {
                    compute_job(&job);
                    let _ = ack.send(());
                }
            }));
            txs.push(tx);
        }
        drop(ack_tx);
        Self { txs, ack_rx, handles }
    }

    fn eval(&self, op: Op, buf: &mut [f64], m: usize, c: usize) -> f64 {
        let b = bounds(m, c, false);
        if b.len() <= 1 {
            return eval_serial(op, buf, m);
        }
        debug_assert!(b.len() - 1 <= self.txs.len());
        let base = buf.as_mut_ptr() as usize;
        let w = std::mem::size_of::<f64>();
        let mk = |lo: usize, hi: usize| Job {
            op: op.id(),
            a: base,
            b: base + m * w,
            d: base + 2 * m * w,
            lo,
            hi,
        };
        for (i, &(lo, hi)) in b.iter().take(b.len() - 1).enumerate() {
            self.txs[i].send(mk(lo, hi)).expect("pool worker alive");
        }
        let &(lo, hi) = b.last().unwrap();
        compute_job(&mk(lo, hi));
        for _ in 0..b.len() - 1 {
            self.ack_rx.recv().expect("pool ack");
        }
        checksum(buf, m)
    }

    fn eval_empty(&self, c: usize) -> f64 {
        // Wake c-1 workers with zero-length jobs; measures pure dispatch+ack.
        for tx in self.txs.iter().take(c - 1) {
            let _ = tx.send(Job { op: 3, a: 0, b: 0, d: 0, lo: 0, hi: 0 });
        }
        for _ in 0..c - 1 {
            let _ = self.ack_rx.recv();
        }
        0.0
    }

    fn shutdown(mut self) {
        self.txs.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ------------------------------------------------- busy-wait (spin) pool
// Lower bound on pool dispatch latency: workers spin on a generation
// counter instead of sleeping on a channel. Every worker acks every
// generation (done target = worker count), which keeps the plain
// job fields race-free: they are only rewritten after all acks arrive.

struct SpinShared {
    gen: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
    stop: std::sync::atomic::AtomicBool,
    op: std::sync::atomic::AtomicUsize,
    a: std::sync::atomic::AtomicUsize,
    b: std::sync::atomic::AtomicUsize,
    d: std::sync::atomic::AtomicUsize,
    n: std::sync::atomic::AtomicUsize,
    lo: [std::sync::atomic::AtomicUsize; 15],
    hi: [std::sync::atomic::AtomicUsize; 15],
}

struct SpinPool {
    sh: std::sync::Arc<SpinShared>,
    handles: Vec<JoinHandle<()>>,
    workers: usize,
}

impl SpinPool {
    fn new(workers: usize) -> Self {
        use std::sync::atomic::AtomicUsize;
        let sh = std::sync::Arc::new(SpinShared {
            gen: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: std::sync::atomic::AtomicBool::new(false),
            op: AtomicUsize::new(0),
            a: AtomicUsize::new(0),
            b: AtomicUsize::new(0),
            d: AtomicUsize::new(0),
            n: AtomicUsize::new(0),
            lo: std::array::from_fn(|_| AtomicUsize::new(0)),
            hi: std::array::from_fn(|_| AtomicUsize::new(0)),
        });
        let mut handles = Vec::with_capacity(workers);
        for idx in 0..workers {
            let sh = sh.clone();
            handles.push(std::thread::spawn(move || {
                use std::sync::atomic::Ordering::*;
                let mut seen = 0usize;
                loop {
                    if sh.stop.load(Relaxed) {
                        break;
                    }
                    let g = sh.gen.load(Acquire);
                    if g != seen {
                        seen = g;
                        let n = sh.n.load(Relaxed);
                        if idx + 1 < n {
                            let job = Job {
                                op: sh.op.load(Relaxed) as u8,
                                a: sh.a.load(Relaxed),
                                b: sh.b.load(Relaxed),
                                d: sh.d.load(Relaxed),
                                lo: sh.lo[idx].load(Relaxed),
                                hi: sh.hi[idx].load(Relaxed),
                            };
                            compute_job(&job);
                        }
                        sh.done.fetch_add(1, AcqRel);
                    } else {
                        std::hint::spin_loop();
                    }
                }
            }));
        }
        Self { sh, handles, workers }
    }

    fn dispatch(&self, op: Op, base: usize, m: usize, b: &[(usize, usize)]) {
        use std::sync::atomic::Ordering::*;
        let w = std::mem::size_of::<f64>();
        self.sh.a.store(base, Relaxed);
        self.sh.b.store(base + m * w, Relaxed);
        self.sh.d.store(base + 2 * m * w, Relaxed);
        self.sh.op.store(op.id() as usize, Relaxed);
        self.sh.n.store(b.len(), Relaxed);
        for (i, &(lo, hi)) in b.iter().enumerate() {
            self.sh.lo[i].store(lo, Relaxed);
            self.sh.hi[i].store(hi, Relaxed);
        }
        self.sh.done.store(0, Relaxed);
        self.sh.gen.fetch_add(1, AcqRel);
    }

    fn wait_ack(&self) {
        use std::sync::atomic::Ordering::Acquire;
        let mut spins = 0u64;
        while self.sh.done.load(Acquire) < self.workers {
            std::hint::spin_loop();
            spins += 1;
            if spins > 200_000 {
                std::thread::yield_now();
                spins = 0;
            }
        }
    }

    fn eval(&self, op: Op, buf: &mut [f64], m: usize, c: usize) -> f64 {
        let b = bounds(m, c, false);
        if b.len() <= 1 {
            return eval_serial(op, buf, m);
        }
        debug_assert!(b.len() - 1 <= self.workers);
        let base = buf.as_mut_ptr() as usize;
        self.dispatch(op, base, m, &b);
        let &(lo, hi) = b.last().unwrap();
        compute_job(&Job {
            op: op.id(),
            a: base,
            b: base + m * std::mem::size_of::<f64>(),
            d: base + 2 * m * std::mem::size_of::<f64>(),
            lo,
            hi,
        });
        self.wait_ack();
        checksum(buf, m)
    }

    fn eval_empty(&self, c: usize) -> f64 {
        let b = bounds(15 * 64, c, false);
        self.dispatch(Op::Mul, 0, 0, &b.iter().map(|&(lo, hi)| (lo.min(0), hi.min(0))).collect::<Vec<_>>());
        self.wait_ack();
        0.0
    }

    fn shutdown(mut self) {
        use std::sync::atomic::Ordering::*;
        self.sh.stop.store(true, Release);
        self.sh.gen.fetch_add(1, AcqRel);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn eval_method(method: &str, op: Op, buf: &mut [f64], m: usize, pool: &Pool) -> f64 {
    match method {
        "serial" => eval_serial(op, buf, m),
        "spawn8" => eval_spawn(op, buf, m, 8, false),
        "spawn_a64_8" => eval_spawn(op, buf, m, 8, true),
        "spawn15" => eval_spawn(op, buf, m, 15, false),
        "pool8" => pool.eval(op, buf, m, 8),
        _ => unreachable!(),
    }
}

// -------------------------------------------------------------------- inputs

fn make_buf(op: Op, m: usize) -> Vec<f64> {
    let den = if m > 1 { (m - 1) as f64 } else { 1.0 };
    let mut buf = vec![0.0f64; 3 * m];
    for i in 0..m {
        let t = i as f64 / den;
        buf[i] = match op {
            Op::SinLibm | Op::SinKern => t * 4.0 * std::f64::consts::PI,
            Op::ExpKern => -1.5 + 2.5 * t,
            Op::Mul => 10.0 * t,
        };
        if op == Op::Mul {
            buf[m + i] = 1.0 + t;
        }
    }
    buf
}

fn make_y(m: usize) -> Vec<f64> {
    (0..m)
        .map(|i| (i as f64 * 0.013).sin() * 0.3 + 0.2)
        .collect()
}

fn sse_serial(dst: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (&d, &t) in dst.iter().zip(y.iter()) {
        let r = d - t;
        s += r * r;
    }
    s
}

fn sse_partial(dst: &[f64], y: &[f64], b: &[(usize, usize)]) -> f64 {
    let mut s = 0.0f64;
    for &(lo, hi) in b {
        s += sse_serial(&dst[lo..hi], &y[lo..hi]);
    }
    s
}

// ------------------------------------------------------------------- harness

#[derive(Clone, Debug)]
struct Cell {
    mode: &'static str,
    op: Op,
    m: usize,
    c: usize,
    ns_per_elem: f64,
}

fn lookup<'a>(cells: &'a [Cell], mode: &str, op: Op, m: usize, c: usize) -> Option<&'a Cell> {
    cells.iter().find(|x| x.mode == mode && x.op == op && x.m == m && x.c == c)
}

/// Best-of-3 rounds; reps calibrated so one round takes >= ~20 ms.
/// Returns ns per call.
fn measure<F: FnMut() -> f64>(f: &mut F) -> f64 {
    let mut sink = 0.0f64;
    sink += f();
    sink += f();
    let mut reps = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += f();
        }
        let el = t0.elapsed().as_secs_f64();
        if el >= 0.020 || reps >= (1 << 22) {
            break;
        }
        reps *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..reps {
            sink += f();
        }
        best = best.min(t0.elapsed().as_secs_f64());
    }
    black_box(sink);
    best * 1e9 / reps as f64
}

const OPS: [Op; 4] = [Op::SinLibm, Op::SinKern, Op::ExpKern, Op::Mul];
const MS: [usize; 6] = [128, 512, 2000, 5000, 50000, 500000];
const CS: [usize; 4] = [2, 4, 8, 15];

fn main() {
    println!("partape: intra-fit row-parallel tape evaluation (spawn-per-eval vs persistent pool)");
    println!(
        "available_parallelism={:?}; sysctl: Apple M5 Pro, 15 logical = 5 perf + 10 eff cores",
        std::thread::available_parallelism()
    );
    println!("ops: sin_libm (f64::sin) | sin_kern (Taylor pair, src/trig-approx) | exp_kern (deg12) | mul (vec*vec)");
    println!("args sorted/monotonic (real-fit shape); C workers = C-1 spawned + main; best-of-3 x ~20ms rounds");
    println!();

    // ---- spawn/join and pool-wakeup overheads (empty work) -----------------
    println!("== dispatch overheads (no element work) ==");
    for &c in &CS {
        let mut f = || {
            std::thread::scope(|s| {
                for _ in 0..c - 1 {
                    s.spawn(|| {});
                }
            });
            0.0f64
        };
        let ns = measure(&mut f);
        println!(
            "spawn_empty   C={c:<2} spawned={:<2} {:>10.0} ns/eval  ({:.0} ns/spawn+join)",
            c - 1,
            ns,
            ns / (c - 1) as f64
        );
    }
    let pool = Pool::new(14);
    for &c in &CS {
        let mut f = || pool.eval_empty(c);
        let ns = measure(&mut f);
        println!(
            "pool_empty    C={c:<2} workers={:<2} {:>10.0} ns/eval  (wakeup+dispatch+ack, zero-length jobs)",
            c - 1,
            ns
        );
    }
    println!();

    let mut cells: Vec<Cell> = Vec::new();

    // ---- serial + spawn-per-eval grid --------------------------------------
    println!("== serial and spawn-per-eval (equal chunks): ns/elem, speedup vs serial ==");
    for op in OPS {
        for &m in &MS {
            let mut buf = make_buf(op, m);
            let mut f = || eval_serial(op, &mut buf, m);
            let serial_ns = measure(&mut f);
            let serial_ne = serial_ns / m as f64;
            cells.push(Cell { mode: "serial", op, m, c: 1, ns_per_elem: serial_ne });
            println!("{:<9} m={:<7} serial   {:>9.3} ns/elem  {:>12.0} ns/eval", op.name(), m, serial_ne, serial_ns);
            for &c in &CS {
                let mut f = || eval_spawn(op, &mut buf, m, c, false);
                let ns = measure(&mut f);
                let ne = ns / m as f64;
                cells.push(Cell { mode: "spawn", op, m, c, ns_per_elem: ne });
                println!(
                    "{:<9} m={:<7} spawn C={:<2} {:>9.3} ns/elem  speedup {:>6.2}x  {:>12.0} ns/eval",
                    op.name(),
                    m,
                    c,
                    ne,
                    serial_ns / ns,
                    ns
                );
            }
        }
    }
    println!();

    // ---- persistent pool grid ----------------------------------------------
    println!("== persistent pool (spawned once): ns/elem, speedup vs serial ==");
    for op in OPS {
        for &m in &MS {
            for &c in &CS {
                if m == 500_000 && c != 8 && c != 15 {
                    continue;
                }
                let mut buf = make_buf(op, m);
                let mut f = || pool.eval(op, &mut buf, m, c);
                let ns = measure(&mut f);
                let ne = ns / m as f64;
                cells.push(Cell { mode: "pool", op, m, c, ns_per_elem: ne });
                let serial_ne = lookup(&cells, "serial", op, m, 1).unwrap().ns_per_elem;
                println!(
                    "{:<9} m={:<7} pool  C={:<2} {:>9.3} ns/elem  speedup {:>6.2}x  {:>12.0} ns/eval",
                    op.name(),
                    m,
                    c,
                    ne,
                    serial_ne / ne,
                    ns
                );
            }
        }
    }
    println!();

    // ---- busy-wait spin pool (dispatch lower bound; subset grid) -------------
    println!("== spin pool (busy-wait workers, 7 spawned): dispatch lower bound for any pool ==");
    {
        let spin = SpinPool::new(7);
        for &c in &[2usize, 4, 8] {
            let mut f = || spin.eval_empty(c);
            let ns = measure(&mut f);
            println!("spin_empty    C={c:<2} {:>10.0} ns/eval  (all 7 workers wake+ack)", ns);
        }
        for op in [Op::SinLibm, Op::ExpKern, Op::Mul] {
            for &m in &[512usize, 2000, 5000, 50000] {
                let mut buf = make_buf(op, m);
                for &c in &[2usize, 4, 8] {
                    let mut f = || spin.eval(op, &mut buf, m, c);
                    let ns = measure(&mut f);
                    let ne = ns / m as f64;
                    cells.push(Cell { mode: "spinpool", op, m, c, ns_per_elem: ne });
                    let serial_ne = lookup(&cells, "serial", op, m, 1).unwrap().ns_per_elem;
                    println!(
                        "{:<9} m={:<7} spin  C={:<2} {:>9.3} ns/elem  speedup {:>6.2}x  {:>12.0} ns/eval",
                        op.name(),
                        m,
                        c,
                        ne,
                        serial_ne / ne,
                        ns
                    );
                }
            }
        }
        // bit-identity spot check for the spin pool itself
        for op in OPS {
            let m = 2000usize;
            let mut buf = make_buf(op, m);
            let _ = eval_serial(op, &mut buf, m);
            let ref_dst = buf[2 * m..3 * m].to_vec();
            buf[2 * m..3 * m].fill(f64::NAN);
            let _ = spin.eval(op, &mut buf, m, 8);
            let mism = buf[2 * m..3 * m]
                .iter()
                .zip(ref_dst.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("bitcheck {:<9} m=2000 spinpool8 out_mismatch={}", op.name(), mism);
        }
        spin.shutdown();
    }
    println!();

    // ---- 64-row-aligned chunks vs equal (spawn form) ------------------------
    println!("== chunk alignment (spawn): 64-row-aligned vs equal (ratio <1 means aligned faster) ==");
    for op in [Op::SinLibm, Op::ExpKern, Op::Mul] {
        for &m in &[2000usize, 5000, 50000, 500000] {
            let mut buf = make_buf(op, m);
            for &c in &[4usize, 8, 15] {
                let mut f = || eval_spawn(op, &mut buf, m, c, true);
                let ns = measure(&mut f);
                let ne = ns / m as f64;
                cells.push(Cell { mode: "spawn-a64", op, m, c, ns_per_elem: ne });
                let eq = lookup(&cells, "spawn", op, m, c).unwrap().ns_per_elem;
                let nchunks = bounds(m, c, true).len();
                println!(
                    "{:<9} m={:<7} C={:<2} aligned-chunks={:<2} {:>9.3} ns/elem  vs equal {:>9.3}  ratio {:.3}",
                    op.name(),
                    m,
                    c,
                    nchunks,
                    ne,
                    eq,
                    ne / eq
                );
            }
        }
    }
    println!();

    // ---- bit identity: outputs and serial-order SSE --------------------------
    println!("== bit identity vs serial (parallel eval + serial row-order SSE; chunk-partial SSE contrast) ==");
    let mut all_out = true;
    let mut all_sse = true;
    let mut partial_mismatch = 0usize;
    let mut partial_total = 0usize;
    for op in OPS {
        for &m in &[128usize, 2000, 50000] {
            let y = make_y(m);
            let mut buf = make_buf(op, m);
            let _ = eval_serial(op, &mut buf, m);
            let ref_dst = buf[2 * m..3 * m].to_vec();
            let ref_sse = sse_serial(&ref_dst, &y);
            let part = sse_partial(&ref_dst, &y, &bounds(m, 8, false));
            partial_total += 1;
            if part.to_bits() != ref_sse.to_bits() {
                partial_mismatch += 1;
            }
            for method in ["serial", "spawn8", "spawn_a64_8", "pool8", "spawn15"] {
                buf[2 * m..3 * m].fill(f64::NAN);
                let _ = eval_method(method, op, &mut buf, m, &pool);
                let dst = &buf[2 * m..3 * m];
                let mism = dst
                    .iter()
                    .zip(ref_dst.iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let sse = sse_serial(dst, &y);
                let sse_ok = sse.to_bits() == ref_sse.to_bits();
                all_out &= mism == 0;
                all_sse &= sse_ok;
                println!(
                    "bitcheck {:<9} m={:<6} {:<12} out_mismatch={} sse_serial_match={}",
                    op.name(),
                    m,
                    method,
                    mism,
                    sse_ok
                );
            }
        }
    }
    println!(
        "SUMMARY bitcheck: outputs {} identical; serial-order SSE {} identical; chunk-partial SSE differs from serial in {partial_mismatch}/{partial_total} (op,m) cases",
        if all_out { "ALL" } else { "NOT ALL" },
        if all_sse { "ALL" } else { "NOT ALL" }
    );
    println!();

    // ---- serial SSE reduction cost (stays serial if row-order bits required) -
    println!("== serial SSE reduction cost (main thread, after parallel eval) ==");
    for &m in &[512usize, 2000, 5000, 50000, 500000] {
        let y = make_y(m);
        let mut buf = make_buf(Op::SinLibm, m);
        let _ = eval_serial(Op::SinLibm, &mut buf, m);
        let mut f = || sse_serial(&buf[2 * m..3 * m], &y);
        let ns = measure(&mut f);
        let ne = ns / m as f64;
        let serial_ne = lookup(&cells, "serial", Op::SinLibm, m, 1).unwrap().ns_per_elem;
        println!(
            "sse_serial m={:<7} {:>8.3} ns/elem  ({:.1}% of one sin_libm serial eval/elem)",
            m,
            ne,
            100.0 * ne / serial_ne
        );
    }
    println!();

    // ---- fit-level ceilings --------------------------------------------------
    println!("== fit-level speedup 1/((1-s)+s/g)  (s = tape share of fit wall) ==");
    println!("s=0.82 (damped Full route, rounds 1/3): g needed for 2x fit = {:.2}", 0.82 / 0.32);
    println!("s=0.24 (VarPro sinmix): max possible = {:.3} even at g=inf; 2x impossible at any g", 1.0 / 0.76);
    for &g in &[2.0f64, 3.0, 4.0, 6.0, 8.0, 12.0, 15.0] {
        println!(
            "g={:<5} fit@0.82={:.3}x  fit@0.24={:.3}x   s needed for 2x = {:.3}",
            g,
            1.0 / (0.18 + 0.82 / g),
            1.0 / (0.76 + 0.24 / g),
            0.5 / (1.0 - 1.0 / g)
        );
    }
    let show = |label: &str, mode: &str, op: Op, m: usize, c: usize, cells: &[Cell]| {
        if let (Some(par), Some(ser)) = (
            lookup(cells, mode, op, m, c),
            lookup(cells, "serial", op, m, 1),
        ) {
            let g = ser.ns_per_elem / par.ns_per_elem;
            println!(
                "measured {}: g={:.2} -> fit@0.82={:.3}x fit@0.24={:.3}x",
                label,
                g,
                1.0 / (0.18 + 0.82 / g),
                1.0 / (0.76 + 0.24 / g)
            );
        }
    };
    show("pool8 sin_libm m=5000", "pool", Op::SinLibm, 5000, 8, &cells);
    show("pool8 sin_libm m=50000", "pool", Op::SinLibm, 50000, 8, &cells);
    show("pool15 sin_libm m=50000", "pool", Op::SinLibm, 50000, 15, &cells);
    show("pool8 mul m=50000", "pool", Op::Mul, 50000, 8, &cells);
    show("spawn8 sin_libm m=50000", "spawn", Op::SinLibm, 50000, 8, &cells);
    show("spawn8 sin_libm m=500000", "spawn", Op::SinLibm, 500000, 8, &cells);
    show("spawn15 sin_libm m=500000", "spawn", Op::SinLibm, 500000, 15, &cells);
    show("pool8 exp_kern m=50000", "pool", Op::ExpKern, 50000, 8, &cells);
    show("spin8 sin_libm m=5000", "spinpool", Op::SinLibm, 5000, 8, &cells);
    show("spin4 sin_libm m=5000", "spinpool", Op::SinLibm, 5000, 4, &cells);
    show("spin8 sin_libm m=50000", "spinpool", Op::SinLibm, 50000, 8, &cells);
    show("spin4 sin_libm m=2000", "spinpool", Op::SinLibm, 2000, 4, &cells);

    pool.shutdown();
    println!();
    println!("done.");
}
