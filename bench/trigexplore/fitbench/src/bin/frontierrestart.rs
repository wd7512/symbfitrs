//! Sequential restart-on-leftover vs plain 25 ms fit, on the real Stringer frontier.
//!
//! QUESTION (from prior multistart bin `multistart.rs`, synthetic cases):
//! upfront multi-start screening helped stuck-start cases (3/7 -> 7/7) but hurt
//! already-solved and crawl cases. Recommended design, never tested on the
//! real frontier: opt-in SEQUENTIAL restart ("if first fit converges with
//! loss > target and budget remains, spend the remainder on restarts, keep
//! best"). This bin tests exactly that on the Stringer frontier cases.
//!
//! FRONTIER DERIVATION (verified against bench/gate/{panel,workload}.py):
//! - Compact gate workload (`bench/gate/workload.py _cases(compact=True)` ->
//!   `_suite("stringer2019_gratings", 25.0, configs/compact/)`): 50 cells x
//!   10 equations x 1 `estimate` start = 500 Stringer cases (config
//!   `bench/configs/compact/stringer2019_gratings.toml`, n_perturbed=0).
//! - `bench/panel/panel-v2.json` (present in this worktree; version 2):
//!   `panel` has 26 Stringer ids; `frontier` has 81 Stringer ids of 201 total.
//! - Official frontier definition (`bench/gate/panel.py:64-75`, `select()`):
//!   quick (every evidence run finished, status in FINISHED, within
//!   COMFORT=0.25 of budget) AND unsolved in every evidence run. It is NOT
//!   "workload minus panel": that complement is 500-26 = 474 cases, of which
//!   393 are in neither list (slow, or solved inconsistently). Python check
//!   (`_suite` compact): panel 26, frontier 81, neither 393. This bin parses
//!   the `frontier` list from panel-v2.json at runtime and keeps the
//!   `stringer2019/.../estimate` ids (81), in file order.
//! - Per equation (frontier): double_gaussian 40, idea_138 18, idea_132 11,
//!   idea_60 9, idea_125 2, paper 1 (40 distinct cells; p = 5..11).
//!   Full 81 run (no sampling): frontier fits are quick by construction.
//!
//! CASE RECONSTRUCTION (copied from bench/suites/stringer2019.py, via the
//! proven replica in `stringerprof.rs`):
//! - Equations: EQUATIONS (:26-79) for the 6 frontier equations, Rust exprs
//!   with variable `theta`, pi as formatted literal, explicit parens on powers.
//! - Start: `estimate_peaks` (:92-102) + `initial_params` (:105-124), the
//!   single `estimate` start (n_perturbed=0 in shipped configs).
//! - Target: workload `_suite` (:177-210) non-mgh branch. loss_norm="mse"
//!   => denom=1.0, weights=None, ref_loss=None (best_found is scoring-time
//!   only), reference R=0.8*loss_at(p0), slack=1e-8*max(|R|,1e-8),
//!   target=(R+slack)*denom. Cross-checked against Python `_suite` targets
//!   (e.g. double_gaussian/cell1355 target 3.310989...). truth=None, so
//!   gate `solved()` (workload.py:273-281) = valid record, status!=failure,
//!   loss<=target. NOTE the target is lax (~0.8*L0): "solved" here means
//!   gate-solved, matching how frontier S is counted.
//! - Data: `data/external/stringer2019/gratings.npz` (from
//!   `uv run --no-sync python -m bench.prepare stringer2019`, byte-identical
//!   to bench/fixtures/stringer2019.npz) or the fixture directly, or
//!   $FRONTIERRESTART_NPZ. Self-contained zip64+inflate+npy reader copied
//!   from stringerprof.rs.
//!
//! PROTOCOL per case (1 rep each; fits are deterministic absent deadline
//! jitter, and frontier cases converge well inside budget):
//! - BASE: one fit from p0, budget 25 ms (gate plain budget).
//! - REF500: one fit from p0, budget 500 ms (quality budget; "solvable at
//!   all with more time from the same start"). Independent of restart.
//! - RESTART (sequential restart-on-leftover, total nominal budget 25 ms):
//!   fit#1 from p0 budget 25 ms. Stop if solved, or status==deadline
//!   (spec: never restart a deadline fit), or remaining nominal budget
//!   < 0.2 ms. Else fit#2 from perturbed p0 with budget = remaining nominal
//!   (25 - elapsed). Then fit#3 (new perturbation) under the same rule if
//!   still unsolved. Keep best by loss. Perturbation = suite formula
//!   p0 + 0.5*max(|p0|,0.1)*N(0,1) (stringer2019.py:181-185,
//!   perturb_scale=0.5 default), fixed xorshift seeds per (case, k).
//!   Strategy wall = measured elapsed for the launched fits sum window.
//! - Warmup (untimed, excluded): one 25 ms fit per equation model first.
//!
//! METRICS: success = gate solved (loss<=target, status!=failure, finite).
//! Overall: base vs ref500 vs restart on all 81. 2X CLASS: "Stringer
//! frontier cases unsolved at 25 ms" (by BASE here) - success rate is the
//! metric (unsolved->solved is unbounded speedup); also median cumulative
//! time-to-target (strategy elapsed when the solving fit completed) for
//! newly solved cases. Overhead on already-solved: extra fits by
//! construction = 0; measured wall diff restart-vs-base reported anyway.
//!
//! LIN-INIT: skipped, by construction a no-op here: driver gates
//! `linear_init` to p>=LIN_INIT_MIN_P=16 (src/constants.rs:170,
//! src/driver.rs:199); Stringer frontier p=5..11. (Paper p=11 max.)
//!
//! Run: cargo run --release --offline \
//!   --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin frontierrestart
//! Env: FRONTIERRESTART_NPZ, FRONTIERRESTART_PANEL, FRONTIERRESTART_ONLY
//!      (substring filter on case id).
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;
const BASE_BUDGET_MS: f64 = 25.0;
const REF_BUDGET_MS: f64 = 500.0;
const MIN_RESTART_REMAINING_MS: f64 = 0.2;

// ------------------------------------------------------------------- RNG

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next().max(1e-300);
        let u2 = self.next();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

// ------------------------------------------------------- zip64 + inflate
// Copied from stringerprof.rs (proven on this exact npz).

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}
impl<'a> Bits<'a> {
    fn bit(&mut self) -> u32 {
        let v = (self.d[self.pos >> 3] >> (self.pos & 7)) & 1;
        self.pos += 1;
        v as u32
    }
    fn bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            v |= self.bit() << i;
        }
        v
    }
    fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
}

struct Huff {
    counts: [u16; 16],
    syms: Vec<u16>,
}
impl Huff {
    fn new(lengths: &[u8]) -> Huff {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for len in 1..16 {
            offs[len] = offs[len - 1] + counts[len - 1];
        }
        let mut syms = vec![0u16; lengths.iter().filter(|&&l| l > 0).count()];
        for (s, &l) in lengths.iter().enumerate() {
            if l > 0 {
                syms[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { counts, syms }
    }
    fn decode(&self, br: &mut Bits) -> usize {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..=15 {
            code |= br.bit() as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return self.syms[(index + (code - first)) as usize] as usize;
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        panic!("inflate: invalid huffman code");
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn inflate(data: &[u8], expected: usize) -> Vec<u8> {
    let mut br = Bits { d: data, pos: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(expected);
    loop {
        let bfinal = br.bits(1);
        let btype = br.bits(2);
        match btype {
            0 => {
                br.align();
                let bp = br.pos >> 3;
                let len = u16::from_le_bytes([data[bp], data[bp + 1]]) as usize;
                let nlen = u16::from_le_bytes([data[bp + 2], data[bp + 3]]) as usize;
                assert_eq!(len ^ 0xffff, nlen, "inflate: stored LEN/NLEN mismatch");
                out.extend_from_slice(&data[bp + 4..bp + 4 + len]);
                br.pos = (bp + 4 + len) * 8;
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    let mut ll = vec![0u8; 288];
                    for (i, l) in ll.iter_mut().enumerate() {
                        *l = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    (Huff::new(&ll), Huff::new(&vec![5u8; 32]))
                } else {
                    let hlit = br.bits(5) as usize + 257;
                    let hdist = br.bits(5) as usize + 1;
                    let hclen = br.bits(4) as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[ORDER[i]] = br.bits(3) as u8;
                    }
                    let clh = Huff::new(&cl);
                    let mut lengths = vec![0u8; hlit + hdist];
                    let mut i = 0usize;
                    while i < lengths.len() {
                        match clh.decode(&mut br) {
                            s @ 0..=15 => {
                                lengths[i] = s as u8;
                                i += 1;
                            }
                            16 => {
                                let prev = lengths[i - 1];
                                let rep = 3 + br.bits(2) as usize;
                                for _ in 0..rep {
                                    lengths[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                i += 3 + br.bits(3) as usize;
                            }
                            18 => {
                                i += 11 + br.bits(7) as usize;
                            }
                            s => panic!("inflate: bad code-length symbol {s}"),
                        }
                    }
                    (
                        Huff::new(&lengths[..hlit]),
                        Huff::new(&lengths[hlit..]),
                    )
                };
                loop {
                    let sym = lit.decode(&mut br);
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.bits(LEN_EXTRA[li]) as usize;
                        let dsym = dist.decode(&mut br);
                        let d = DIST_BASE[dsym] + br.bits(DIST_EXTRA[dsym]) as usize;
                        let start = out.len() - d;
                        for j in 0..length {
                            let b = out[start + j];
                            out.push(b);
                        }
                    }
                }
            }
            _ => panic!("inflate: bad block type {btype}"),
        }
        if bfinal == 1 {
            break;
        }
    }
    assert_eq!(out.len(), expected, "inflate: size mismatch");
    out
}

fn u16le(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
fn u32le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn u64le(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4], d[o + 5], d[o + 6], d[o + 7]])
}

fn read_npz(path: &Path) -> Vec<(String, Vec<u8>)> {
    let d = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 30 <= d.len() && u32le(&d, off) == 0x0403_4b50 {
        let flags = u16le(&d, off + 6);
        let method = u16le(&d, off + 8);
        let mut csize = u32le(&d, off + 18) as u64;
        let mut usize_ = u32le(&d, off + 22) as u64;
        let nl = u16le(&d, off + 26) as usize;
        let el = u16le(&d, off + 28) as usize;
        let name = String::from_utf8_lossy(&d[off + 30..off + 30 + nl]).into_owned();
        let extra = &d[off + 30 + nl..off + 30 + nl + el];
        let mut i = 0usize;
        while i + 4 <= extra.len() {
            let id = u16le(extra, i);
            let sz = u16le(extra, i + 2) as usize;
            if id == 0x0001 {
                let body = &extra[i + 4..i + 4 + sz];
                let mut p = 0usize;
                if usize_ == 0xffff_ffff {
                    usize_ = u64le(body, p);
                    p += 8;
                }
                if csize == 0xffff_ffff {
                    csize = u64le(body, p);
                }
            }
            i += 4 + sz;
        }
        assert_eq!(flags & 0x8, 0, "{name}: data-descriptor zips unsupported");
        let start = off + 30 + nl + el;
        let raw: Vec<u8> = match method {
            0 => d[start..start + usize_ as usize].to_vec(),
            8 => inflate(&d[start..start + csize as usize], usize_ as usize),
            m => panic!("{name}: zip method {m} unsupported"),
        };
        out.push((name, raw));
        off = start + csize as usize;
    }
    assert!(!out.is_empty(), "{}: no zip entries parsed", path.display());
    out
}

fn npy_header(b: &[u8]) -> (Vec<usize>, usize, String) {
    assert_eq!(&b[0..6], b"\x93NUMPY", "npy magic");
    let (hlen, off0) = if b[6] == 1 {
        (u16le(b, 8) as usize, 10usize)
    } else {
        (u32le(b, 8) as usize, 12usize)
    };
    let hdr = String::from_utf8_lossy(&b[off0..off0 + hlen]).into_owned();
    assert!(hdr.contains("'fortran_order': False"), "fortran order: {hdr}");
    let descr = hdr
        .split('\'')
        .nth(3)
        .unwrap_or_else(|| panic!("npy descr: {hdr}"))
        .to_string();
    let l = hdr.find('(').expect("npy shape");
    let r = hdr.find(')').expect("npy shape");
    let shape: Vec<usize> = hdr[l + 1..r]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("npy shape int"))
        .collect();
    (shape, off0 + hlen, descr)
}

fn npy_f64(b: &[u8]) -> (Vec<usize>, Vec<f64>) {
    let (shape, off, descr) = npy_header(b);
    assert_eq!(descr, "<f8", "expected <f8, got {descr}");
    let n: usize = shape.iter().product();
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let o = off + i * 8;
        v.push(f64::from_le_bytes([
            b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
        ]));
    }
    (shape, v)
}

fn npy_i64(b: &[u8]) -> (Vec<usize>, Vec<i64>) {
    let (shape, off, descr) = npy_header(b);
    assert_eq!(descr, "<i8", "expected <i8, got {descr}");
    let n: usize = shape.iter().product();
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let o = off + i * 8;
        v.push(i64::from_le_bytes([
            b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7],
        ]));
    }
    (shape, v)
}

// ---------------------------------------------------------------- equations
// bench/suites/stringer2019.py EQUATIONS (only the 6 frontier equations).

struct EqSpec {
    name: &'static str,
    params: &'static [&'static str],
    tmpl: &'static str,
}

fn eq_specs() -> Vec<EqSpec> {
    // Templates use token PI_LIT replaced by a formatted pi literal.
    let v: Vec<(&str, &[&str], &str)> = vec![
        ("idea_125", &["b","a1","a2","m","s","r1","g1","r2","g2"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s)^2))*(1 + r1*sin(wrap(theta-m)/s) + g1*sin(2*wrap(theta-m)/s)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s)^2))*(1 + r2*sin(wrap(theta-m-PI_LIT)/s) + g2*sin(2*wrap(theta-m-PI_LIT)/s))"),
        ("paper", &["b","a1","a2","m","w1l","w1r","w2l","w2r","p1","p2","dlt"],
         "b + a1*exp(-0.5*((abs(wrap(theta-m))/(w1l + (w1r - w1l)*step(wrap(theta-m))))^p1)) + a2*exp(-0.5*((abs(wrap(theta-m-PI_LIT-dlt))/(w2l + (w2r - w2l)*step(wrap(theta-m-PI_LIT-dlt))))^p2))"),
        ("double_gaussian", &["b","a1","a2","m","s"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s)^2)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s)^2))"),
        ("idea_132", &["b","c","h","A1","A2","m","d1","d2","w1","w2"],
         "b + c*cos(2*theta - h) + 4*A1/((exp(wrap(theta-m-d1)/w1) + exp(-wrap(theta-m-d1)/w1))^2) + 4*A2/((exp(wrap(theta-m-PI_LIT-d2)/w2) + exp(-wrap(theta-m-PI_LIT-d2)/w2))^2)"),
        ("idea_138", &["b","a1","a2","mu1","mu2","s","k","h","phi"],
         "b + a1*exp(-0.5*((wrap(theta-mu1)/(s*exp(k*sin(wrap(theta-mu1)))))^2)) + a2*exp(-0.5*((wrap(theta-mu2)/(s*exp(-k*sin(wrap(theta-mu2)))))^2)) + h*cos(theta-phi)"),
        ("idea_60", &["b","a1","a2","m","s1","s2","ar","mr","dr","sr"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s1)^2)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s2)^2)) + ar*exp(-0.5*(((wrap(theta-mr) - dr)/sr)^2))"),
    ];
    v.into_iter()
        .map(|(name, params, tmpl)| EqSpec { name, params, tmpl })
        .collect()
}

fn expr_for(spec: &EqSpec) -> String {
    spec.tmpl.replace("PI_LIT", &format!("{PI:.17e}"))
}

// ------------------------------------------------------------ suite start
// estimate_peaks + initial_params (stringer2019.py:83-124), replica.

struct Peaks {
    b: f64,
    a1: f64,
    a2: f64,
    m: f64,
    s: f64,
}

fn estimate_peaks(theta: &[f64], y: &[f64]) -> Peaks {
    let bins = 16usize;
    let mut sums = vec![0.0f64; bins];
    let mut cnts = vec![0.0f64; bins];
    for i in 0..theta.len() {
        let t = theta[i].rem_euclid(TAU);
        let idx = ((t / TAU * bins as f64) as usize).min(bins - 1);
        sums[idx] += y[i];
        cnts[idx] += 1.0;
    }
    let (mut acc, mut nn) = (0.0f64, 0usize);
    for k in 0..bins {
        if cnts[k] > 0.0 {
            acc += sums[k] / cnts[k];
            nn += 1;
        }
    }
    let gmean = if nn > 0 { acc / nn as f64 } else { 0.0 };
    let means: Vec<f64> = (0..bins)
        .map(|k| if cnts[k] > 0.0 { sums[k] / cnts[k] } else { gmean })
        .collect();
    let smooth: Vec<f64> = (0..bins)
        .map(|k| (means[(k + bins - 1) % bins] + 2.0 * means[k] + means[(k + 1) % bins]) / 4.0)
        .collect();
    let mut kk = 0usize;
    for k in 1..bins {
        if smooth[k] > smooth[kk] {
            kk = k;
        }
    }
    let b = smooth.iter().cloned().fold(f64::INFINITY, f64::min).max(0.0);
    let a1 = (smooth[kk] - b).max(1e-3);
    let a2 = (smooth[(kk + bins / 2) % bins] - b).max(0.05 * a1);
    Peaks { b, a1, a2, m: (kk as f64 + 0.5) * TAU / bins as f64, s: 0.5 }
}

fn initial_params(eq: &str, spec: &EqSpec, pk: &Peaks) -> Vec<f64> {
    let (b, a1, a2, m, s) = (pk.b, pk.a1, pk.a2, pk.m, pk.s);
    spec.params
        .iter()
        .map(|n| {
            let mut v = match *n {
                "b" => b,
                "a1" | "A1" => a1,
                "a2" | "A2" => a2,
                "m" => m,
                "s" | "s1" | "s2" | "sr" | "w1l" | "w1r" | "w2l" | "w2r" => s,
                "mu1" => m,
                "mu2" => m + PI,
                "r1" | "q1" | "r2" | "q2" | "g1" | "g2" | "r" | "c" | "d1" | "d2" | "dr" => 0.0,
                "kp" | "ko" => 1.0,
                "p1" | "p2" | "p" => 2.0,
                "dlt" => 0.0,
                "q" => 1.0,
                "h" => 0.05 * a1,
                "phi" => m,
                "k" => 1.0 / (s * s),
                "w1" | "w2" => 0.6 * s,
                "ar" => 0.1 * a1,
                "mr" => m + PI / 2.0,
                "w" => 1.0,
                other => panic!("initial_params: unhandled param {other}"),
            };
            if eq == "idea_132" && *n == "c" {
                v = 0.05 * a1;
            }
            if eq == "idea_132" && *n == "h" {
                v = 2.0 * m;
            }
            if eq == "idea_138" && *n == "k" {
                v = 0.0;
            }
            if eq == "idea_35" && *n == "s" {
                v = 1.0;
            }
            v
        })
        .collect()
}

// ------------------------------------------------------------------- panel

fn find_panel() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FRONTIERRESTART_PANEL") {
        cands.push(PathBuf::from(v));
    }
    cands.push(PathBuf::from("bench/panel/panel-v2.json"));
    cands.push(PathBuf::from("panel/panel-v2.json"));
    cands.into_iter().find(|p| p.exists())
}

/// Extract string ids of the JSON array following `"key":` (ids contain no
/// escapes in panel-v2.json). Returns in file order.
fn ids_after_key(content: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\":");
    let start = content
        .find(&needle)
        .unwrap_or_else(|| panic!("panel json: key {key} not found"));
    let rest = &content[start + needle.len()..];
    let lb = rest.find('[').expect("panel json: array open");
    let rb = rest[lb..].find(']').expect("panel json: array close") + lb;
    let body = &rest[lb + 1..rb];
    let mut out = Vec::new();
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            let mut s = String::new();
            for c2 in chars.by_ref() {
                if c2 == '"' {
                    break;
                }
                s.push(c2);
            }
            out.push(s);
        }
    }
    out
}

// ----------------------------------------------------------------- problem

struct Prob {
    id: String,
    eq: String,
    eq_idx: usize,
    cell: i64,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,
    target: f64,
}

#[derive(Clone)]
struct Rec {
    wall: f64,
    status: String,
    steps: usize,
    loss: f64,
    solved: bool,
}

fn is_solved(r: &FitResult, target: f64) -> bool {
    // workload.solved() with truth=None: valid, status!=failure, loss<=target.
    r.loss.is_finite()
        && r.loss <= target
        && r.params.iter().all(|v| v.is_finite())
        && r.status != "failure"
}

fn one_fit(model: &Model, p: &Prob, start: &[f64], budget_ms: f64) -> Rec {
    let opts = FitOptions { budget_ms, ..Default::default() };
    let data = Data {
        x: vec![p.x.clone()],
        y: p.y.clone(),
        w: None,
        p0: Some(start.to_vec()),
    };
    let t0 = Instant::now();
    let r: FitResult = model
        .fit(data, &opts)
        .unwrap_or_else(|e| panic!("{} fit: {e}", p.id));
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    Rec {
        wall,
        status: r.status.to_string(),
        steps: r.steps,
        loss: r.loss,
        solved: is_solved(&r, p.target),
    }
}

fn perturbed(p0: &[f64], case_idx: usize, cell: i64, k: u64) -> Vec<f64> {
    // Suite formula: th0 + 0.5*max(|th0|,0.1)*N(0,1); fixed deterministic seeds.
    let mut seed = 0x4652_4f4e_5431u64
        ^ ((case_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((cell as u64).wrapping_mul(0x100_0000_01b3))
        ^ (k.wrapping_mul(0x2545_f491_4f6c_dd1d));
    if seed == 0 {
        seed = 1;
    }
    let mut rng = Rng(seed);
    p0.iter()
        .map(|&t| t + 0.5 * t.abs().max(0.1) * rng.normal())
        .collect()
}

// --------------------------------------------------------------------- data

fn find_npz() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FRONTIERRESTART_NPZ") {
        cands.push(PathBuf::from(v));
    }
    cands.push(PathBuf::from("data/external/stringer2019/gratings.npz"));
    cands.push(PathBuf::from("bench/fixtures/stringer2019.npz"));
    cands.into_iter().find(|p| p.exists())
}

struct DataSet {
    x: Vec<f64>,
    y: Vec<f64>,
    cell_ids: Vec<i64>,
    n_cells: usize,
    m: usize,
}

fn load_dataset(path: &Path) -> DataSet {
    let members = read_npz(path);
    let get = |name: &str| {
        members
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| b.clone())
            .unwrap_or_else(|| panic!("{name} missing from npz"))
    };
    let (xshape, x) = npy_f64(&get("x.npy"));
    let (yshape, y) = npy_f64(&get("y.npy"));
    let (cshape, cell_ids) = npy_i64(&get("cell_ids.npy"));
    assert_eq!(xshape, yshape, "x/y shape mismatch");
    assert_eq!(xshape.len(), 2, "expected 2-D x/y");
    assert_eq!(cshape, vec![xshape[0]], "cell_ids shape mismatch");
    DataSet { x, y, cell_ids, n_cells: xshape[0], m: xshape[1] }
}

fn row_of<'a>(flat: &'a [f64], m: usize, row: usize) -> &'a [f64] {
    &flat[row * m..(row + 1) * m]
}

// -------------------------------------------------------------------- main

struct CaseOut {
    id: String,
    eq: String,
    base: Rec,
    ref500: Rec,
    restart_best_loss: f64,
    restart_best_status: String,
    restart_solved: bool,
    restart_wall: f64,
    restart_fits: usize,
    restart_walls: Vec<f64>,
    ttt_ms: Option<f64>, // cumulative strategy elapsed when solved first reached
    trigger: String,
}

fn main() {
    let only: Vec<String> = std::env::var("FRONTIERRESTART_ONLY")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();

    println!("== frontierrestart: sequential restart-on-leftover on Stringer frontier (panel-v2) ==");
    println!("base=25ms plain | ref500=500ms plain | restart: #1 p0@25ms, if unsolved & status!=deadline & remaining>=0.2ms -> perturbed fits #2,#3 with remaining nominal budget, keep best");
    println!("perturbation: p0+0.5*max(|p0|,0.1)*N(0,1) suite formula, fixed xorshift seeds; solved: loss<=target & status!=failure & finite (workload.solved, truth=None)");
    println!("lin-init: SKIPPED (no-op by construction: driver gates p>=LIN_INIT_MIN_P=16, Stringer p=5..11)");

    // ---- frontier derivation from panel-v2.json
    let Some(panel_path) = find_panel() else {
        eprintln!(
            "BLOCKER: panel-v2.json not found (looked in $FRONTIERRESTART_PANEL, \
             bench/panel/panel-v2.json). Restore read-only, e.g.: \
             git show origin/dev:bench/panel/panel-v2.json > /tmp/panel-v2.json \
             and set FRONTIERRESTART_PANEL=/tmp/panel-v2.json"
        );
        std::process::exit(2);
    };
    let panel_content = std::fs::read_to_string(&panel_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", panel_path.display()));
    let panel_all = ids_after_key(&panel_content, "panel");
    let frontier_all = ids_after_key(&panel_content, "frontier");
    let panel_stringer = panel_all.iter().filter(|i| i.starts_with("stringer2019/")).count();
    let frontier_ids: Vec<String> = frontier_all
        .iter()
        .filter(|i| i.starts_with("stringer2019/") && i.ends_with("/estimate"))
        .cloned()
        .collect();
    let mut eq_counts: HashMap<String, usize> = HashMap::new();
    let mut cells_seen = std::collections::HashSet::new();
    for id in &frontier_ids {
        let parts: Vec<&str> = id.split('/').collect();
        *eq_counts.entry(parts[1].to_string()).or_insert(0) += 1;
        cells_seen.insert(parts[2].to_string());
    }
    let mut eq_list: Vec<(&String, &usize)> = eq_counts.iter().collect();
    eq_list.sort();
    println!(
        "FRONTIER DERIVATION: {} panel={} (stringer {}) frontier={} (stringer {} selected, {} distinct cells)",
        panel_path.display(),
        panel_all.len(),
        panel_stringer,
        frontier_all.len(),
        frontier_ids.len(),
        cells_seen.len()
    );
    println!(
        "  per-eq: {}",
        eq_list.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
    );
    println!("  official def (panel.py): quick (finished within 0.25*budget every run) AND never solved; compact workload Stringer=500, panel 26, frontier 81, neither 393 (workload-minus-panel=474 is NOT the frontier)");

    // ---- data
    let Some(npz) = find_npz() else {
        eprintln!(
            "BLOCKER: stringer2019.npz not found. Restore: \
             uv run --no-sync python -m bench.prepare stringer2019"
        );
        std::process::exit(2);
    };
    let t_load = Instant::now();
    let ds = load_dataset(&npz);
    println!(
        "data: {} shape=({},{}) cells={} (load {:.2}s)",
        npz.display(),
        ds.n_cells,
        ds.m,
        ds.cell_ids.len(),
        t_load.elapsed().as_secs_f64()
    );

    // ---- models (6 frontier equations)
    let specs = eq_specs();
    let models: Vec<Model> = specs
        .iter()
        .map(|s| {
            let params: Vec<String> = s.params.iter().map(|p| p.to_string()).collect();
            compile(&expr_for(s), &["theta".to_string()], Some(&params))
                .unwrap_or_else(|e| panic!("compile({}): {e}", s.name))
        })
        .collect();
    let eq_index: HashMap<&str, usize> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name, i))
        .collect();

    // ---- problems
    let mut probs: Vec<Prob> = Vec::new();
    for id in &frontier_ids {
        if !only.is_empty() && !only.iter().any(|f| id.contains(f.as_str())) {
            continue;
        }
        let parts: Vec<&str> = id.split('/').collect();
        assert_eq!(parts.len(), 4, "bad frontier id {id}");
        let eq = parts[1];
        let cell: i64 = parts[2]
            .strip_prefix("cell")
            .unwrap_or_else(|| panic!("bad cell in {id}"))
            .parse()
            .unwrap_or_else(|_| panic!("bad cell in {id}"));
        let eq_idx = *eq_index
            .get(eq)
            .unwrap_or_else(|| panic!("frontier eq {eq} not copied (add to eq_specs)"));
        let spec = &specs[eq_idx];
        let model = &models[eq_idx];
        let row = ds
            .cell_ids
            .iter()
            .position(|&c| c == cell)
            .unwrap_or_else(|| panic!("cell{cell} not in dataset"));
        let x = row_of(&ds.x, ds.m, row).to_vec();
        let y = row_of(&ds.y, ds.m, row).to_vec();
        let pk = estimate_peaks(&x, &y);
        let p0 = initial_params(eq, spec, &pk);
        let target = {
            let mut prob = Problem::new(model, vec![x.clone()], y.clone(), None)
                .unwrap_or_else(|e| panic!("{id} bind: {e}"));
            let mut buf = vec![0.0; prob.m];
            let sse = prob.residual(&p0, &mut buf);
            let loss0 = prob.loss(sse);
            // workload._suite: denom=1 (mse), reference=0.8*initial, slack=1e-8*max(|R|,1e-8)
            let reference = 0.8 * loss0;
            let slack = 1e-8 * reference.abs().max(1e-8);
            reference + slack
        };
        probs.push(Prob {
            id: id.clone(),
            eq: eq.to_string(),
            eq_idx,
            cell,
            x,
            y,
            p0,
            target,
        });
    }
    println!("cases selected: {} (frontier stringer={})\n", probs.len(), frontier_ids.len());
    if probs.is_empty() {
        return;
    }

    // Warmup: one untimed 25ms fit per used model (bind/code paths), excluded.
    {
        let mut seen = std::collections::HashSet::new();
        for p in &probs {
            if seen.insert(p.eq_idx) {
                let _ = one_fit(&models[p.eq_idx], p, &p.p0, BASE_BUDGET_MS);
            }
        }
    }

    // ---- per-case protocol
    let mut outs: Vec<CaseOut> = Vec::new();
    for (idx, p) in probs.iter().enumerate() {
        let model = &models[p.eq_idx];
        let base = one_fit(model, p, &p.p0, BASE_BUDGET_MS);
        let ref500 = one_fit(model, p, &p.p0, REF_BUDGET_MS);

        // Restart strategy (fresh execution of fit#1, sequential).
        let t0 = Instant::now();
        let mut fits: Vec<Rec> = Vec::new();
        let mut trigger = String::new();
        let first = one_fit(model, p, &p.p0, BASE_BUDGET_MS);
        let first_solved = first.solved;
        fits.push(first.clone());
        if !first_solved {
            // up to 2 restarts (fits #2, #3)
            for k in 1..=2u64 {
                let last = fits.last().unwrap().clone();
                if last.solved {
                    trigger = format!("solved-after-fit#{}", fits.len());
                    break;
                }
                if last.status == "deadline" {
                    trigger = format!("stop: fit#{} deadline", fits.len());
                    break;
                }
                let elapsed = t0.elapsed().as_secs_f64() * 1e3;
                let remaining = BASE_BUDGET_MS - elapsed;
                if remaining < MIN_RESTART_REMAINING_MS {
                    trigger = format!("stop: remaining {remaining:.3}ms < {MIN_RESTART_REMAINING_MS}ms");
                    break;
                }
                let start = perturbed(&p.p0, idx, p.cell, k);
                let r = one_fit(model, p, &start, remaining);
                fits.push(r);
                if k == 2 {
                    trigger = "exhausted 3 fits".to_string();
                }
            }
            if trigger.is_empty() {
                trigger = "exhausted fits".to_string();
            }
        } else {
            trigger = "solved fit#1 (no restart)".to_string();
        }
        let restart_wall = t0.elapsed().as_secs_f64() * 1e3;
        // keep best by loss (nan -> ignore unless all nan)
        let mut best: Option<&Rec> = None;
        for r in &fits {
            match best {
                None => best = Some(r),
                Some(b) if r.loss.is_finite() && (!b.loss.is_finite() || r.loss < b.loss) => {
                    best = Some(r)
                }
                _ => {}
            }
        }
        let best = best.unwrap();
        let restart_solved = best.solved;
        // time-to-target: cumulative elapsed cannot be reconstructed per-fit
        // post-hoc from walls alone if fits list order... walls are sequential
        // fits, cumulative sum of fit walls approximates strategy elapsed at
        // that fit's completion (inter-fit gap ~0). Use wall sums.
        let mut ttt: Option<f64> = None;
        let mut cum = 0.0f64;
        for r in &fits {
            cum += r.wall;
            if ttt.is_none() && r.solved {
                ttt = Some(cum);
            }
        }

        let walls_fmt = fits.iter().map(|r| format!("{:.3}", r.wall)).collect::<Vec<_>>().join("+");
        println!(
            "{:<48} p={} target={:.6} | base loss={:.6e} {} wall={:.3} steps={} solved={} | ref500 loss={:.6e} {} wall={:.3} solved={} | restart loss={:.6e} {} solved={} fits={} walls=[{}] total={:.3}ms nomover={:+.3} ttt={} [{}]",
            p.id,
            p.p0.len(),
            p.target,
            base.loss,
            base.status,
            base.wall,
            base.steps,
            base.solved as u8,
            ref500.loss,
            ref500.status,
            ref500.wall,
            ref500.solved as u8,
            best.loss,
            best.status,
            restart_solved as u8,
            fits.len(),
            walls_fmt,
            restart_wall,
            restart_wall - BASE_BUDGET_MS,
            ttt.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
            trigger
        );
        outs.push(CaseOut {
            id: p.id.clone(),
            eq: p.eq.clone(),
            base,
            ref500,
            restart_best_loss: best.loss,
            restart_best_status: best.status.clone(),
            restart_solved,
            restart_wall,
            restart_fits: fits.len(),
            restart_walls: fits.iter().map(|r| r.wall).collect(),
            ttt_ms: ttt,
            trigger,
        });
    }

    // ---- summary
    let n = outs.len();
    let base_ok = outs.iter().filter(|o| o.base.solved).count();
    let ref_ok = outs.iter().filter(|o| o.ref500.solved).count();
    let rst_ok = outs.iter().filter(|o| o.restart_solved).count();
    let unsolved: Vec<&CaseOut> = outs.iter().filter(|o| !o.base.solved).collect();
    let rescues: Vec<&CaseOut> = unsolved.iter().filter(|o| o.restart_solved).copied().collect();
    let ref_rescues = unsolved.iter().filter(|o| o.ref500.solved).count();
    println!("\n== SUMMARY (n={n}) ==");
    println!("overall solved: base25 {base_ok}/{n} | ref500 {ref_ok}/{n} | restart25total {rst_ok}/{n}");
    println!(
        "class 'frontier unsolved at 25ms (by base)': n={} | restart rescues {}/{} ({:.1}%) | ref500 solves {}/{} of the class",
        unsolved.len(),
        rescues.len(),
        unsolved.len(),
        if unsolved.is_empty() { f64::NAN } else { 100.0 * rescues.len() as f64 / unsolved.len() as f64 },
        ref_rescues,
        unsolved.len()
    );
    // per-eq
    let mut eqs: Vec<String> = outs.iter().map(|o| o.eq.clone()).collect();
    eqs.sort();
    eqs.dedup();
    for eq in &eqs {
        let sel: Vec<&CaseOut> = outs.iter().filter(|o| &o.eq == eq).collect();
        let b = sel.iter().filter(|o| o.base.solved).count();
        let r = sel.iter().filter(|o| o.restart_solved).count();
        let u = sel.iter().filter(|o| !o.base.solved).count();
        let res = sel.iter().filter(|o| !o.base.solved && o.restart_solved).count();
        println!("  eq {eq:<18} n={} base {b} restart {r} (class n={u}, rescues {res})", sel.len());
    }
    // newly solved time-to-target
    if rescues.is_empty() {
        println!("newly solved: none -> median time-to-target n/a");
    } else {
        let ttts: Vec<f64> = rescues.iter().filter_map(|o| o.ttt_ms).collect();
        let mut lst: Vec<String> = rescues
            .iter()
            .map(|o| format!("{}={:.3}ms(fits={},walls=[{}])", o.id, o.ttt_ms.unwrap_or(f64::NAN), o.restart_fits, o.restart_walls.iter().map(|w| format!("{w:.2}")).collect::<Vec<_>>().join("+")))
            .collect();
        lst.sort();
        println!("newly solved ({}): {}", lst.len(), lst.join(" "));
        println!("median time-to-target (cumulative wall at solving fit): {:.3} ms (n={}, values {:?})", median(&ttts), ttts.len(), ttts.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>());
    }
    // overhead on already solved
    let solved_cases: Vec<&CaseOut> = outs.iter().filter(|o| o.base.solved).collect();
    if !solved_cases.is_empty() {
        let diffs: Vec<f64> = solved_cases.iter().map(|o| o.restart_wall - o.base.wall).collect();
        let ratios: Vec<f64> = solved_cases.iter().map(|o| o.restart_wall / o.base.wall.max(1e-9)).collect();
        let extra_fits = solved_cases.iter().map(|o| o.restart_fits).sum::<usize>();
        println!(
            "overhead already-solved (n={}): fits launched total={}, restart-base wall diff median {:+.3}ms max {:+.3}ms | ratio median {:.3} max {:.3}",
            solved_cases.len(),
            extra_fits,
            median(&diffs),
            diffs.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            median(&ratios),
            ratios.iter().cloned().fold(0.0f64, f64::max)
        );
    }
    // overhead on unsolved-not-rescued
    let not_rescued: Vec<&CaseOut> = unsolved.iter().filter(|o| !o.restart_solved).copied().collect();
    if !not_rescued.is_empty() {
        let walls: Vec<f64> = not_rescued.iter().map(|o| o.restart_wall).collect();
        let basewalls: Vec<f64> = not_rescued.iter().map(|o| o.base.wall).collect();
        println!(
            "unsolved-not-rescued (n={}): restart wall median {:.3}ms max {:.3}ms (vs base median {:.3}ms); triggers: {}",
            not_rescued.len(),
            median(&walls),
            walls.iter().cloned().fold(0.0f64, f64::max),
            median(&basewalls),
            {
                let mut m: HashMap<String, usize> = HashMap::new();
                for o in &not_rescued {
                    *m.entry(o.trigger.clone()).or_insert(0) += 1;
                }
                let mut kv: Vec<(String, usize)> = m.into_iter().collect();
                kv.sort();
                kv.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
            }
        );
    }
    // statuses
    let mut counts: HashMap<String, usize> = HashMap::new();
    for o in &outs {
        *counts.entry(format!("base:{}", o.base.status)).or_insert(0) += 1;
        *counts.entry(format!("ref500:{}", o.ref500.status)).or_insert(0) += 1;
        *counts.entry(format!("restartbest:{}", o.restart_best_status)).or_insert(0) += 1;
    }
    let mut kv: Vec<(String, usize)> = counts.into_iter().collect();
    kv.sort();
    println!("status counts: {}", kv.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" "));
    let max_over = outs.iter().map(|o| o.restart_wall - BASE_BUDGET_MS).fold(f64::NEG_INFINITY, f64::max);
    println!("restart total-wall overshoot vs 25ms nominal: max {:+.3}ms (under-budget cases fit early; deadline fits excluded from restart by rule)", max_over);
    println!("verdict inputs: S_frontier base={base_ok} restart={rst_ok} delta={:+} on this sample (n={n}); class rescues {}/{}", rst_ok as isize - base_ok as isize, rescues.len(), unsolved.len());
}
