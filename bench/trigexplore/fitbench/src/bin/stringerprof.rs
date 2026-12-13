//! Stringer2019 profile + 2x-lever hunt (last timed suite never fully
//! profiled; see docs/plans/TRIG_APPROX_EXPLORATION.md Round 3: shuffled
//! angles, m=1712, p=5-11, wrap-based peak models; 81/201 frontier cases).
//!
//! SCOPE (panel-v2.json, verified): the timed panel contains exactly 26
//! stringer cases, all `.../estimate` starts, 4 equations
//! (double_gaussian, idea_132, idea_138, idea_60) x 11 cells
//! (2062,4160,5240,8282,9632,9634,10011,10323,11734,17093,19953).
//! Secondary section (default on, STRINGERPROF_SKIP_SECONDARY=1 to skip):
//! the other 6 equations on cells 2062+4160 (not panel; context only).
//!
//! EQUATIONS copied from bench/suites/stringer2019.py:26-79 (all 10,
//! idea_* names; Rust exprs use variable `theta` and a formatted pi
//! literal, explicit parentheses around every power). Starts copied from
//! estimate_peaks (:92-102: 16 bins over [0,2pi), circular smoothing
//! (roll+2*roll)/4, b=max(min smooth,0), a1=smooth[k]-b,
//! a2=antipodal-bin smooth-b floored at 0.05*a1, m=(k+0.5)*2pi/16,
//! Peaks.s=0.5) and initial_params (:105-124: mu2=m+pi, skews 0,
//! exponents 2, h=0.05*a1, phi=m, k=1/s^2; overrides idea_132
//! c=0.05*a1/h=2m, idea_138 k=0, idea_35 s=1). Shipped configs set
//! n_perturbed=0 (bench/configs/compact/stringer2019_gratings.toml:16),
//! so the single `estimate` start is the gate start. Perturbed copies in
//! the lever section use the suite formula th0+0.5*max(|th0|,0.1)*N(0,1)
//! (stringer2019.py:181-185, perturb_scale default 0.5 in
//! bench/experiment.py) with fixed xorshift seeds (diagnostics only).
//!
//! GATE (bench/gate/workload.py _suite :177-210, solved :273-281):
//! verified empirically against the Python workload (compact config):
//! loss_norm="mse" => denom=1.0, weights=None for every stringer case
//! (Problem.weights never set in stringer2019.py build), ref_loss=None
//! (ref_mode="best_found" is a scoring-time concept, bench/scoring.py
//! fill_reference; the workload itself cannot know a future best, so
//! _suite falls back to R=0.8*loss_at(p0)), slack=1e-8*max(|R|,1e-8),
//! target=(R+slack)*denom in Rust mean-SSE units. truth=None, so
//! solved() checks loss<=target, finite params, status!=failure
//! (deadline CAN pass solved(); status printed separately). That target
//! is lax (~0.8*L0): to classify basins anyway this bin computes a
//! bin-best reference = min loss over {25 ms reps, one LONG_MS rep} per
//! case and ratio=loss25/bin_best. Config seed=42 (bench/config.py) only
//! affects which cells were drawn; panel ids pin the cells directly.
//!
//! DATA: data/external/stringer2019/gratings.npz (from
//! `uv run --no-sync python -m bench.prepare stringer2019`, unpacks
//! bench/fixtures/stringer2019.npz) or bench/fixtures/stringer2019.npz
//! directly, or $STRINGERPROF_NPZ / $STRINGERPROF_DIR. The npz is a
//! zip64 archive of deflate-compressed .npy members; this bin contains a
//! small self-contained zip64+inflate+npy reader (no extra deps), and
//! prints a DATA CHECK (shape, row sums) cross-checked against numpy.
//!
//! PROTOCOL: profile = 25 ms budget, STRINGERPROF_REPS (default 3) reps,
//! record = median-wall rep (wall = median). One LONG_MS (default 500)
//! 1-rep reference fit per panel case from the estimate start sets
//! bin_best + oracle params. Classes (status25 first):
//!   failure | deadline | wrong-basin (gate fail, or loss>1.10*bin_best
//!   despite the lax gate) | crawl (reaches bin-best region but
//!   steps>=100) | comfortable (else). Ranking for levers: gate-fail
//!   desc, ratio desc, wall desc; worst 5 distinct cases.
//!
//! LEVERS on worst 5 at 25 ms (STRINGERPROF_LEVER_REPS, default 5):
//!   (a) lin-init: FitOptions.linear_init (feature lininit). Driver gates
//!       it to p>=LIN_INIT_MIN_P=16 (src/constants.rs) and single-var
//!       data; stringer p=5..11, so it is a no-op by construction --
//!       identical-trajectory receipt printed. (None of these models is
//!       link-affine g(A*theta) either: wrap/exp(-(wrap/s)^2) peaks.)
//!   (b) spectral ESPRIT: no b_i-style frequency/rate params in any of
//!       the 10 equations (phi/h are phases, idea_35 k is a von-Mises
//!       concentration) and x is shuffled non-uniform (adjacent-ascending
//!       fraction ~0.5, printed), so ESPRIT's uniform-grid precondition
//!       fails. Note-only, with per-case mono fraction as receipt.
//!   (c) square-normal: note-only (feature not in this build); applies
//!       iff the LmFactor Jacobian is square: Full m==p or Separable
//!       m==#nonlin. Here m=1712 vs p<=11: tall, never applies.
//!   (d) start variants: pert0..2 (suite perturbation formula, fixed
//!       seeds), width_half/width_double (width params scaled x0.5/x2;
//!       idea_35: k scaled by 1/f^2 since width~1/sqrt(k)), oracle =
//!       bin-best (long-run) params as start (diagnostic ceiling, NOT
//!       deployable; bounds what any start improvement could buy).
//!   (e) long: official start at LONG_MS (already the reference fit).
//!   (f) weights: gate cases are unweighted (verified above). As a
//!       sensitivity diagnostic only (non-gate): w==1 (must be identical)
//!       and w_i=(|y_i|+0.05)^-1/2 (loss units change; steps/wall only).
//! A width scan (width x0.5/x2 start variants) runs on ALL panel cases
//! for the per-equation subclass verdict. 2X CRITERION: a lever wins 2x on a subclass (equation) if the median
//! per-case speedup (base wall / lever wall, both gate-passing at 25 ms)
//! >= 2 with no gate losses vs base; a rescue (base gate N -> lever Y)
//! is reported separately and never averaged into a speedup. Negative
//! ceiling: oracle speedup < 2 on the worst cases bounds every
//! start-based lever (oracle start is the best achievable start).
//!
//! Run: cargo run --release --offline --features lininit \
//!   --manifest-path bench/trigexplore/fitbench/Cargo.toml --bin stringerprof
//! Env: STRINGERPROF_REPS, STRINGERPROF_LEVER_REPS, STRINGERPROF_LONG_MS,
//!      STRINGERPROF_NPZ, STRINGERPROF_DIR, STRINGERPROF_ONLY (substring
//!      filter on panel id), STRINGERPROF_SKIP_SECONDARY=1.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use symbfitrs::problem::Problem;
use symbfitrs::{compile, Data, FitOptions, FitResult, Model};

const PI: f64 = std::f64::consts::PI;
const TAU: f64 = std::f64::consts::TAU;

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
// Minimal reader for numpy .npz (zip of deflate/stored .npy members).
// Bit-level inflate (RFC 1951) with canonical Huffman decoding.

struct Bits<'a> {
    d: &'a [u8],
    pos: usize, // bit position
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

/// Read an .npz (zip64, local headers) into (name, raw-member-bytes).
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
        // zip64 extra field (id 0x0001): usize then csize for 0xFFFFFFFF fields.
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

/// Parse a .npy member; returns (shape, data offset, descr).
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
// bench/suites/stringer2019.py EQUATIONS (params order preserved).

struct EqSpec {
    name: &'static str,
    params: &'static [&'static str],
    tmpl: &'static str,
    width_idx: &'static [usize], // width params for width_half/double (idea_35: empty, k handled)
}

const PIPE: &str = "3.14159265358979312e0"; // replaced at compile time below via format

fn eq_specs() -> Vec<EqSpec> {
    // Templates use token PI_LIT replaced by a formatted pi literal.
    let v: Vec<(&str, &[&str], &str, &[usize])> = vec![
        ("idea_148", &["b","a1","a2","m","s","r1","q1","kp","r2","q2","ko"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s)^2))*(1 + r1*tanh(wrap(theta-m)/s - q1)*(0.5 + 0.5*kp)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s)^2))*(1 + r2*tanh(wrap(theta-m-PI_LIT)/s - q2)*(0.5 + 0.5*ko))", &[4]),
        ("idea_125", &["b","a1","a2","m","s","r1","g1","r2","g2"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s)^2))*(1 + r1*sin(wrap(theta-m)/s) + g1*sin(2*wrap(theta-m)/s)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s)^2))*(1 + r2*sin(wrap(theta-m-PI_LIT)/s) + g2*sin(2*wrap(theta-m-PI_LIT)/s))", &[4]),
        ("paper", &["b","a1","a2","m","w1l","w1r","w2l","w2r","p1","p2","dlt"],
         "b + a1*exp(-0.5*((abs(wrap(theta-m))/(w1l + (w1r - w1l)*step(wrap(theta-m))))^p1)) + a2*exp(-0.5*((abs(wrap(theta-m-PI_LIT-dlt))/(w2l + (w2r - w2l)*step(wrap(theta-m-PI_LIT-dlt))))^p2))", &[4,5,6,7]),
        ("idea_88", &["b","a1","a2","mu1","mu2","s","c","q","h","phi"],
         "b + a1*exp(-0.5*((wrap(theta-mu1)/(s + c*tanh(wrap(theta-mu1)/q)))^2)) + a2*exp(-0.5*((wrap(theta-mu2)/(s + c*tanh(wrap(theta-mu2)/q)))^2)) + h*cos(theta-phi)", &[5]),
        ("double_gaussian", &["b","a1","a2","m","s"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s)^2)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s)^2))", &[4]),
        ("idea_35", &["b","a1","a2","m","k","r","s","h","phi"],
         "b + a1*exp(k*(cos(wrap(theta-m)) - 1))*(1 + r*tanh(wrap(theta-m)/s)) + a2*exp(k*(cos(wrap(theta-m-PI_LIT)) - 1))*(1 - r*tanh(wrap(theta-m-PI_LIT)/s)) + h*cos(theta-phi)", &[]),
        ("idea_132", &["b","c","h","A1","A2","m","d1","d2","w1","w2"],
         "b + c*cos(2*theta - h) + 4*A1/((exp(wrap(theta-m-d1)/w1) + exp(-wrap(theta-m-d1)/w1))^2) + 4*A2/((exp(wrap(theta-m-PI_LIT-d2)/w2) + exp(-wrap(theta-m-PI_LIT-d2)/w2))^2)", &[8,9]),
        ("idea_138", &["b","a1","a2","mu1","mu2","s","k","h","phi"],
         "b + a1*exp(-0.5*((wrap(theta-mu1)/(s*exp(k*sin(wrap(theta-mu1)))))^2)) + a2*exp(-0.5*((wrap(theta-mu2)/(s*exp(-k*sin(wrap(theta-mu2)))))^2)) + h*cos(theta-phi)", &[5]),
        ("idea_60", &["b","a1","a2","m","s1","s2","ar","mr","dr","sr"],
         "b + a1*exp(-0.5*((wrap(theta-m)/s1)^2)) + a2*exp(-0.5*((wrap(theta-m-PI_LIT)/s2)^2)) + ar*exp(-0.5*(((wrap(theta-mr) - dr)/sr)^2))", &[4,5,9]),
        ("idea_37", &["b","a1","a2","m","s","p","r","w","h","phi"],
         "b + a1/(1 + ((2*sin(abs(wrap(theta-m))/2)/s)^p))*(1 + r*tanh(sin(wrap(theta-m))/w)) + a2/(1 + ((2*sin(abs(wrap(theta-m-PI_LIT))/2)/s)^p))*(1 - r*tanh(sin(wrap(theta-m-PI_LIT))/w)) + h*cos(theta-phi)", &[4]),
    ];
    let _ = PIPE;
    v.into_iter()
        .map(|(name, params, tmpl, width_idx)| EqSpec { name, params, tmpl, width_idx })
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
    // nanmean of present bin means (empty bins -> that value, per python)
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
    // python argmax: first maximum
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
            // equation overrides (stringer2019.py:117-123)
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

// ----------------------------------------------------------------- problem

/// Timed panel (panel-v2.json `panel`, stringer subset): (equation, cell).
const PANEL: &[(&str, i64)] = &[
    ("double_gaussian", 2062), ("idea_132", 2062), ("idea_138", 2062),
    ("idea_132", 4160), ("idea_138", 4160), ("idea_60", 4160),
    ("double_gaussian", 5240), ("idea_132", 5240),
    ("double_gaussian", 8282), ("idea_60", 8282),
    ("double_gaussian", 9632), ("idea_132", 9632),
    ("double_gaussian", 9634), ("idea_132", 9634),
    ("idea_132", 10011),
    ("double_gaussian", 10323), ("idea_132", 10323), ("idea_60", 10323),
    ("double_gaussian", 11734), ("idea_132", 11734),
    ("double_gaussian", 17093), ("idea_132", 17093), ("idea_138", 17093),
    ("double_gaussian", 19953), ("idea_132", 19953), ("idea_138", 19953),
];

struct Prob {
    id: String,       // panel id, or sec:<eq>/cell<id>
    eq: String,
    eq_idx: usize,    // index into specs/models
    cell: i64,
    x: Vec<f64>,
    y: Vec<f64>,
    p0: Vec<f64>,     // suite estimate start
    loss0: f64,       // Rust MSE at p0 (= normalised initial loss, denom=1)
    target: f64,      // workload _suite target (Rust MSE units)
    lin: Vec<usize>,
    nonlin: Vec<usize>,
    mono: f64,        // adjacent-ascending fraction of x (shuffled ~0.5)
    m: usize,
    p: usize,
}

fn route(p: &Prob) -> &'static str {
    if p.lin.is_empty() {
        "Full"
    } else if p.nonlin.is_empty() {
        "Linear"
    } else {
        "Separable"
    }
}

fn sqnorm_applies(p: &Prob) -> bool {
    // square-normal feature (not in this build): iff LmFactor Jacobian square.
    match route(p) {
        "Full" => p.m == p.p,
        "Separable" => p.m == p.nonlin.len(),
        _ => false,
    }
}

// -------------------------------------------------------------- fit timing

#[derive(Clone)]
struct Rec {
    wall: f64,
    status: String,
    steps: usize,
    nfev: usize,
    loss: f64,
    params: Vec<f64>,
    gate: bool,
}

fn opts_for(budget_ms: f64, linear_init: bool) -> FitOptions {
    #[cfg(feature = "lininit")]
    {
        FitOptions { budget_ms, linear_init, ..Default::default() }
    }
    #[cfg(not(feature = "lininit"))]
    {
        let _ = linear_init;
        FitOptions { budget_ms, ..Default::default() }
    }
}

fn run_med(
    model: &Model,
    p: &Prob,
    p0: &[f64],
    budget_ms: f64,
    reps: usize,
    linear_init: bool,
    w: Option<&[f64]>,
) -> Rec {
    let opts = opts_for(budget_ms, linear_init);
    let mut timed: Vec<(f64, FitResult)> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let data = Data {
            x: vec![p.x.clone()],
            y: p.y.clone(),
            w: w.map(|w| w.to_vec()),
            p0: Some(p0.to_vec()),
        };
        let t0 = Instant::now();
        let r = model
            .fit(data, &opts)
            .unwrap_or_else(|e| panic!("{} fit: {e}", p.id));
        timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
    }
    timed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (_wall, r) = &timed[timed.len() / 2];
    // workload.solved(): valid + status!=failure + loss<=target (truth=None).
    // NOTE: deadline with loss<=target passes solved(); status shown separately.
    let gate = r.loss.is_finite()
        && r.loss <= p.target
        && r.params.iter().all(|v| v.is_finite())
        && r.status != "failure";
    Rec {
        wall: median(&timed.iter().map(|t| t.0).collect::<Vec<_>>()),
        status: r.status.to_string(),
        steps: r.steps,
        nfev: r.nfev,
        loss: r.loss,
        params: r.params.clone(),
        gate,
    }
}

fn same_trajectory(a: &Rec, b: &Rec) -> bool {
    a.steps == b.steps && a.nfev == b.nfev && a.params == b.params && a.status == b.status
}

fn rescue(base: &Rec, r: &Rec) -> &'static str {
    if !base.gate && r.gate {
        " RESCUE"
    } else if base.gate && !r.gate {
        " LOSES-GATE"
    } else {
        ""
    }
}

fn class_of(r: &Rec, bin_best: f64) -> &'static str {
    let ratio = if bin_best > 0.0 && bin_best.is_finite() {
        r.loss / bin_best
    } else {
        f64::INFINITY
    };
    if r.status == "failure" {
        "failure"
    } else if r.status == "deadline" {
        "deadline"
    } else if !r.gate || ratio > 1.10 {
        "wrong-basin"
    } else if r.steps >= 100 {
        "crawl"
    } else {
        "comfortable"
    }
}

// ------------------------------------------------------------------- data

fn find_npz() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("STRINGERPROF_NPZ") {
        cands.push(PathBuf::from(v));
    }
    if let Ok(v) = std::env::var("STRINGERPROF_DIR") {
        cands.push(PathBuf::from(v).join("gratings.npz"));
    }
    cands.push(PathBuf::from("data/external/stringer2019/gratings.npz"));
    cands.push(PathBuf::from("bench/fixtures/stringer2019.npz"));
    cands.into_iter().find(|p| p.exists())
}

struct DataSet {
    x: Vec<f64>, // row-major (n_cells, m)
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
            .unwrap_or_else(|| panic!("{name} missing from npz; members: {:?}", members.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>()))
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

struct ProfRec {
    idx: usize,       // index into probs (panel)
    r25: Rec,
    rlong: Rec,
    bin_best: f64,
}

fn main() {
    let reps: usize = std::env::var("STRINGERPROF_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let lever_reps: usize = std::env::var("STRINGERPROF_LEVER_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let long_ms: f64 = std::env::var("STRINGERPROF_LONG_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(500.0);
    let only: Vec<String> = std::env::var("STRINGERPROF_ONLY")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let skip_secondary = std::env::var_os("STRINGERPROF_SKIP_SECONDARY").is_some();

    let mode_lin = cfg!(feature = "lininit");
    let mode_sq = cfg!(feature = "sqnorm");
    println!("== stringerprof: Stringer2019 timed-panel profile (26 cases) + 2x-lever hunt ==");
    println!("build: lininit={mode_lin} sqnorm={mode_sq} (spectral driver unused: no freq params, shuffled x)");
    println!("reps={reps} (profile @25ms), lever_reps={lever_reps}, long_ref={long_ms}ms 1 rep");
    println!("gate: workload.solved() loss<=target (target=(0.8*L0+slack)*1.0, denom=1 mse, weights=None, truth=None); status shown separately");

    let Some(npz) = find_npz() else {
        eprintln!(
            "stringerprof: BLOCKER: stringer2019.npz not found. Looked in $STRINGERPROF_NPZ, \
             $STRINGERPROF_DIR/gratings.npz, data/external/stringer2019/gratings.npz, \
             bench/fixtures/stringer2019.npz. Restore with:\n\
             \x20 uv run --no-sync python -m bench.prepare stringer2019\n\
             (copies bench/fixtures/stringer2019.npz to data/external/stringer2019/gratings.npz)."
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
    // DATA CHECK vs numpy (cell2062 row): y scaled to norm 100 => sum y^2 = 10000.
    {
        let row = ds
            .cell_ids
            .iter()
            .position(|&c| c == 2062)
            .expect("cell2062 present");
        let xr = row_of(&ds.x, ds.m, row);
        let yr = row_of(&ds.y, ds.m, row);
        let ss: f64 = yr.iter().map(|v| v * v).sum();
        println!(
            "DATA CHECK cell2062 row={row} x[0..3]={:?} y[0..3]={:?} sum(y^2)={ss:.6} (expect 10000)",
            &xr[..3],
            &yr[..3]
        );
    }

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

    let build_prob = |eq: &str, cell: i64, id: String| -> Prob {
        let eq_idx = eq_index[eq];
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
        let (lin, nonlin, loss0) = {
            let mut prob = Problem::new(model, vec![x.clone()], y.clone(), None)
                .unwrap_or_else(|e| panic!("{id} bind: {e}"));
            let mut buf = vec![0.0; prob.m];
            let sse = prob.residual(&p0, &mut buf);
            (prob.lin.clone(), prob.nonlin.clone(), prob.loss(sse))
        };
        // workload._suite arithmetic, non-mgh branch; ref_loss=None.
        let denom = 1.0f64; // loss_norm=mse
        let initial_loss = loss0 / denom;
        let reference = 0.8 * initial_loss;
        let slack = 1e-8 * reference.abs().max(1e-8);
        let target = (reference + slack) * denom;
        let mono = (1..x.len()).filter(|&i| x[i] >= x[i - 1]).count() as f64
            / (x.len() - 1) as f64;
        Prob {
            id,
            eq: eq.to_string(),
            eq_idx,
            cell,
            x,
            y,
            p0,
            loss0,
            target,
            lin,
            nonlin,
            mono,
            m: ds.m,
            p: spec.params.len(),
        }
    };

    let mut probs: Vec<Prob> = Vec::new();
    for &(eq, cell) in PANEL {
        let id = format!("stringer2019/{eq}/cell{cell}/estimate");
        if !only.is_empty() && !only.iter().any(|f| id.contains(f.as_str())) {
            continue;
        }
        probs.push(build_prob(eq, cell, id));
    }
    println!("panel cases loaded: {} ({} expected)\n", probs.len(), PANEL.len());
    if probs.is_empty() {
        println!("no panel cases matched STRINGERPROF_ONLY");
        return;
    }

    // Warmup: one untimed fit per model (tape binding / code paths).
    {
        let mut seen = std::collections::HashSet::new();
        for p in &probs {
            if seen.insert(p.eq_idx) {
                let _ = run_med(&models[p.eq_idx], p, &p.p0, 25.0, 1, false, None);
            }
        }
    }

    // ---- profile at 25 ms + long reference
    println!("== PROFILE (25 ms, {reps} reps, median-wall record; long {long_ms:.0}ms 1 rep sets bin_best) ==");
    let mut prof: Vec<ProfRec> = Vec::new();
    for (idx, p) in probs.iter().enumerate() {
        let model = &models[p.eq_idx];
        let r25 = run_med(model, p, &p.p0, 25.0, reps, false, None);
        let rlong = run_med(model, p, &p.p0, long_ms, 1, false, None);
        let bin_best = r25.loss.min(rlong.loss);
        let ratio = if bin_best > 0.0 { r25.loss / bin_best } else { f64::NAN };
        let cls = class_of(&r25, bin_best);
        let ustep = if r25.steps > 0 { r25.wall / r25.steps as f64 } else { f64::NAN };
        println!(
            "{:<48} p={} {} lin={:?} L0={:.6} target={:.6} binbest={:.6e} ratio={:.4} class={}",
            p.id, p.p, route(p), p.lin, p.loss0, p.target, bin_best, ratio, cls
        );
        println!(
            "   25ms: wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss {:10.6e} gate {} | {:.4} ms/step",
            r25.wall, r25.status, r25.steps, r25.nfev, r25.loss, if r25.gate { "Y" } else { "N" }, ustep
        );
        println!(
            "   long: wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss {:10.6e} gate {}",
            rlong.wall, rlong.status, rlong.steps, rlong.nfev, rlong.loss, if rlong.gate { "Y" } else { "N" }
        );
        prof.push(ProfRec { idx, r25, rlong, bin_best });
    }

    let g25 = prof.iter().filter(|r| r.r25.gate).count();
    let dl25 = prof.iter().filter(|r| r.r25.status == "deadline").count();
    println!("\nSUMMARY profile: gate@25ms {g25}/{} deadline@25ms {}", prof.len(), dl25);
    // per-class counts + per-equation aggregates
    for cls in ["comfortable", "crawl", "wrong-basin", "deadline", "failure"] {
        let n = prof.iter().filter(|r| class_of(&r.r25, r.bin_best) == cls).count();
        if n > 0 {
            println!("  class {cls}: {n}");
        }
    }
    println!("-- per-equation (panel cases only) --");
    for spec in specs.iter() {
        let sel: Vec<&ProfRec> = prof
            .iter()
            .filter(|r| probs[r.idx].eq == spec.name)
            .collect();
        if sel.is_empty() {
            continue;
        }
        let walls: Vec<f64> = sel.iter().map(|r| r.r25.wall).collect();
        let steps: Vec<f64> = sel.iter().map(|r| r.r25.steps as f64).collect();
        let ratios: Vec<f64> = sel
            .iter()
            .map(|r| if r.bin_best > 0.0 { r.r25.loss / r.bin_best } else { f64::NAN })
            .collect();
        let tot: f64 = walls.iter().sum();
        println!(
            "  {:<18} n={} gate {}/{} medwall {:8.3}ms maxwall {:8.3} total {:8.3} medsteps {:>6.0} maxsteps {:>5} medratio {:.4} maxratio {:.4} deadline {}",
            spec.name,
            sel.len(),
            sel.iter().filter(|r| r.r25.gate).count(),
            sel.len(),
            median(&walls),
            walls.iter().cloned().fold(0.0f64, f64::max),
            tot,
            median(&steps),
            steps.iter().cloned().fold(0.0f64, f64::max) as usize,
            median(&ratios),
            ratios.iter().cloned().fold(0.0f64, f64::max),
            sel.iter().filter(|r| r.r25.status == "deadline").count(),
        );
    }

    // ---- ranking by wall and by steps
    let mut by_wall: Vec<usize> = (0..prof.len()).collect();
    by_wall.sort_by(|&a, &b| {
        prof[b]
            .r25
            .wall
            .partial_cmp(&prof[a].r25.wall)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    println!("\n== RANKING by wall desc (25 ms) ==");
    for (rank, &k) in by_wall.iter().enumerate() {
        let r = &prof[k];
        let p = &probs[r.idx];
        println!(
            "  {:>2}. {:<48} wall {:8.3}ms steps {:>5} {:<10} gate {} ratio {:.4} class {}",
            rank + 1,
            p.id,
            r.r25.wall,
            r.r25.steps,
            r.r25.status,
            if r.r25.gate { "Y" } else { "N" },
            if r.bin_best > 0.0 { r.r25.loss / r.bin_best } else { f64::NAN },
            class_of(&r.r25, r.bin_best),
        );
    }
    let mut by_steps: Vec<usize> = (0..prof.len()).collect();
    by_steps.sort_by(|&a, &b| prof[b].r25.steps.cmp(&prof[a].r25.steps));
    println!("== RANKING by steps desc (25 ms, top 8) ==");
    for (rank, &k) in by_steps.iter().take(8).enumerate() {
        let r = &prof[k];
        let p = &probs[r.idx];
        println!(
            "  {:>2}. {:<48} steps {:>5} wall {:8.3}ms {:<10} gate {}",
            rank + 1, p.id, r.r25.steps, r.r25.wall, r.r25.status, if r.r25.gate { "Y" } else { "N" }
        );
    }

    // ---- worst-5 levers
    let mut worst_order: Vec<usize> = (0..prof.len()).collect();
    worst_order.sort_by(|&a, &b| {
        let (ra, rb) = (&prof[a], &prof[b]);
        let fa = (!ra.r25.gate) as u8;
        let fb = (!rb.r25.gate) as u8;
        let ratio_a = if ra.bin_best > 0.0 { ra.r25.loss / ra.bin_best } else { 1.0 };
        let ratio_b = if rb.bin_best > 0.0 { rb.r25.loss / rb.bin_best } else { 1.0 };
        fb.cmp(&fa)
            .then(ratio_b.partial_cmp(&ratio_a).unwrap_or(std::cmp::Ordering::Equal))
            .then(ra.r25.wall.partial_cmp(&rb.r25.wall).unwrap_or(std::cmp::Ordering::Equal).reverse())
    });
    let worst_prof: Vec<usize> = worst_order.iter().take(5).copied().collect();

    println!("\n== LEVERS on worst 5 (gate-fail desc, ratio desc, wall desc; 25 ms, {lever_reps} reps) ==");
    // per-case lever speedups for the subclass summary: (eq, label, speedup, base_gate, lev_gate)
    let mut lever_rows: Vec<(String, String, f64, bool, bool)> = Vec::new();
    for &pk in &worst_prof {
        let pr = &prof[pk];
        let p = &probs[pr.idx];
        let model = &models[p.eq_idx];
        let spec = &specs[p.eq_idx];
        let ustep = if pr.r25.steps > 0 {
            pr.r25.wall / pr.r25.steps as f64
        } else {
            f64::NAN
        };
        println!(
            "-- {} p={} route={} lin={:?} nonlin={:?} m={} sqnorm_square={} mono={:.3} binbest={:.6e} L0={:.6} target={:.6}",
            p.id, p.p, route(p), p.lin, p.nonlin, p.m, sqnorm_applies(p), p.mono, pr.bin_best, p.loss0, p.target
        );
        println!(
            "   params={:?} expr={}",
            spec.params,
            expr_for(spec)
        );
        println!(
            "   profile25: wall {:.3}ms {} steps {} nfev {} loss {:.6e} gate {} class {} ({:.4} ms/step)",
            pr.r25.wall, pr.r25.status, pr.r25.steps, pr.r25.nfev, pr.r25.loss,
            if pr.r25.gate { "Y" } else { "N" }, class_of(&pr.r25, pr.bin_best), ustep
        );
        println!(
            "   long{long_ms:.0}ms: wall {:.3}ms {} steps {} nfev {} loss {:.6e} gate {}",
            pr.rlong.wall, pr.rlong.status, pr.rlong.steps, pr.rlong.nfev, pr.rlong.loss,
            if pr.rlong.gate { "Y" } else { "N" }
        );
        println!("   p0 (suite estimate)={:?}", p.p0);
        println!("   oracle (long-run params)={:?}", pr.rlong.params);

        let base = run_med(model, p, &p.p0, 25.0, lever_reps, false, None);
        println!(
            "   base      : wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss {:10.6e} gate {}",
            base.wall, base.status, base.steps, base.nfev, base.loss, if base.gate { "Y" } else { "N" }
        );
        let mut record = |label: &str, r: &Rec, extra: &str| {
            let sp = base.wall / r.wall.max(1e-9);
            println!(
                "   {:<9} : wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss {:10.6e} gate {} | vs base {:.2}x{} {}",
                label, r.wall, r.status, r.steps, r.nfev, r.loss,
                if r.gate { "Y" } else { "N" }, sp, rescue(&base, r), extra
            );
            lever_rows.push((p.eq.clone(), label.to_string(), sp, base.gate, r.gate));
        };
        // (a) lin-init
        if mode_lin {
            let r = run_med(model, p, &p.p0, 25.0, lever_reps, true, None);
            let ident = same_trajectory(&base, &r);
            record("lininit", &r, &format!("identical-trajectory={ident} (driver gates p>=16; here p={})", p.p));
        } else {
            println!("   lininit   n/a (build without --features lininit)");
        }
        // (b) spectral note
        println!(
            "   spectral  n/a: no frequency/rate params in {} (phi/h are phases); x shuffled mono={:.3} (uniform grid required), p={} in spectral window but nothing to estimate",
            p.eq, p.mono, p.p
        );
        // (c) square-normal note
        println!(
            "   sqnorm    n/a: m={} vs p={} / #nonlin={} -> tall Jacobian (square-normal feature {})",
            p.m, p.p, p.nonlin.len(),
            if sqnorm_applies(p) { "would apply" } else { "never applies here" }
        );
        // (d) start variants
        for v in 0..3u64 {
            // fixed seeds: documented deterministic formula
            let mut rng = Rng(
                0x5354_5200u64
                    ^ (p.cell as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ ((p.eq_idx as u64 + 1) << 40)
                    ^ ((v + 1).wrapping_mul(0x2545_f491_4f6c_dd1d)),
            );
            let q: Vec<f64> = p
                .p0
                .iter()
                .map(|&t| t + 0.5 * t.abs().max(0.1) * rng.normal())
                .collect();
            let label = format!("pert{v}");
            let r = run_med(model, p, &q, 25.0, lever_reps, false, None);
            record(&label, &r, &format!("seed-v{v} pert=0.5*max(|th0|,0.1)*N(0,1)"));
        }
        for (label, f) in [("width_half", 0.5f64), ("width_double", 2.0f64)] {
            let mut q = p.p0.clone();
            if p.eq == "idea_35" {
                // width ~ 1/sqrt(k): scale k by 1/f^2
                let ki = spec.params.iter().position(|n| *n == "k").unwrap();
                q[ki] *= 1.0 / (f * f);
            } else {
                for &wi in spec.width_idx {
                    q[wi] *= f;
                }
            }
            let r = run_med(model, p, &q, 25.0, lever_reps, false, None);
            record(label, &r, &format!("width x{f}"));
        }
        // oracle ceiling (diagnostic, not deployable)
        {
            let r = run_med(model, p, &pr.rlong.params, 25.0, lever_reps, false, None);
            record("oracle", &r, "DIAGNOSTIC ceiling: long-run params as start");
        }
        // (f) weights sensitivity (non-gate diagnostics)
        {
            let w1 = vec![1.0f64; p.m];
            let r = run_med(model, p, &p.p0, 25.0, lever_reps, false, Some(&w1));
            record("w_ones", &r, &format!("identical={}", same_trajectory(&base, &r)));
            let winv: Vec<f64> = p.y.iter().map(|v| (v.abs() + 0.05).powf(-0.5)).collect();
            let r = run_med(model, p, &p.p0, 25.0, lever_reps, false, Some(&winv));
            record("w_invsqrt", &r, "DIAG-NON-GATE: w=(|y|+0.05)^-1/2, loss units differ");
        }
    }

    // ---- subclass (per-equation) lever summary over the worst-5 cases
    println!("\n== LEVER SUMMARY on worst-5 cases (per-case speedup vs base @25ms; rescues not averaged) ==");
    for label in ["lininit", "pert0", "pert1", "pert2", "width_half", "width_double", "oracle", "w_ones", "w_invsqrt"] {
        let sel: Vec<&(String, String, f64, bool, bool)> =
            lever_rows.iter().filter(|r| r.1 == label).collect();
        if sel.is_empty() {
            continue;
        }
        let med_sp = median(&sel.iter().map(|r| r.2).collect::<Vec<_>>());
        let rescues = sel.iter().filter(|r| !r.3 && r.4).count();
        let losses = sel.iter().filter(|r| r.3 && !r.4).count();
        let both: Vec<f64> = sel.iter().filter(|r| r.3 && r.4).map(|r| r.2).collect();
        let med_both = if both.is_empty() { f64::NAN } else { median(&both) };
        println!(
            "  {:<12} n={} median-speedup(all) {:.2}x median-speedup(both-gate n={}) {:.2}x rescues {} gate-losses {}",
            label, sel.len(), med_sp, both.len(), med_both, rescues, losses
        );
    }
    println!("  (oracle median-speedup is the start-quality ceiling on these cases; <2x => no start lever reaches 2x here)");

    // ---- width scan on ALL panel cases (per-equation subclass verdict for (d))
    // The suite start fixes every width at s=0.5 (w=0.3 for idea_132) regardless
    // of the cell; width_half/double test whether that fixed width is the
    // bottleneck, per equation, at profile reps vs the profile base.
    println!("\n== WIDTH SCAN all panel cases (width x0.5 / x2 vs profile base @{reps} reps) ==");
    let mut scan_rows: Vec<(String, String, f64, bool, bool)> = Vec::new();
    for pr in &prof {
        let p = &probs[pr.idx];
        let model = &models[p.eq_idx];
        let spec = &specs[p.eq_idx];
        for (label, f) in [("width_half", 0.5f64), ("width_double", 2.0f64)] {
            let mut q = p.p0.clone();
            if p.eq == "idea_35" {
                let ki = spec.params.iter().position(|n| *n == "k").unwrap();
                q[ki] *= 1.0 / (f * f);
            } else {
                for &wi in spec.width_idx {
                    q[wi] *= f;
                }
            }
            let r = run_med(model, p, &q, 25.0, reps, false, None);
            let sp = pr.r25.wall / r.wall.max(1e-9);
            println!(
                "  {:<48} {:<13} wall {:8.3}ms {:<10} steps {:>5} loss {:10.6e} gate {} | vs base {:.2}x{}",
                p.id, label, r.wall, r.status, r.steps, r.loss,
                if r.gate { "Y" } else { "N" }, sp, rescue(&pr.r25, &r)
            );
            scan_rows.push((p.eq.clone(), label.to_string(), sp, pr.r25.gate, r.gate));
        }
    }
    println!("-- width scan per-equation summary (both-gate median speedup is the 2x statistic) --");
    for spec in specs.iter() {
        for label in ["width_half", "width_double"] {
            let sel: Vec<&(String, String, f64, bool, bool)> = scan_rows
                .iter()
                .filter(|r| r.0 == spec.name && r.1 == label)
                .collect();
            if sel.is_empty() {
                continue;
            }
            let both: Vec<f64> = sel.iter().filter(|r| r.3 && r.4).map(|r| r.2).collect();
            let med = if both.is_empty() { f64::NAN } else { median(&both) };
            let rescues = sel.iter().filter(|r| !r.3 && r.4).count();
            let losses = sel.iter().filter(|r| r.3 && !r.4).count();
            println!(
                "  {:<18} {:<13} n={} both-gate-median {:.2}x (n={}) rescues {} gate-losses {}",
                spec.name, label, sel.len(), med, both.len(), rescues, losses
            );
        }
    }

    // ---- secondary: other equations on two panel cells (context, not panel)
    if !skip_secondary {
        let panel_eqs: Vec<&str> = PANEL.iter().map(|(e, _)| *e).collect();
        let other: Vec<usize> = specs
            .iter()
            .enumerate()
            .filter(|(_, s)| !panel_eqs.contains(&s.name))
            .map(|(i, _)| i)
            .collect();
        println!("\n== SECONDARY (not timed panel): other equations x cells 2062,4160 @25ms, {reps} reps ==");
        for &ei in &other {
            let spec = &specs[ei];
            for &cell in &[2062i64, 4160] {
                let id = format!("sec:{}/cell{cell}", spec.name);
                let p = build_prob(spec.name, cell, id);
                let r = run_med(&models[ei], &p, &p.p0, 25.0, reps, false, None);
                println!(
                    "{:<32} p={} {} lin={:?} wall {:8.3}ms {:<10} steps {:>5} nfev {:>6} loss {:10.6e} L0={:.6} target={:.6} gate {}",
                    p.id, p.p, route(&p), p.lin, r.wall, r.status, r.steps, r.nfev, r.loss, p.loss0, p.target,
                    if r.gate { "Y" } else { "N" }
                );
            }
        }
    }
    println!("\nDONE stringerprof");
}
