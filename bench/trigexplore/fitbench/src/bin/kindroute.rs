//! Cheap kind-routing for the spectral start: threshold justification,
//! estimator cost, and driver-level fit A/B (base vs routed-spectral,
//! plus an old-order ESPRIT-first emulation with the estimator charge
//! added, exactly as the pre-routing driver paid it).
//!
//! Build with `--features spectralinit` so the library routing
//! (`spectral::spectral_estimate` / `spectral::exp_like`, used by the
//! driver block in `src/driver.rs`) is exercised through `model.fit`.
//!
//! Sections:
//!  A. Shape statistics (sign changes after a median-of-ends baseline,
//!     direction changes, library `exp_like`) for suite-like sin
//!     mixtures (m=24..128) and exp mixtures (m=24..64), plus phased-sin
//!     and mixed-sign-exp robustness variants and the real NIST
//!     Lanczos1-3. This is the measured justification for the routing
//!     thresholds in `src/constants.rs`.
//!  B. Estimator cost (batch median per call, us): ESPRIT-first old
//!     order vs routed estimate on exp and sin data.
//!  C. Driver-level fits: NIST Lanczos1-3 x start1/start2 (6 cases) and
//!     synthetic exp mixtures m=24..64, budget 25 ms, median wall over
//!     reps; estimator time is inside the driver wall for base/routed
//!     arms (the old-order arm adds batch-median estimator charges to
//!     its fit wall). Gate: loss <= certified/truth target (workload.py
//!     arithmetic) AND best-permutation param err <= 1e-4.
//!  D. Sin-mixture no-regression: p=2 (k=1) and p=8 (k=4) suite cases --
//!     estimator equivalence (routed estimate must equal the plain
//!     ESPRIT estimate) and driver fit gate/wall base vs routed.
//!
//! Env: KINDROUTE_REPS (fit reps per case, default 15),
//! KINDROUTE_SEEDS (section-A seeds per cell, default 200),
//! KINDROUTE_FIT_SEEDS (synthetic fit seeds per m, default 4),
//! NISTPROF_DIR / data/external/nist.

#[cfg(feature = "spectralinit")]
fn main() {
    imp::main();
}

#[cfg(not(feature = "spectralinit"))]
fn main() {
    println!("kindroute needs the library spectral-init feature: build with --features spectralinit");
}

#[cfg(feature = "spectralinit")]
#[allow(dead_code)]
mod imp {
    use std::time::Instant;

    use symbfitrs::spectral::{direction_changes, exp_like, sign_changes_after_ends_median};
    use symbfitrs::{compile, Data, FitOptions, Model};

    use symbfitrs::spectral as Spec;

    // ------------------------------------------------------------ utils

    fn median(v: &[f64]) -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = s.len();
        if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
    }

    fn frac(v: &[bool]) -> f64 {
        if v.is_empty() { 0.0 } else { v.iter().filter(|&&b| b).count() as f64 / v.len() as f64 }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next()
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.next().max(1e-300);
            let u2 = self.next();
            (-2.0 * std::f64::consts::PI * u2).cos() * (-2.0 * u1.ln()).sqrt()
        }
    }

    fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64).collect()
    }

    /// Batch-timed median per-call cost (us): 5 batches of 200 calls.
    fn est_cost_us<F: FnMut() -> Option<Vec<f64>>>(mut f: F) -> f64 {
        for _ in 0..20 {
            std::hint::black_box(f().map(|v| v.iter().sum::<f64>()));
        }
        let mut per = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut acc = 0.0;
            for _ in 0..200 {
                if let Some(v) = f() {
                    acc += v.iter().sum::<f64>();
                }
            }
            std::hint::black_box(acc);
            per.push(t0.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
        median(&per)
    }

    // ------------------------------------------------- shape generators
    // Suite-like parameters (windowsweep/main.rs generators): sin amps
    // +/-U[0.5,1.5], freqs stratified in [1, 4*pi]; exp amps U[0.5,1.5],
    // rates log-stratified in [0.3, 6]; x in [0, span].

    fn gen_sin(m: usize, k: usize, seed: u64, span: f64, with_const: bool, phased: bool) -> Vec<f64> {
        let x = linspace(m, 0.0, span);
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let c = if with_const { rng.range(-0.5, 0.5) } else { 0.0 };
        let mut y = vec![c; m];
        for i in 0..k {
            let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
            let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
            let ph = if phased { rng.range(-std::f64::consts::PI, std::f64::consts::PI) } else { 0.0 };
            for (j, &xi) in x.iter().enumerate() {
                y[j] += a * (b * xi + ph).sin();
            }
        }
        y
    }

    fn gen_exp(m: usize, k: usize, seed: u64, span: f64, with_const: bool, mixed: bool) -> Vec<f64> {
        let x = linspace(m, 0.0, span);
        let mut rng = Rng(seed.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) | 1);
        let c = if with_const { rng.range(-0.5, 0.5) } else { 0.0 };
        let mut y = vec![c; m];
        for i in 0..k {
            let mut a = rng.range(0.5, 1.5);
            if mixed && rng.next() < 0.5 {
                a = -a;
            }
            let b = (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / k as f64).exp();
            for (j, &xi) in x.iter().enumerate() {
                y[j] += a * (-b * xi).exp();
            }
        }
        y
    }

    struct ShapeRow {
        label: String,
        sc: Vec<usize>,
        ext: Vec<usize>,
        like: Vec<bool>,
    }

    fn shape_row(label: String, ys: &[(Vec<f64>, usize)]) -> ShapeRow {
        let mut r = ShapeRow { label, sc: Vec::new(), ext: Vec::new(), like: Vec::new() };
        for (y, k) in ys {
            r.sc.push(sign_changes_after_ends_median(y).unwrap_or(usize::MAX));
            r.ext.push(direction_changes(y).unwrap_or(usize::MAX));
            r.like.push(exp_like(y, *k));
        }
        r
    }

    fn print_shape(r: &ShapeRow) {
        let shape: Vec<bool> = r.sc.iter().zip(&r.ext).map(|(&s, &e)| s <= 2 && e <= 1).collect();
        println!(
            "{:<44} n={:<4} sc[min {} med {:.0} max {}] <=2 {:.3} | ext[min {} med {:.0} max {}] <=1 {:.3} | shape(sc<=2&ext<=1) {:.3} | exp_like(lib) {:.3}",
            r.label,
            r.sc.len(),
            r.sc.iter().min().copied().unwrap_or(0),
            median(&r.sc.iter().map(|&v| v as f64).collect::<Vec<_>>()),
            r.sc.iter().max().copied().unwrap_or(0),
            frac(&r.sc.iter().map(|&v| v <= 2).collect::<Vec<_>>()),
            r.ext.iter().min().copied().unwrap_or(0),
            median(&r.ext.iter().map(|&v| v as f64).collect::<Vec<_>>()),
            r.ext.iter().max().copied().unwrap_or(0),
            frac(&r.ext.iter().map(|&v| v <= 1).collect::<Vec<_>>()),
            frac(&shape),
            frac(&r.like),
        );
    }

    // ------------------------------------------------------------ NIST
    // Minimal single-predictor Lanczos parse (copied style from nistprof).

    fn scan_num(s: &[u8], mut i: usize) -> Option<(f64, usize)> {
        let start = i;
        if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
            i += 1;
        }
        let mut digits = 0usize;
        while i < s.len() && s[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
        if i < s.len() && s[i] == b'.' {
            i += 1;
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return None;
        }
        if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
            let mut j = i + 1;
            if j < s.len() && (s[j] == b'-' || s[j] == b'+') {
                j += 1;
            }
            let mut ed = 0usize;
            while j < s.len() && s[j].is_ascii_digit() {
                j += 1;
                ed += 1;
            }
            if ed > 0 {
                i = j;
            }
        }
        std::str::from_utf8(&s[start..i]).ok()?.parse::<f64>().ok().map(|v| (v, i))
    }

    struct NistProb {
        name: String,
        x: Vec<f64>,
        y: Vec<f64>,
        start1: Vec<f64>,
        start2: Vec<f64>,
        certified: Vec<f64>,
    }

    fn parse_lanczos(path: &std::path::Path, name: &str) -> NistProb {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let lines: Vec<&str> = text.lines().collect();
        let mut rows: Vec<(usize, [f64; 4])> = Vec::new();
        for line in &lines {
            let t = line.trim_start();
            if t.starts_with('b') {
                let b = t.as_bytes();
                let mut i = 1usize;
                let ds = i;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                if i > ds {
                    let idx: usize = t[ds..i].parse().unwrap_or(0);
                    let mut j = i;
                    while j < b.len() && b[j] == b' ' {
                        j += 1;
                    }
                    if j < b.len() && b[j] == b'=' {
                        j += 1;
                        while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                            j += 1;
                        }
                        let mut vals = [0.0f64; 4];
                        let mut ok = true;
                        for v in vals.iter_mut() {
                            match scan_num(b, j) {
                                Some((val, nj)) => {
                                    *v = val;
                                    j = nj;
                                    while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                                        j += 1;
                                    }
                                }
                                None => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            rows.push((idx, vals));
                        }
                    }
                }
            }
        }
        rows.sort_by_key(|r| r.0);
        let data_hdr = lines
            .iter()
            .rposition(|l| l.trim_start().starts_with("Data:"))
            .unwrap_or_else(|| panic!("{name}: no Data: header"));
        let cols_hdr: Vec<String> = lines[data_hdr]
            .split_once(':')
            .map(|(_, r)| r.split_whitespace().map(str::to_string).collect())
            .unwrap_or_default();
        let ycol = cols_hdr.iter().position(|c| c == "y").expect("y col");
        let xcol = cols_hdr.iter().position(|c| c == "x").expect("x col");
        let mut x = Vec::new();
        let mut y = Vec::new();
        for line in &lines[data_hdr + 1..] {
            if line.trim().is_empty() {
                continue;
            }
            let vals: Vec<f64> = line.split_whitespace().map(|t| t.parse().unwrap()).collect();
            y.push(vals[ycol]);
            x.push(vals[xcol]);
        }
        let take = |k: usize| rows.iter().map(|r| r.1[k]).collect::<Vec<f64>>();
        NistProb {
            name: name.to_string(),
            x,
            y,
            start1: take(0),
            start2: take(1),
            certified: take(2),
        }
    }

    fn find_nist_dir() -> Option<std::path::PathBuf> {
        let mut cands = Vec::new();
        if let Ok(d) = std::env::var("NISTPROF_DIR") {
            cands.push(std::path::PathBuf::from(d));
        }
        cands.push(std::path::PathBuf::from("data/external/nist"));
        cands.into_iter().find(|d| d.join("Lanczos1.dat").exists())
    }

    // -------------------------------------------------------- gate utils

    fn permutations(n: usize) -> Vec<Vec<usize>> {
        fn heap(a: &mut Vec<usize>, k: usize, out: &mut Vec<Vec<usize>>) {
            if k == 1 {
                out.push(a.clone());
                return;
            }
            for i in 0..k {
                heap(a, k - 1, out);
                if k % 2 == 1 {
                    a.swap(0, k - 1);
                } else {
                    a.swap(i, k - 1);
                }
            }
        }
        let mut a: Vec<usize> = (0..n).collect();
        let mut out = Vec::new();
        if n <= 1 {
            out.push(a);
        } else {
            heap(&mut a, n, &mut out);
        }
        out
    }

    /// All exchanges of the `k` (amp, rate/freq) pairs in `truth`; a
    /// trailing constant (index >= 2k) stays fixed.
    fn exchanged(truth: &[f64], k: usize) -> Vec<Vec<f64>> {
        let mut out = Vec::new();
        for ordering in permutations(k) {
            let mut values = truth.to_vec();
            for (j, &source) in ordering.iter().enumerate() {
                values[2 * j] = truth[2 * source];
                values[2 * j + 1] = truth[2 * source + 1];
            }
            out.push(values);
        }
        out
    }

    fn param_err(params: &[f64], targets: &[Vec<f64>]) -> f64 {
        if params.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        let mut best = f64::INFINITY;
        for t in targets {
            let e = params
                .iter()
                .zip(t.iter())
                .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                .fold(0.0f64, f64::max);
            best = best.min(e);
        }
        best
    }

    fn gate_target(model: &Model, x: &[f64], y: &[f64], certified: &[f64]) -> f64 {
        let mut prob = symbfitrs::problem::Problem::new(model, vec![x.to_vec()], y.to_vec(), None).expect("bind");
        let mut buf = vec![0.0; prob.m];
        let sse = prob.residual(certified, &mut buf);
        let ref_loss = prob.loss(sse);
        let m = y.len() as f64;
        let denom = (y.iter().map(|v| v * v).sum::<f64>() / m).max(1e-12);
        let ref_py = ref_loss / denom;
        let slack = 1e-8 * ref_py.abs().max(1e-8);
        (ref_py + slack) * denom
    }

    // ------------------------------------------------------------- fits

    struct FitRec {
        wall_ms: f64,
        steps: usize,
        loss: f64,
        perr: f64,
        gate: bool,
    }

    fn run_fit_med(
        model: &Model,
        x: &[f64],
        y: &[f64],
        p0: &[f64],
        opts: &FitOptions,
        reps: usize,
        target: f64,
        targets: &[Vec<f64>],
    ) -> FitRec {
        let mut timed = Vec::with_capacity(reps);
        for _ in 0..reps {
            let data = Data { x: vec![x.to_vec()], y: y.to_vec(), w: None, p0: Some(p0.to_vec()) };
            let t0 = Instant::now();
            let r = model.fit(data, opts).unwrap();
            timed.push((t0.elapsed().as_secs_f64() * 1e3, r));
        }
        let mut walls: Vec<f64> = timed.iter().map(|t| t.0).collect();
        walls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_wall = median(&walls);
        let rep = timed
            .iter()
            .min_by(|a, b| (a.0 - med_wall).abs().partial_cmp(&(b.0 - med_wall).abs()).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap()
            .1
            .clone();
        let perr = param_err(&rep.params, targets);
        let gate = rep.loss.is_finite() && rep.loss <= target && perr <= 1e-4;
        FitRec { wall_ms: med_wall, steps: rep.steps, loss: rep.loss, perr, gate }
    }

    #[derive(Default)]
    struct Agg {
        tot_base: f64,
        tot_arm: f64,
        ratios: Vec<f64>,
        gate_base: usize,
        gate_arm: usize,
        resc: usize,
        lost: usize,
        n: usize,
    }

    impl Agg {
        fn add(&mut self, base: &FitRec, arm: &FitRec) {
            self.tot_base += base.wall_ms;
            self.tot_arm += arm.wall_ms;
            self.ratios.push(base.wall_ms / arm.wall_ms.max(1e-9));
            self.gate_base += base.gate as usize;
            self.gate_arm += arm.gate as usize;
            self.resc += (!base.gate && arm.gate) as usize;
            self.lost += (base.gate && !arm.gate) as usize;
            self.n += 1;
        }
        fn show(&self, title: &str, arm_name: &str) {
            let n = self.ratios.len().max(1) as f64;
            let geo = (self.ratios.iter().map(|r| r.ln()).sum::<f64>() / n).exp();
            println!(
                "{title} [{arm_name}] n={} total-ratio {:.3}x median-ratio {:.3}x geomean {:.3}x gate {}/{} (base {}) rescues {} losses {} | tot base {:.4}ms arm {:.4}ms",
                self.n,
                self.tot_base / self.tot_arm.max(1e-9),
                median(&self.ratios),
                geo,
                self.gate_arm,
                self.n,
                self.gate_base,
                self.resc,
                self.lost,
                self.tot_base,
                self.tot_arm,
            );
        }
    }

    fn override_at(p0: &[f64], idx: &[usize], est: &[f64]) -> Vec<f64> {
        let mut q = p0.to_vec();
        for (&i, &v) in idx.iter().zip(est) {
            q[i] = v;
        }
        q
    }

    // --------------------------------------------------------- sections

    fn section_a(nseeds: u64, nist: &[NistProb]) {
        println!("== A. shape statistics (ends-median crossings / direction changes) ==");
        println!("   suite generators; shape = (sc<=2 && ext<=1); exp_like(lib) adds the k>=2 gate");
        // main suite variants, per (k, m)
        let variants: &[(&str, fn(usize, usize, u64) -> Vec<f64>)] = &[
            ("sin suite span1.0", |m, k, s| gen_sin(m, k, 1000 + s, 1.0, false, false)),
            ("exp suite span1.0", |m, k, s| gen_exp(m, k, 2000 + s, 1.0, false, false)),
        ];
        for &(label, mk) in variants {
            let is_sin = label.starts_with("sin");
            for &k in &[1usize, 2, 3, 4, 5] {
                for &m in &[24usize, 32, 64, 128] {
                    if !is_sin && m > 64 {
                        continue;
                    }
                    let ys: Vec<(Vec<f64>, usize)> = (0..nseeds).map(|s| (mk(m, k, s), k)).collect();
                    print_shape(&shape_row(format!("{label} k={k} m={m}"), &ys));
                }
            }
        }
        println!("-- pooled variants (all k=2..5 cells pooled) --");
        let mut pooled: Vec<(String, Vec<(Vec<f64>, usize)>)> = vec![
            ("sin+const span1.0".into(), Vec::new()),
            ("sin phased span1.0".into(), Vec::new()),
            ("sin suite span2.0".into(), Vec::new()),
            ("exp+const span1.0".into(), Vec::new()),
            ("exp mixed-sign span1.0".into(), Vec::new()),
            ("exp suite span1.15".into(), Vec::new()),
        ];
        for s in 0..nseeds / 2 {
            for &k in &[2usize, 3, 4, 5] {
                for &m in &[24usize, 64] {
                    pooled[0].1.push((gen_sin(m, k, 3000 + s, 1.0, true, false), k));
                    pooled[1].1.push((gen_sin(m, k, 4000 + s, 1.0, false, true), k));
                    pooled[2].1.push((gen_sin(m, k, 5000 + s, 2.0, false, false), k));
                    pooled[3].1.push((gen_exp(m, k, 6000 + s, 1.0, true, false), k));
                    pooled[4].1.push((gen_exp(m, k, 7000 + s, 1.0, false, true), k));
                    pooled[5].1.push((gen_exp(m, k, 8000 + s, 1.15, false, false), k));
                }
            }
        }
        for (label, ys) in &pooled {
            print_shape(&shape_row(format!("pooled {label} k=2..5 m=24,64"), ys));
        }
        if !nist.is_empty() {
            println!("-- real NIST Lanczos1-3 (k=3) --");
            for p in nist {
                let sc = sign_changes_after_ends_median(&p.y).unwrap_or(usize::MAX);
                let ext = direction_changes(&p.y).unwrap_or(usize::MAX);
                println!(
                    "{:<44} n={:<4} sc={} ext={} exp_like(k=3)={}",
                    format!("{} m={}", p.name, p.x.len()),
                    p.y.len(),
                    sc,
                    ext,
                    exp_like(&p.y, 3)
                );
            }
        }
        println!();
    }

    fn section_b(nist: &[NistProb]) {
        println!("== B. estimator cost (batch median per call, us) ==");
        let mut cases: Vec<(String, Vec<f64>, Vec<f64>, usize)> = Vec::new();
        if let Some(p) = nist.first() {
            cases.push((format!("{} m={} k=3 (exp)", p.name, p.x.len()), p.x.clone(), p.y.clone(), 3));
        }
        let x24 = linspace(24, 0.0, 1.15);
        let y24 = gen_exp(24, 3, 4242, 1.15, false, false);
        cases.push(("synth exp m=24 k=3".into(), x24, y24, 3));
        let x64 = linspace(64, 0.0, 1.0);
        cases.push(("synth exp m=64 k=3".into(), x64.clone(), gen_exp(64, 3, 5151, 1.0, false, false), 3));
        cases.push(("synth sin m=64 k=4".into(), x64.clone(), gen_sin(64, 4, 6161, 1.0, false, false), 4));
        cases.push(("synth sin m=128 k=4".into(), linspace(128, 0.0, 1.0), gen_sin(128, 4, 7171, 1.0, false, false), 4));
        for (label, x, y, k) in &cases {
            let esp = Spec::esprit_frequencies(x, y, *k);
            let pro = Spec::prony_rates(x, y, *k);
            let routed = Spec::spectral_estimate(x, y, *k);
            let t_esp = est_cost_us(|| Spec::esprit_frequencies(x, y, *k));
            let t_pro = est_cost_us(|| Spec::prony_rates(x, y, *k));
            let t_old = if esp.is_some() { t_esp } else { t_esp + t_pro };
            let t_routed = est_cost_us(|| Spec::spectral_estimate(x, y, *k));
            println!(
                "{label}: exp_like={} esprit {} ({:.2} us, returns {}) | prony ({:.2} us) | OLD esp-first {:.2} us | ROUTED {:.2} us | routed==old-chain {}",
                exp_like(y, *k),
                if esp.is_some() { "Some" } else { "None" },
                t_esp,
                if esp.is_some() { "yes" } else { "no" },
                t_pro,
                t_old,
                t_routed,
                routed == esp.clone().or_else(|| pro.clone()),
            );
            println!("   esprit={esp:?} prony={pro:?} routed={routed:?}");
        }
        println!();
    }

    struct SynthExp {
        x: Vec<f64>,
        y: Vec<f64>,
        truth: Vec<f64>,
        p0_far: Vec<f64>,
        p0_near: Vec<f64>,
    }

    fn synth_exp_case(m: usize, seed: u64, exact_lanczos: bool) -> SynthExp {
        let x = linspace(m, 0.0, 1.15);
        let mut rng = Rng(seed);
        let (amps, rates): (Vec<f64>, Vec<f64>) = if exact_lanczos {
            (vec![0.0951, 0.8607, 1.5576], vec![1.0, 3.0, 5.0])
        } else {
            let amps: Vec<f64> = (0..3).map(|_| rng.range(0.5, 1.5)).collect();
            let rates: Vec<f64> = (0..3)
                .map(|i| (0.3f64.ln() + (6.0f64.ln() - 0.3f64.ln()) * (i as f64 + rng.next()) / 3.0).exp())
                .collect();
            (amps, rates)
        };
        let y: Vec<f64> = x.iter().map(|&xi| amps.iter().zip(&rates).map(|(&a, b)| a * (-b * xi).exp()).sum()).collect();
        let mut truth = Vec::new();
        for i in 0..3 {
            truth.push(amps[i]);
            truth.push(rates[i]);
        }
        let p0_far: Vec<f64> = (0..3).flat_map(|_| [rng.range(0.1, 1.8), rng.range(0.3, 7.6)]).collect();
        let p0_near: Vec<f64> = truth
            .iter()
            .enumerate()
            .map(|(j, &t)| t + 0.05 * (if j % 2 == 0 { 1.0 } else { 5.7 }) * rng.normal())
            .collect();
        SynthExp { x, y, truth, p0_far, p0_near }
    }

    fn section_c(nist: &[NistProb], reps: usize, fit_seeds: u64) {
        println!("== C. driver-level exp fits (25 ms budget, {reps} reps, median wall) ==");
        println!("   arms: base = no spectral_init | routed = driver spectral_init (kind-routed) | old = ESPRIT-first emulation (fit wall + measured estimator charge)");
        let base_opts = FitOptions { budget_ms: 25.0, ..Default::default() };

        // ---- NIST Lanczos1-3
        if !nist.is_empty() {
            let model = compile("b1*exp(-b2*x) + b3*exp(-b4*x) + b5*exp(-b6*x)", &["x".to_string()], None).unwrap();
            let idx = vec![1usize, 3, 5];
            let routed_opts = FitOptions { budget_ms: 25.0, spectral_init: Some(idx.clone()), ..Default::default() };
            let (mut agg_r, mut agg_o) = (Agg::default(), Agg::default());
            for p in nist {
                for (sn, start) in [("start1", &p.start1), ("start2", &p.start2)] {
                    let target = gate_target(&model, &p.x, &p.y, &p.certified);
                    let targets = exchanged(&p.certified, 3);
                    let base = run_fit_med(&model, &p.x, &p.y, start, &base_opts, reps, target, &targets);
                    let routed = run_fit_med(&model, &p.x, &p.y, start, &routed_opts, reps, target, &targets);
                    // old-order emulation
                    let esp = Spec::esprit_frequencies(&p.x, &p.y, 3);
                    let pro = Spec::prony_rates(&p.x, &p.y, 3);
                    let est_old = esp.clone().or_else(|| pro.clone());
                    let t_esp = est_cost_us(|| Spec::esprit_frequencies(&p.x, &p.y, 3));
                    let t_old = if esp.is_some() {
                        t_esp
                    } else {
                        t_esp + est_cost_us(|| Spec::prony_rates(&p.x, &p.y, 3))
                    };
                    let p0_old = match &est_old {
                        Some(r) => override_at(start, &idx, r),
                        None => start.clone(),
                    };
                    let mut old = run_fit_med(&model, &p.x, &p.y, &p0_old, &base_opts, reps, target, &targets);
                    old.wall_ms += t_old / 1e3;
                    println!(
                        "NIST {} {sn} m={}: base {:8.4}ms steps {:>3} loss {:.2e} gate {} | routed {:8.4}ms steps {:>3} loss {:.2e} gate {} (x{:.2}) | old-emul {:8.4}ms gate {}",
                        p.name,
                        p.x.len(),
                        base.wall_ms,
                        base.steps,
                        base.loss,
                        if base.gate { "Y" } else { "N" },
                        routed.wall_ms,
                        routed.steps,
                        routed.loss,
                        if routed.gate { "Y" } else { "N" },
                        base.wall_ms / routed.wall_ms.max(1e-9),
                        old.wall_ms,
                        if old.gate { "Y" } else { "N" },
                    );
                    agg_r.add(&base, &routed);
                    agg_o.add(&base, &old);
                }
            }
            agg_r.show("NIST Lanczos1-3 (6 cases) base vs routed", "routed");
            agg_o.show("NIST Lanczos1-3 (6 cases) base vs old-emul", "old");
            println!();
        }

        // ---- synthetic exp mixtures m=24..64
        let model = compile("a0*exp(-b0*x) + a1*exp(-b1*x) + a2*exp(-b2*x)", &["x".to_string()], None).unwrap();
        let idx = vec![1usize, 3, 5];
        let routed_opts = FitOptions { budget_ms: 25.0, spectral_init: Some(idx.clone()), ..Default::default() };
        let (mut agg_r, mut agg_o) = (Agg::default(), Agg::default());
        let mut by_m: Vec<(usize, Agg, Agg)> = Vec::new();
        for &m in &[24usize, 32, 48, 64] {
            let (mut am_r, mut am_o) = (Agg::default(), Agg::default());
            for seed in 201..201 + fit_seeds {
                for exact in [true, false] {
                    if exact && seed != 201 {
                        continue;
                    }
                    let c = synth_exp_case(m, seed, exact);
                    let target = gate_target(&model, &c.x, &c.y, &c.truth);
                    let targets = exchanged(&c.truth, 3);
                    let esp = Spec::esprit_frequencies(&c.x, &c.y, 3);
                    let pro = Spec::prony_rates(&c.x, &c.y, 3);
                    let est_old = esp.clone().or_else(|| pro.clone());
                    let t_esp = est_cost_us(|| Spec::esprit_frequencies(&c.x, &c.y, 3));
                    let t_old = if esp.is_some() {
                        t_esp
                    } else {
                        t_esp + est_cost_us(|| Spec::prony_rates(&c.x, &c.y, 3))
                    };
                    for p0 in [&c.p0_far, &c.p0_near] {
                        let base = run_fit_med(&model, &c.x, &c.y, p0, &base_opts, reps, target, &targets);
                        let routed = run_fit_med(&model, &c.x, &c.y, p0, &routed_opts, reps, target, &targets);
                        let p0_old = match &est_old {
                            Some(r) => override_at(p0, &idx, r),
                            None => p0.clone(),
                        };
                        let mut old = run_fit_med(&model, &c.x, &c.y, &p0_old, &base_opts, reps, target, &targets);
                        old.wall_ms += t_old / 1e3;
                        am_r.add(&base, &routed);
                        am_o.add(&base, &old);
                        agg_r.add(&base, &routed);
                        agg_o.add(&base, &old);
                    }
                }
            }
            am_r.show(&format!("synthetic exp m={m} base vs routed"), "routed");
            am_o.show(&format!("synthetic exp m={m} base vs old-emul"), "old");
            by_m.push((m, Agg::default(), Agg::default()));
            let _ = by_m;
        }
        agg_r.show("synthetic exp m=24..64 pooled base vs routed", "routed");
        agg_o.show("synthetic exp m=24..64 pooled base vs old-emul", "old");
        println!();
    }

    // ------------------------------------------------------- sin section

    struct SinCase {
        expr: String,
        x: Vec<f64>,
        y: Vec<f64>,
        p0: Vec<f64>,
        theta_true: Vec<f64>,
        k: usize,
        freq_idx: Vec<usize>,
    }

    /// Copied from main.rs/windowsweep `sin_mixture` (x in [0,1],
    /// m = max(64, 4p), odd p adds a trailing constant).
    fn sin_mixture(p: usize, near: bool, seed: u64) -> SinCase {
        let k = p / 2;
        let odd = p % 2 == 1;
        let m = 64.max(4 * p);
        let x = linspace(m, 0.0, 1.0);
        let mut rng = Rng(seed);
        let mut theta_true = Vec::new();
        let mut expr = String::new();
        for i in 0..k {
            let a = if rng.next() < 0.5 { -1.0 } else { 1.0 } * rng.range(0.5, 1.5);
            let b = 1.0 + (4.0 * std::f64::consts::PI - 1.0) * (i as f64 + rng.next()) / k as f64;
            theta_true.push(a);
            theta_true.push(b);
            if i > 0 {
                expr.push('+');
            }
            expr.push_str(&format!("a{i}*sin(b{i}*x)"));
        }
        if odd {
            theta_true.push(rng.range(-0.5, 0.5));
            if k > 0 {
                expr.push('+');
            }
            expr.push_str("c");
        }
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let mut s = if odd { *theta_true.last().unwrap() } else { 0.0 };
                for i in 0..k {
                    s += theta_true[2 * i] * (theta_true[2 * i + 1] * xi).sin();
                }
                s
            })
            .collect();
        let p0: Vec<f64> = if near {
            theta_true
                .iter()
                .enumerate()
                .map(|(j, &t)| {
                    let width = if j % 2 == 0 && !(odd && j == p - 1) {
                        3.0
                    } else if odd && j == p - 1 {
                        1.0
                    } else {
                        4.0 * std::f64::consts::PI - 1.0
                    };
                    t + 0.05 * width * rng.normal()
                })
                .collect()
        } else {
            theta_true
                .iter()
                .enumerate()
                .map(|(j, _)| {
                    if odd && j == p - 1 {
                        rng.range(-0.5, 0.5)
                    } else if j % 2 == 0 {
                        rng.range(-1.5, 1.5)
                    } else {
                        rng.range(1.0, 4.0 * std::f64::consts::PI)
                    }
                })
                .collect()
        };
        let freq_idx: Vec<usize> = (0..k).map(|i| 2 * i + 1).collect();
        SinCase { expr, x, y, p0, theta_true, k, freq_idx }
    }

    fn section_d(reps: usize) {
        println!("== D. sin-mixture no-regression (p=2 k=1, p=8 k=4; seeds 101..=110, near+far) ==");
        let base_opts = FitOptions { budget_ms: 25.0, ..Default::default() };
        for &p in &[2usize, 8] {
            let probe = sin_mixture(p, true, 101);
            let model = compile(&probe.expr, &["x".to_string()], None).unwrap();
            let k = probe.k;
            let idx = probe.freq_idx.clone();
            let routed_opts = FitOptions { budget_ms: 25.0, spectral_init: Some(idx.clone()), ..Default::default() };
            // estimator equivalence on unique (seed) data
            let (mut n_like, mut n_eq, mut n_prony_some, mut n_diff) = (0usize, 0usize, 0usize, 0usize);
            for seed in 101..=110u64 {
                let c = sin_mixture(p, true, seed);
                let esp = Spec::esprit_frequencies(&c.x, &c.y, k);
                let routed = Spec::spectral_estimate(&c.x, &c.y, k);
                if exp_like(&c.y, k) {
                    n_like += 1;
                }
                if Spec::prony_rates(&c.x, &c.y, k).is_some() {
                    n_prony_some += 1;
                }
                if routed == esp {
                    n_eq += 1;
                } else {
                    n_diff += 1;
                    println!("   DIFF p={p} seed={seed} exp_like={} esprit={esp:?} routed={routed:?}", exp_like(&c.y, k));
                }
            }
            println!(
                "p={p} k={k}: exp_like {n_like}/10 | routed==esprit {n_eq}/10 (diffs {n_diff}) | prony_rates would return Some on {n_prony_some}/10 (misroute hazard if unvalidated)"
            );
            // driver fits
            let mut agg = Agg::default();
            for seed in 101..=110u64 {
                for near in [true, false] {
                    let c = sin_mixture(p, near, seed);
                    assert_eq!(c.expr, probe.expr);
                    let target = gate_target(&model, &c.x, &c.y, &c.theta_true);
                    let targets = exchanged(&c.theta_true, k);
                    let base = run_fit_med(&model, &c.x, &c.y, &c.p0, &base_opts, reps, target, &targets);
                    let routed = run_fit_med(&model, &c.x, &c.y, &c.p0, &routed_opts, reps, target, &targets);
                    if base.gate && !routed.gate {
                        println!("   LOST p={p} seed={seed} near={near} base {} routed {}", base.loss, routed.loss);
                    }
                    agg.add(&base, &routed);
                }
            }
            agg.show(&format!("sin p={p} driver base vs routed"), "routed");
        }
        println!();
    }

    pub fn main() {
        let reps: usize = std::env::var("KINDROUTE_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
        let nseeds: u64 = std::env::var("KINDROUTE_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(200);
        let fit_seeds: u64 = std::env::var("KINDROUTE_FIT_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
        println!("== kindroute: exp-like routing (sign changes + direction changes) ==");
        let nist: Vec<NistProb> = match find_nist_dir() {
            Some(d) => ["Lanczos1", "Lanczos2", "Lanczos3"]
                .iter()
                .map(|n| parse_lanczos(&d.join(format!("{n}.dat")), n))
                .collect(),
            None => {
                println!("(NIST data not found: skipping real Lanczos cases)");
                Vec::new()
            }
        };
        section_a(nseeds, &nist);
        section_b(&nist);
        section_c(&nist, reps, fit_seeds);
        section_d(reps);
        println!("DONE kindroute");
    }
}
