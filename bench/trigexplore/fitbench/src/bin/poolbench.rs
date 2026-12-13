//! poolbench: batch-overhead measurement for `driver::fit_many` (public API only).
//!
//! Modes (arg 1, default `all`): `matrix | micro | proto | identity`.
//! Env `POOLBENCH_QUICK=1` cuts repetitions/subsets for smoke runs.
//!
//! `matrix` — for N in {20,100,1000}, p in {3,4}, m in {20,128}, budget in
//! {1,10} ms, threads in {1,2,4,8}: median batch wall of `fit_many`
//! (Expression jobs, the README `Pool.fit_many` shape) and of a
//! single-threaded loop of individual `CompiledModel::fit` calls (IND,
//! precompiled, includes a `Data` clone per job). Overhead shares are
//! derived in the report from these + `micro`.
//!
//! `micro` — spawn/no-op, spawn+return, mutex-slot, atomic-fetch,
//! compile-once, Data-clone and fit_many-preparation (HashMap dedup +
//! slot wrapping, replica) costs. Thread spawn on this machine is the
//! quantity the task brief guesses at ~7 us/thread; measured here.
//!
//! `proto` — A/B of two scheduling prototypes on identical prepared
//! jobs (compile/dedup excluded, equal for both):
//!   old: per-job `Mutex<Option<job>>` slots + per-result `Mutex`,
//!        dynamic pickup via one `AtomicUsize` (replica of current
//!        driver post-preparation logic);
//!   new: jobs split round-robin into per-thread queues up front, each
//!        thread returns its own `(index, result)` list, merged by
//!        index after join; no per-job/per-result mutex. `threads==1`
//!        runs in the calling thread (no spawn at all).
//! Both preserve: result order, per-job error isolation, `done`
//! counting, `cancel` checked before each pickup (unpicked jobs stay
//! `Err("cancelled")`), budget starting at pickup.
//!
//! `identity` — bit-identity of FitResult fields (params/loss by
//! `to_bits`, steps, nfev, status, message, names, n_nonfinite; time
//! fields excluded) across fit_many threads=1/2/4/8, both prototypes,
//! and individual fits, on a mixed batch with error jobs; plus
//! preset-cancel and empty-batch semantics.

use std::collections::{HashMap, VecDeque};
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use symbfitrs::driver::{fit_many, CompiledModel, FitJob, FitModel};
use symbfitrs::{compile, Data, FitOptions, FitResult};

type Res = Result<FitResult, String>;
type PrepJob = (Result<Arc<CompiledModel>, String>, Data, FitOptions);

fn quick() -> bool {
    std::env::var_os("POOLBENCH_QUICK").is_some()
}

fn reps_for(n: usize) -> usize {
    if quick() {
        match n {
            20 => 5,
            100 => 3,
            _ => 2,
        }
    } else {
        match n {
            20 => 15,
            100 => 9,
            _ => 5,
        }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = v.len() / 2;
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        0.5 * (v[mid - 1] + v[mid])
    }
}

// ---------- deterministic tiny-job generation ----------

fn hash01(i: usize, salt: f64) -> f64 {
    let x = (i as f64 + 1.0) * 12.9898 + salt * 78.233;
    let s = (x.sin() * 43758.5453).fract();
    if s < 0.0 {
        s + 1.0
    } else {
        s
    }
}

/// True parameters for job `i`.
fn true_params(p: usize, i: usize) -> Vec<f64> {
    let a = 0.7 + 1.1 * hash01(i, 1.0);
    let b = 0.4 + 1.2 * hash01(i, 2.0);
    if p == 3 {
        vec![a, b, -0.5 + 1.3 * hash01(i, 3.0)]
    } else {
        vec![
            a,
            b,
            -0.3 + 0.6 * hash01(i, 3.0),
            -0.4 + 0.8 * hash01(i, 4.0),
        ]
    }
}

fn expr_of(p: usize) -> &'static str {
    if p == 3 {
        "a*exp(-b*x)+c"
    } else {
        "a*exp(-b*x)+c*x+d"
    }
}

fn data_of(p: usize, m: usize, i: usize) -> Data {
    let t = true_params(p, i);
    let x: Vec<f64> = (0..m).map(|k| 3.0 * k as f64 / (m - 1) as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            if p == 3 {
                t[0] * (-t[1] * xi).exp() + t[2]
            } else {
                t[0] * (-t[1] * xi).exp() + t[2] * xi + t[3]
            }
        })
        .collect();
    let p0: Vec<f64> = t
        .iter()
        .enumerate()
        .map(|(j, &v)| {
            if j == 1 {
                v * 0.92
            } else if j == 0 {
                v * 1.07
            } else {
                v + 0.03
            }
        })
        .collect();
    Data {
        x: vec![x],
        y,
        w: None,
        p0: Some(p0),
    }
}

fn make_jobs(n: usize, p: usize, m: usize, budget_ms: f64) -> Vec<FitJob> {
    let expr = expr_of(p);
    (0..n)
        .map(|i| FitJob {
            model: FitModel::Expression(expr.into(), vec!["x".into()]),
            data: data_of(p, m, i),
            options: FitOptions {
                budget_ms,
                ..Default::default()
            },
        })
        .collect()
}

fn compiled(p: usize) -> Arc<CompiledModel> {
    Arc::new(compile(expr_of(p), &["x".into()], None).unwrap())
}

fn make_jobs_compiled(
    model: &Arc<CompiledModel>,
    n: usize,
    p: usize,
    m: usize,
    budget_ms: f64,
) -> Vec<FitJob> {
    (0..n)
        .map(|i| FitJob {
            model: FitModel::Compiled(model.clone()),
            data: data_of(p, m, i),
            options: FitOptions {
                budget_ms,
                ..Default::default()
            },
        })
        .collect()
}

// ---------- preparation replica (same dedup as driver) ----------

fn prepare(jobs: Vec<FitJob>) -> Vec<PrepJob> {
    let mut models: HashMap<(String, Vec<String>), Result<Arc<CompiledModel>, String>> =
        HashMap::new();
    jobs.into_iter()
        .map(|job| {
            let FitJob {
                model,
                data,
                options,
            } = job;
            let model = match model {
                FitModel::Expression(e, v) => models
                    .entry((e, v))
                    .or_insert_with_key(|(e, v)| compile(e, v, None).map(Arc::new))
                    .clone(),
                FitModel::Compiled(c) => Ok(c),
            };
            (model, data, options)
        })
        .collect()
}

fn run_one(job: PrepJob) -> Res {
    let (model, data, options) = job;
    model.and_then(|c| c.fit(data, &options))
}

// ---------- prototypes ----------

/// Replica of the current driver algorithm (post-preparation).
fn proto_old(
    prep: Vec<PrepJob>,
    threads: usize,
    done: &AtomicUsize,
    cancel: &AtomicBool,
) -> Vec<Res> {
    let slots: Vec<_> = prep.into_iter().map(|j| Mutex::new(Some(j))).collect();
    let results: Vec<_> = slots
        .iter()
        .map(|_| Mutex::new(Err("cancelled".into())))
        .collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, slots.len().max(1)) {
            s.spawn(|| loop {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { return };
                let job = slot.lock().unwrap().take().expect("job picked once");
                let r = run_one(job);
                *results[i].lock().unwrap() = r;
                done.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    results
        .into_iter()
        .map(|r| r.into_inner().unwrap())
        .collect()
}

/// Prototype variant: dynamic atomic pickup over shared prepared jobs
/// (each pickup clones the job: Arc bump + Data clone), results
/// returned per thread and merged by index. No mutexes, work-stealing
/// balance retained. Compare against static round-robin (`proto_new`).
fn proto_dyn(
    prep: Vec<PrepJob>,
    threads: usize,
    done: &AtomicUsize,
    cancel: &AtomicBool,
) -> Vec<Res> {
    let n = prep.len();
    if n == 0 {
        return Vec::new();
    }
    let t = threads.clamp(1, n.max(1));
    let mut out: Vec<Option<Res>> = (0..n).map(|_| None).collect();
    if t == 1 {
        for (i, job) in prep.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            out[i] = Some(run_one(job));
            done.fetch_add(1, Ordering::Relaxed);
        }
    } else {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..t {
                handles.push(s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = prep.get(i) else { break };
                        mine.push((i, run_one(job.clone())));
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                    mine
                }));
            }
            for h in handles {
                let mine = match h.join() {
                    Ok(m) => m,
                    Err(e) => resume_unwind(e),
                };
                for (i, r) in mine {
                    out[i] = Some(r);
                }
            }
        });
    }
    out.into_iter()
        .map(|r| r.unwrap_or_else(|| Err("cancelled".into())))
        .collect()
}

/// Prototype: per-thread round-robin queues, results returned per thread.
fn proto_new(
    prep: Vec<PrepJob>,
    threads: usize,
    done: &AtomicUsize,
    cancel: &AtomicBool,
) -> Vec<Res> {
    let n = prep.len();
    if n == 0 {
        return Vec::new();
    }
    let t = threads.clamp(1, n.max(1));
    let mut out: Vec<Option<Res>> = (0..n).map(|_| None).collect();
    if t == 1 {
        for (i, job) in prep.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            out[i] = Some(run_one(job));
            done.fetch_add(1, Ordering::Relaxed);
        }
    } else {
        let mut queues: Vec<VecDeque<(usize, PrepJob)>> = (0..t).map(|_| VecDeque::new()).collect();
        for (i, job) in prep.into_iter().enumerate() {
            queues[i % t].push_back((i, job));
        }
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for q in queues {
                handles.push(s.spawn(move || {
                    let mut mine = Vec::with_capacity(q.len());
                    let mut q = q;
                    while let Some((i, job)) = q.pop_front() {
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        mine.push((i, run_one(job)));
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                    mine
                }));
            }
            for h in handles {
                let mine = match h.join() {
                    Ok(m) => m,
                    Err(e) => resume_unwind(e),
                };
                for (i, r) in mine {
                    out[i] = Some(r);
                }
            }
        });
    }
    out.into_iter()
        .map(|r| r.unwrap_or_else(|| Err("cancelled".into())))
        .collect()
}

// ---------- timing helpers ----------

fn time_individual(model: &CompiledModel, templates: &[Data], opts: &FitOptions, reps: usize) -> f64 {
    let mut times = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        for d in templates {
            let r = model.fit(d.clone(), opts);
            std::hint::black_box(&r);
        }
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median(times)
}

fn time_fitmany_expr(n: usize, p: usize, m: usize, budget: f64, threads: usize, reps: usize) -> (f64, usize, usize) {
    // one warmup (untimed), also used to count converged jobs
    let jobs = make_jobs(n, p, m, budget);
    let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
    let warm = fit_many(jobs, threads, &done, &cancel);
    let conv = warm.iter().filter(|r| matches!(r, Ok(o) if o.converged())).count();
    let mut times = Vec::new();
    for _ in 0..reps {
        let jobs = make_jobs(n, p, m, budget);
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let t0 = Instant::now();
        let r = fit_many(jobs, threads, &done, &cancel);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&r);
    }
    (median(times), conv, warm.len())
}

fn run_proto(kind: u8, prep: Vec<PrepJob>, threads: usize, done: &AtomicUsize, cancel: &AtomicBool) -> Vec<Res> {
    match kind {
        0 => proto_old(prep, threads, done, cancel),
        1 => proto_new(prep, threads, done, cancel),
        _ => proto_dyn(prep, threads, done, cancel),
    }
}

fn time_proto(
    kind: u8,
    n: usize,
    p: usize,
    m: usize,
    budget: f64,
    threads: usize,
    reps: usize,
) -> f64 {
    let mut times = Vec::new();
    for rep in 0..=reps {
        let prep = prepare(make_jobs(n, p, m, budget));
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let t0 = Instant::now();
        let r = run_proto(kind, prep, threads, &done, &cancel);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&r);
        if rep > 0 {
            times.push(dt);
        }
    }
    median(times)
}

// ---------- modes ----------

fn mode_matrix() {
    println!("## matrix: median batch wall ms (Expression jobs for fit_many; IND = precompiled individual loop incl. Data clone)");
    println!("p m budget N | IND_sum | FM1 | FM2 | FM4 | FM8 | per-job FM1 us | conv/N (FM1)");
    for &(p, m) in &[(3usize, 20usize), (3, 128), (4, 20), (4, 128)] {
        for &budget in &[1.0f64, 10.0] {
            let model = compiled(p);
            let opts = FitOptions {
                budget_ms: budget,
                ..Default::default()
            };
            for &n in &[20usize, 100, 1000] {
                let reps = reps_for(n);
                let templates: Vec<Data> = (0..n).map(|i| data_of(p, m, i)).collect();
                let ind = time_individual(&model, &templates, &opts, reps.max(3));
                let mut walls = Vec::new();
                let mut conv = 0;
                for &t in &[1usize, 2, 4, 8] {
                    let (w, c, _) = time_fitmany_expr(n, p, m, budget, t, reps);
                    if t == 1 {
                        conv = c;
                    }
                    walls.push(w);
                }
                println!(
                    "p={} m={:3} budget={:4.0} N={:4} | IND {:9.3} | FM1 {:9.3} | FM2 {:9.3} | FM4 {:9.3} | FM8 {:9.3} | per-job {:7.2} us | conv {}/{}",
                    p,
                    m,
                    budget,
                    n,
                    ind,
                    walls[0],
                    walls[1],
                    walls[2],
                    walls[3],
                    1e3 * walls[0] / n as f64,
                    conv,
                    n,
                );
            }
        }
    }
    // spot check: Compiled-variant jobs (no HashMap dedup / compile per batch)
    println!("## matrix spot: Compiled-variant fit_many vs Expression (N=20,100; p=3,m=20; budget=1)");
    let model = compiled(3);
    for &n in &[20usize, 100] {
        for &t in &[1usize, 4] {
            let reps = reps_for(n);
            let mut times = Vec::new();
            for _ in 0..reps {
                let jobs = make_jobs_compiled(&model, n, 3, 20, 1.0);
                let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
                let t0 = Instant::now();
                let r = fit_many(jobs, t, &done, &cancel);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(&r);
            }
            let (we, _, _) = time_fitmany_expr(n, 3, 20, 1.0, t, reps);
            println!(
                "N={n} T={t} compiled-variant {:9.3} ms | expression {:9.3} ms",
                median(times),
                we
            );
        }
    }
}

fn mode_micro() {
    println!("## micro: spawn / mutex / atomic / compile / clone / prep (median)");
    let reps = if quick() { 30 } else { 100 };
    for &t in &[1usize, 2, 4, 8] {
        let mut ts = Vec::new();
        for _ in 0..reps {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..t {
                    s.spawn(|| {});
                }
            });
            ts.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let mut ts2 = Vec::new();
        for _ in 0..reps {
            let t0 = Instant::now();
            std::thread::scope(|s| {
                let mut hs = Vec::new();
                for k in 0..t {
                    hs.push(s.spawn(move || vec![(k, 1u32)]));
                }
                for h in hs {
                    std::hint::black_box(h.join().unwrap());
                }
            });
            ts2.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let med_spawn = median(ts.clone());
        println!(
            "spawn T={}: noop {} us total ({:.2} us/thread) | spawn+return {} us total",
            t,
            med_spawn,
            med_spawn / t as f64,
            median(ts2),
        );
    }
    for &n in &[20usize, 100, 1000] {
        let reps2 = if quick() { 10 } else { 30 };
        // mutex slots + result mutexes: create, lock/take, lock/store (no fit)
        let mut ts = Vec::new();
        for _ in 0..reps2 {
            let prep = prepare(make_jobs(n, 3, 20, 1.0));
            let t0 = Instant::now();
            let slots: Vec<_> = prep.into_iter().map(|j| Mutex::new(Some(j))).collect();
            let results: Vec<_> = slots
                .iter()
                .map(|_| Mutex::new(Err("cancelled".to_string())))
                .collect();
            let mut acc = 0usize;
            for (i, slot) in slots.iter().enumerate() {
                let job = slot.lock().unwrap().take();
                acc += job.is_some() as usize;
                *results[i].lock().unwrap() = Ok(());
                let _ = i;
            }
            ts.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(acc);
        }
        // atomic fetch_add pickup, single thread
        let mut ta = Vec::new();
        for _ in 0..reps2 {
            let next = AtomicUsize::new(0);
            let t0 = Instant::now();
            let mut last = 0;
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                last = i;
            }
            ta.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(last);
        }
        // Data clone loop (IND baseline's per-job clone)
        let templates: Vec<Data> = (0..n).map(|i| data_of(3, 128, i)).collect();
        let mut tc = Vec::new();
        for _ in 0..reps2 {
            let t0 = Instant::now();
            let mut s = 0.0;
            for d in &templates {
                let c = d.clone();
                s += c.y.len() as f64;
            }
            tc.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(s);
        }
        // preparation replica: HashMap dedup (compile once) + slot build, from fresh jobs
        let mut tp = Vec::new();
        for _ in 0..reps2 {
            let jobs = make_jobs(n, 3, 20, 1.0);
            let t0 = Instant::now();
            let prep = prepare(jobs);
            tp.push(t0.elapsed().as_secs_f64() * 1e6);
            std::hint::black_box(prep.len());
        }
        let (med_ts, med_ta, med_tc) = (median(ts), median(ta), median(tc));
        println!(
            "N={}: mutex create+2lock/job {} us ({:.3} us/job) | atomic pickup {} us ({:.4} us/job) | Data clone (m=128) {} us ({:.3} us/job) | prep dedup+compile-once {} us",
            n,
            med_ts,
            med_ts / n as f64,
            med_ta,
            med_ta / n as f64,
            med_tc,
            med_tc / n as f64,
            median(tp),
        );
    }
    // compile once
    let mut tc1 = Vec::new();
    for _ in 0..50 {
        let t0 = Instant::now();
        let c = compile("a*exp(-b*x)+c", &["x".into()], None).unwrap();
        tc1.push(t0.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(&c);
    }
    let mut tc4 = Vec::new();
    for _ in 0..50 {
        let t0 = Instant::now();
        let c = compile("a*exp(-b*x)+c*x+d", &["x".into()], None).unwrap();
        tc4.push(t0.elapsed().as_secs_f64() * 1e6);
        std::hint::black_box(&c);
    }
    println!(
        "compile once: p3 expr {:.2} us | p4 expr {:.2} us",
        median(tc1),
        median(tc4)
    );
}

fn hetero_jobs(n: usize, adversarial: bool) -> Vec<FitJob> {
    // tiny: p3/m20 near, budget 1ms (converges ~3us). hard: far-start
    // two-sine p4/m128, budget 0.2ms (converges ~70us, budget not binding;
    // deadline-jobs count printed at runtime is expected 0). adversarial: hard jobs
    // only at indices == 0 (mod 4) — worst case for static round-robin.
    (0..n)
        .map(|i| {
            let hard = if adversarial { i % 4 == 0 } else { i >= n / 2 };
            if hard {
                // far-start two-sine fit, 0.2ms budget: deadline-bound in
                // practice (verified by the deadline-job count printed).
                let phase = 0.37 * (i % 5) as f64;
                let x: Vec<f64> = (0..128).map(|k| 3.0 * k as f64 / 127.0).collect();
                let y: Vec<f64> = x
                    .iter()
                    .map(|&xi| 1.2 * (2.5 * xi + phase).sin() + 0.8 * (7.0 * xi).sin() + 0.1 * xi)
                    .collect();
                FitJob {
                    model: FitModel::Expression(
                        "a*sin(b*x)+c*sin(d*x)".into(),
                        vec!["x".into()],
                    ),
                    data: Data {
                        x: vec![x],
                        y,
                        w: None,
                        p0: Some(vec![1.0, 6.0, 1.0, 3.0]),
                    },
                    options: FitOptions {
                        budget_ms: 0.2,
                        ..Default::default()
                    },
                }
            } else {
                FitJob {
                    model: FitModel::Expression(expr_of(3).into(), vec!["x".into()]),
                    data: data_of(3, 20, i),
                    options: FitOptions {
                        budget_ms: 1.0,
                        ..Default::default()
                    },
                }
            }
        })
        .collect()
}

fn time_proto_jobs(kind: u8, jobs: &[FitJob], threads: usize, reps: usize) -> f64 {
    let mut times = Vec::new();
    for rep in 0..=reps {
        let prep = prepare(jobs.to_vec());
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let t0 = Instant::now();
        let r = run_proto(kind, prep, threads, &done, &cancel);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&r);
        if rep > 0 {
            times.push(dt);
        }
    }
    median(times)
}

fn mode_proto() {
    println!("## proto A/B: median wall ms, prepared jobs (dedup clean), old mutex-slots vs static-queues vs dynamic-clone");
    println!("p m budget N T | old | static | dyn | static/old dyn/old (speedup)");
    let combos: Vec<(usize, usize, f64)> = if quick() {
        vec![(3, 20, 1.0), (4, 128, 1.0)]
    } else {
        vec![
            (3, 20, 1.0),
            (3, 128, 1.0),
            (4, 20, 1.0),
            (4, 128, 1.0),
            (3, 20, 10.0),
            (4, 128, 10.0),
        ]
    };
    for &(p, m, budget) in &combos {
        for &n in &[20usize, 100, 1000] {
            let reps = reps_for(n);
            for &t in &[1usize, 2, 4, 8] {
                let old = time_proto(0, n, p, m, budget, t, reps);
                let sta = time_proto(1, n, p, m, budget, t, reps);
                let dyn_ = time_proto(2, n, p, m, budget, t, reps);
                println!(
                    "p={} m={:3} budget={:4.0} N={:4} T={} | old {:9.3} | static {:9.3} | dyn {:9.3} | {:.3}x {:.3}x",
                    p,
                    m,
                    budget,
                    n,
                    t,
                    old,
                    sta,
                    dyn_,
                    old / sta,
                    old / dyn_,
                );
            }
        }
    }
    // heterogeneous batches: static round-robin load-balance risk
    println!("## proto hetero: N=100, T=4 (tiny ~3us + hard ~70us jobs); median wall ms");
    for &adv in &[false, true] {
        let jobs = hetero_jobs(100, adv);
        // status sanity on one sequential run
        let prep = prepare(jobs.clone());
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let r = proto_old(prep, 1, &done, &cancel);
        let n_deadline = r
            .iter()
            .filter(|x| matches!(x, Ok(o) if o.status == "deadline"))
            .count();
        let seq_sum: f64 = r.iter().map(|x| x.as_ref().map_or(0.0, |o| o.time_ms)).sum();
        let label = if adv { "adversarial(i%4==0 hard)" } else { "grouped(second half hard)" };
        let old = time_proto_jobs(0, &jobs, 4, 7);
        let sta = time_proto_jobs(1, &jobs, 4, 7);
        let dyn_ = time_proto_jobs(2, &jobs, 4, 7);
        println!(
            "hetero {} deadline-jobs={} seq-sum={:.3}ms | old {:9.3} | static {:9.3} ({:.2}x) | dyn {:9.3} ({:.2}x)",
            label,
            n_deadline,
            seq_sum,
            old,
            sta,
            old / sta,
            dyn_,
            old / dyn_,
        );
    }
}

fn same_result(a: &Res, b: &Res) -> Option<String> {
    match (a, b) {
        (Err(ea), Err(eb)) => {
            if ea == eb {
                None
            } else {
                Some(format!("err strings differ: {ea:?} vs {eb:?}"))
            }
        }
        (Ok(x), Ok(y)) => {
            if x.names != y.names {
                return Some("names differ".into());
            }
            if x.params.len() != y.params.len()
                || x.params
                    .iter()
                    .zip(&y.params)
                    .any(|(u, v)| u.to_bits() != v.to_bits())
            {
                return Some(format!("params bits differ: {:?} vs {:?}", x.params, y.params));
            }
            if x.loss.to_bits() != y.loss.to_bits() {
                return Some(format!("loss bits differ: {:e} vs {:e}", x.loss, y.loss));
            }
            if x.status != y.status || x.message != y.message {
                return Some(format!(
                    "status/message differ: {:?}/{:?} vs {:?}/{:?}",
                    x.status, x.message, y.status, y.message
                ));
            }
            if x.nfev != y.nfev || x.steps != y.steps || x.n_nonfinite != y.n_nonfinite {
                return Some(format!(
                    "counters differ: nfev {} steps {} nonfin {} vs {} {} {}",
                    x.nfev, x.steps, x.n_nonfinite, y.nfev, y.steps, y.n_nonfinite
                ));
            }
            None
        }
        _ => Some(format!("ok/err mismatch: {} vs {}", a.is_ok(), b.is_ok())),
    }
}

fn mixed_jobs() -> Vec<FitJob> {
    let good = |i: usize| FitJob {
        model: FitModel::Expression("a*exp(-b*x)+c".into(), vec!["x".into()]),
        data: data_of(3, 20, i),
        options: FitOptions {
            budget_ms: 10.0,
            ..Default::default()
        },
    };
    let mut jobs = vec![good(0), good(1), good(2)];
    jobs.push(FitJob {
        model: FitModel::Expression("a*exp(-b*x) +".into(), vec!["x".into()]),
        data: data_of(3, 20, 3),
        options: FitOptions {
            budget_ms: 10.0,
            ..Default::default()
        },
    });
    jobs.push(good(4));
    // bad data: x/y length mismatch
    jobs.push(FitJob {
        model: FitModel::Expression("a*exp(-b*x)+c".into(), vec!["x".into()]),
        data: Data {
            x: vec![vec![1.0, 2.0]],
            y: vec![1.0],
            ..Default::default()
        },
        options: FitOptions {
            budget_ms: 10.0,
            ..Default::default()
        },
    });
    // bad p0 length
    let mut bad_p0 = data_of(3, 20, 5);
    bad_p0.p0 = Some(vec![1.0, 2.0]);
    jobs.push(FitJob {
        model: FitModel::Expression("a*exp(-b*x)+c".into(), vec!["x".into()]),
        data: bad_p0,
        options: FitOptions {
            budget_ms: 10.0,
            ..Default::default()
        },
    });
    jobs.push(good(6));
    jobs
}

fn check_batch(label: &str, got: &[Res], want: &[Res]) -> bool {
    let mut ok = true;
    if got.len() != want.len() {
        println!("IDENTITY {label}: LEN {} vs {}", got.len(), want.len());
        return false;
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if let Some(msg) = same_result(g, w) {
            println!("IDENTITY {label} job {i}: {msg}");
            ok = false;
        }
    }
    println!("IDENTITY {label}: {}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn mode_identity() {
    println!("## identity: bit-identity vs fit_many(T=1) baseline on mixed batch (errors included)");
    let jobs = mixed_jobs();
    let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
    let baseline = fit_many(jobs.clone(), 1, &done, &cancel);
    println!(
        "baseline done={} (expect {}) statuses: {:?}",
        done.load(Ordering::Relaxed),
        jobs.len(),
        baseline
            .iter()
            .map(|r| match r {
                Ok(o) => o.status.to_string(),
                Err(e) => format!("Err({e})"),
            })
            .collect::<Vec<_>>()
    );
    let mut all_ok = check_batch("fit_many T=1 vs itself(clone)", &baseline, &baseline);
    for &t in &[2usize, 4, 8] {
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let r = fit_many(jobs.clone(), t, &done, &cancel);
        all_ok &= check_batch(&format!("fit_many T={t}"), &r, &baseline);
        if done.load(Ordering::Relaxed) != jobs.len() {
            println!("IDENTITY fit_many T={t}: done counter wrong");
            all_ok = false;
        }
    }
    for &t in &[1usize, 2, 4, 8] {
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let r = proto_old(prepare(jobs.clone()), t, &done, &cancel);
        all_ok &= check_batch(&format!("proto_old T={t}"), &r, &baseline);
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let r = proto_new(prepare(jobs.clone()), t, &done, &cancel);
        all_ok &= check_batch(&format!("proto_new T={t}"), &r, &baseline);
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
        let r = proto_dyn(prepare(jobs.clone()), t, &done, &cancel);
        all_ok &= check_batch(&format!("proto_dyn T={t}"), &r, &baseline);
        if done.load(Ordering::Relaxed) != jobs.len() {
            println!("IDENTITY proto_new T={t}: done counter wrong");
            all_ok = false;
        }
    }
    // individual compiled fits for the good jobs (indices 0,1,2,4,7)
    let model = compiled(3);
    let opts = FitOptions {
        budget_ms: 10.0,
        ..Default::default()
    };
    let good_idx = [(0usize, 0usize), (1, 1), (2, 2), (4, 4), (7, 6)]; // (job idx, data_of idx)
    for &(idx, data_idx) in &good_idx {
        let r_ind = model.fit(data_of(3, 20, data_idx), &opts);
        all_ok &= check_batch(&format!("individual job {idx}"), &[r_ind], &baseline[idx..idx + 1]);
    }
    // preset cancel: nothing runs, all Err("cancelled"), done=0
    for t in [1usize, 4] {
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(true));
        let r = fit_many(jobs.clone(), t, &done, &cancel);
        let okc = r.iter().all(|x| matches!(x, Err(e) if e == "cancelled"))
            && done.load(Ordering::Relaxed) == 0;
        println!("CANCEL preset fit_many T={t}: {}", if okc { "PASS" } else { "FAIL" });
        all_ok &= okc;
        let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(true));
        let r = proto_new(prepare(jobs.clone()), t, &done, &cancel);
        let okc = r.iter().all(|x| matches!(x, Err(e) if e == "cancelled"))
            && done.load(Ordering::Relaxed) == 0;
        println!("CANCEL preset proto_new T={t}: {}", if okc { "PASS" } else { "FAIL" });
        all_ok &= okc;
    }
    // empty batch
    let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
    let r = fit_many(Vec::new(), 4, &done, &cancel);
    println!(
        "EMPTY fit_many: len={} done={} {}",
        r.len(),
        done.load(Ordering::Relaxed),
        if r.is_empty() { "PASS" } else { "FAIL" }
    );
    all_ok &= r.is_empty();
    let (done, cancel) = (AtomicUsize::new(0), AtomicBool::new(false));
    let r = proto_new(Vec::new(), 4, &done, &cancel);
    println!(
        "EMPTY proto_new: len={} {}",
        r.len(),
        if r.is_empty() { "PASS" } else { "FAIL" }
    );
    all_ok &= r.is_empty();
    println!("IDENTITY overall: {}", if all_ok { "PASS" } else { "FAIL" });
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    println!(
        "poolbench mode={mode} quick={} cores={}",
        quick(),
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
    );
    match mode.as_str() {
        "matrix" => mode_matrix(),
        "micro" => mode_micro(),
        "proto" => mode_proto(),
        "identity" => mode_identity(),
        _ => {
            mode_micro();
            mode_identity();
            mode_matrix();
            mode_proto();
        }
    }
}
