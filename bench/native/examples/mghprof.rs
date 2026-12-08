//! Profiling aid: per (problem, start) of an exported problems file, the time to bind the
//! problem, and symbfitrs's and MINPACK's (levenberg-marquardt crate) time to the reduction
//! target. symbfitrs is charged its bind (as through the package); MINPACK is not (as in the
//! native bench). Every pass visits all cases in turn, so each fit starts with cold caches as
//! in the benchmark; the minimum (or MED=1: the median) over passes is reported.
//!
//!   cargo run --release --example mghprof -- problems.json [passes] [target]
//!   env: FILTER=substring, SFONLY=1 (skip MINPACK), MED=1, HIST=1 (first improvement times),
//!        EVALBENCH=1 (time residual and Jacobian evaluations only)
#[path = "../src/minpack_crate.rs"]
#[allow(dead_code)]
mod minpack_crate;

use std::collections::HashMap;
use std::time::Instant;

use serde_json::Value;
use symbfitrs_native::residual_jacobian;
use symbfitrs::expr::{compile, Compiled};
use symbfitrs::fit::fit;
use symbfitrs::problem::Problem;
use symbfitrs::tracker::Tracker;

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
}

fn ttt(hist_t_ms: &[f64], hist_loss: &[f64], thr: f64, offset_ms: f64) -> f64 {
    for (t, l) in hist_t_ms.iter().zip(hist_loss) {
        if *l <= thr {
            return t + offset_ms;
        }
    }
    f64::NAN
}

fn med(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

struct Case {
    name: String,
    model: usize,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    w: Option<Vec<f64>>,
    denom: f64,
    ref_loss: Option<f64>,
    theta0: Vec<f64>,
    bind: Vec<f64>,
    sf: Vec<f64>,
    mp: Vec<f64>,
    info: (usize, f64, usize, f64),
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let passes: usize = args.get(2).map_or(15, |s| s.parse().unwrap());
    let target: f64 = args.get(3).map_or(1e-3, |s| s.parse().unwrap());
    let filter = std::env::var("FILTER").ok();
    let sf_only = std::env::var("SFONLY").is_ok();
    let mut keys = HashMap::new();
    let mut models: Vec<Compiled> = Vec::new();
    let mut cases = Vec::new();
    for v in doc["problems"].as_array().unwrap() {
        let key = (
            v["expr"].as_str().unwrap().to_string(),
            v["variables"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect::<Vec<_>>(),
            v["params"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect::<Vec<_>>(),
        );
        for s in v["starts"].as_array().unwrap() {
            let name = format!("{}:{}", v["pid"].as_str().unwrap(), s[0].as_str().unwrap());
            if filter.as_ref().is_some_and(|f| !name.contains(f)) {
                continue;
            }
            let model = *keys.entry(key.clone()).or_insert_with(|| {
                models.push(compile(&key.0, &key.1, Some(&key.2)).unwrap());
                models.len() - 1
            });
            cases.push(Case {
                name,
                model,
                x: v["x"].as_array().unwrap().iter().map(f64s).collect(),
                y: f64s(&v["y"]),
                w: if v["w"].is_null() { None } else { Some(f64s(&v["w"])) },
                denom: v["denom"].as_f64().unwrap(),
                ref_loss: v["record"]["ref_loss"].as_f64(),
                theta0: f64s(&s[1]),
                bind: Vec::new(),
                sf: Vec::new(),
                mp: Vec::new(),
                info: (0, f64::NAN, 0, f64::NAN),
            });
        }
    }
    if std::env::var("EVALBENCH").is_ok() {
        for cs in &cases {
            let c = &models[cs.model];
            let mut pb = Problem::new(c, cs.x.as_slice(), cs.y.clone(), cs.w.clone()).unwrap();
            let mut r = vec![0.0; pb.m];
            let mut j = nalgebra::DMatrix::zeros(pb.m, pb.p);
            let n = 200;
            residual_jacobian(&mut pb, &cs.theta0, &mut r, &mut j);
            let t = Instant::now();
            for _ in 0..n {
                pb.residual(&cs.theta0, &mut r);
            }
            let tf = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            let t = Instant::now();
            for _ in 0..n {
                residual_jacobian(&mut pb, &cs.theta0, &mut r, &mut j);
            }
            let tj = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!("{}: f {tf:.2}us fj {tj:.2}us", cs.name);
        }
        return;
    }
    for _ in 0..passes {
        for cs in cases.iter_mut() {
            let c = &models[cs.model];
            let t = Instant::now();
            let mut pb = Problem::new(c, cs.x.as_slice(), cs.y.clone(), cs.w.clone()).unwrap();
            pb.inv_scale = 1.0 / (pb.m as f64 * cs.denom);
            let mut tr = Tracker::new(25.0, pb.inv_scale);
            let bind_ms = t.elapsed().as_secs_f64() * 1e3;
            let _ = fit(&mut pb, &cs.theta0, &mut tr);
            let sfl = tr.best_loss;
            let l0 = tr.hist_loss.first().copied().unwrap_or(f64::NAN);
            let mut tr2 = symbfitrs_native::Tracker::new(25.0, &[], pb.inv_scale);
            if !sf_only {
                let mut pb2 = Problem::new(c, cs.x.as_slice(), cs.y.clone(), cs.w.clone()).unwrap();
                pb2.inv_scale = pb.inv_scale;
                tr2.restart();
                let _ = minpack_crate::fit(&mut pb2, &cs.theta0, false, &mut tr2);
            }
            let mpl = tr2.best_loss;
            let r = cs.ref_loss.unwrap_or(f64::INFINITY).min(sfl).min(mpl);
            let thr = r + target * (l0 - r).max(0.0);
            cs.bind.push(bind_ms);
            cs.sf.push(ttt(&tr.hist_t_ms, &tr.hist_loss, thr, bind_ms));
            cs.mp.push(ttt(&tr2.hist_t_ms, &tr2.hist_loss, thr, 0.0));
            cs.info = (tr.nfev, sfl, tr2.nfev, mpl);
            if std::env::var("HIST").is_ok() {
                let h: Vec<String> = tr.hist_t_ms.iter().take(8).map(|t| format!("{:.1}", (t + bind_ms) * 1e3)).collect();
                let h2: Vec<String> = tr2.hist_t_ms.iter().take(8).map(|t| format!("{:.1}", t * 1e3)).collect();
                eprintln!("{}: sf {} | mp {}", cs.name, h.join(" "), h2.join(" "));
            }
        }
    }
    let pick = |v: &Vec<f64>| {
        if std::env::var("MED").is_ok() {
            med(v.clone())
        } else {
            v.iter().copied().fold(f64::INFINITY, f64::min)
        }
    };
    println!("case,bind_us,sf_us,sf_nfev,sf_loss,mp_us,mp_nfev,mp_loss,ratio");
    let mut ratios = Vec::new();
    let (mut sf_ok, mut mp_ok) = (0, 0);
    let (mut tot_sf, mut tot_mp, mut tot_bind) = (0.0, 0.0, 0.0);
    for cs in &cases {
        let (s_t, m_t, b_t) = (pick(&cs.sf) * 1e3, pick(&cs.mp) * 1e3, pick(&cs.bind) * 1e3);
        sf_ok += s_t.is_finite() as usize;
        mp_ok += m_t.is_finite() as usize;
        if s_t.is_finite() && m_t.is_finite() {
            ratios.push(m_t / s_t);
            tot_sf += s_t;
            tot_mp += m_t;
            tot_bind += b_t;
        }
        let i = cs.info;
        println!("{},{b_t:.2},{s_t:.2},{},{:.3e},{m_t:.2},{},{:.3e},{:.3}", cs.name, i.0, i.1, i.2, i.3, m_t / s_t);
    }
    let nr = ratios.len();
    let geo = (ratios.iter().map(|r| r.ln()).sum::<f64>() / nr as f64).exp();
    println!(
        "# n={} sf_ok={sf_ok} mp_ok={mp_ok} both={nr} median mp/sf={:.3} geo={geo:.3} total sf={tot_sf:.0}us (bind {tot_bind:.0}) mp={tot_mp:.0}us",
        cases.len(),
        med(ratios)
    );
}
