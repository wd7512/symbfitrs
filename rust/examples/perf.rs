//! Fixed-work timing of the fit hot path: each case runs a capped number of accepted LM steps,
//! repeated; prints the best time, evaluations and final loss (must match across builds).
//! Run: cargo run --release --example perf [reps]
use symbfitrs::expr::compile;
use symbfitrs::fit::fit;
use symbfitrs::problem::Problem;
use symbfitrs::tracker::Tracker;

fn case(name: &str, k: usize, m: usize, kind: &str, reps: usize) {
    let terms: Vec<String> = (0..k)
        .map(|i| match kind {
            "exp" => format!("a{i}*exp(-b{i}*x)"),
            "sin" => format!("a{i}*sin(b{i}*x)"),
            // separable but no linear params → full LM fallback
            _ => format!("exp(a{i})*exp(-b{i}*x)"),
        })
        .collect();
    let expr = terms.join(" + ");
    let c = compile(&expr, &["x".to_string()], None).unwrap();
    let x: Vec<f64> = (0..m).map(|i| 0.05 + 4.0 * i as f64 / m as f64).collect();
    let y: Vec<f64> = x.iter().map(|&x| (0..k).map(|i| (1.0 + i as f64 * 0.3) * (-(0.2 + 0.7 * i as f64) * x).exp()).sum::<f64>() + 0.01 * (17.0 * x).sin()).collect();
    let mut theta0 = vec![0.0; c.params.len()];
    for (j, p) in c.params.iter().enumerate() {
        let i: f64 = p[1..].parse().unwrap();
        theta0[j] = if p.starts_with('b') { 0.3 + 0.5 * i } else { 0.5 };
    }
    let mut times = Vec::with_capacity(reps);
    let mut check = 0.0;
    let mut nfev = 0;
    for _ in 0..reps {
        let mut prob = Problem::new(&c, std::slice::from_ref(&x), y.clone(), None).unwrap();
        let mut tr = Tracker::new(1e9, &[], 1.0);
        tr.enable_trace(false, Some(20));
        let t = std::time::Instant::now();
        let _ = fit(&mut prob, &theta0, &mut tr);
        times.push(t.elapsed().as_secs_f64() * 1e6);
        check = tr.best_loss;
        nfev = tr.nfev;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{name:<28} p={:<3} m={m:<5} min {:>9.1} µs nfev {nfev:<4} µs/fev {:>7.1}  loss {check:.6e}", c.params.len(), times[0], times[0] / nfev as f64);
}

fn main() {
    let reps: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(301);
    case("exp k=2", 2, 100, "exp", reps);
    case("exp k=4", 4, 100, "exp", reps);
    case("sin k=4", 4, 100, "sin", reps);
    case("exp k=16", 16, 200, "exp", reps / 3 + 1);
    case("exp k=32", 32, 200, "exp", reps / 5 + 1);
    case("exp k=49", 49, 200, "exp", reps / 5 + 1);
    case("full-LM k=4", 4, 100, "full", reps);
    case("exp k=4 m=1000", 4, 1000, "exp", reps / 3 + 1);
}
