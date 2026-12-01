//! Micro-timings of the least-squares factorisation pieces (QR, Q, SVD of R) at VarPro sizes.
//! Run: cargo run --release --example parts
use nalgebra::{DMatrix, DVector};
use symbfitrs::linalg::{factor, VARPRO_PIVOT_SPREAD};
use std::time::Instant;
fn t<F: FnMut()>(name: &str, n: usize, mut f: F) {
    let mut best = f64::MAX;
    for _ in 0..5 { let s = Instant::now(); for _ in 0..n { f(); } best = best.min(s.elapsed().as_secs_f64() * 1e6 / n as f64); }
    println!("{name:<40} {best:>9.1} µs");
}
fn main() {
    for &(m, k) in &[(200usize, 16usize), (200, 32), (200, 49)] {
        println!("-- m={m} k={k}");
        let a = DMatrix::from_fn(m, k, |i, j| (-(0.2 + 0.7 * j as f64) * (0.05 + 4.0 * i as f64 / m as f64)).exp());
        let b = DVector::from_fn(m, |i, _| (i as f64).sin());
        t("qr", 200, || { std::hint::black_box(a.clone().qr()); });
        let qr = a.clone().qr();
        t("qr.r()", 200, || { std::hint::black_box(qr.r()); });
        t("qr.q()", 200, || { std::hint::black_box(qr.q()); });
        let r = qr.r();
        t("svd_unordered(R)", 50, || { std::hint::black_box(r.clone().try_svd_unordered(true, true, f64::EPSILON, 10_000)); });
        t("svd_unordered(A) direct", 20, || { std::hint::black_box(a.clone().try_svd_unordered(true, true, f64::EPSILON, 10_000)); });
        t("factor(want_u)", 50, || { std::hint::black_box(factor(&a, &b, true, VARPRO_PIVOT_SPREAD)); });
        t("factor(no u)", 50, || { std::hint::black_box(factor(&a, &b, false, VARPRO_PIVOT_SPREAD)); });
        let f = factor(&a, &b, true, VARPRO_PIVOT_SPREAD).unwrap();
        println!("   rank {} of {}", f.rank(), k);
        t("fac.u()", 100, || { std::hint::black_box(f.u()); });
        let q = qr.q();
        t("gemm m×k·k×k", 200, || { std::hint::black_box(&q * &r); });
    }
}
