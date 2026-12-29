use symbfitrs::FitResult;

fn result(status: &'static str, loss: f64) -> FitResult {
    FitResult {
        names: vec!["a".into()],
        params: vec![1.0],
        loss,
        status,
        reason: "",
        message: String::new(),
        nfev: 0,
        time_ms: 0.0,
        steps: 0,
        n_nonfinite: 0,
        history_ms: Vec::new(),
        history_loss: Vec::new(),
        trace: None,
        start_losses: Vec::new(),
        start_params: Vec::new(),
    }
}

#[test]
fn success_requires_converged_finite_loss() {
    assert!(result("converged", 1.0).success());
    assert!(!result("converged", f64::NAN).success());
    assert!(!result("converged", f64::INFINITY).success());
    assert!(!result("stalled", 1.0).success());
    assert!(!result("failure", 1.0).success());
}
