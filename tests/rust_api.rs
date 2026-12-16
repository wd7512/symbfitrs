//! A downstream caller using the 0.3.5 crate-root API.
use symbfitrs::driver::FitModel;
use symbfitrs::{compile, fit_many, Data, FitJob, FitOptions, FitResult};

#[test]
fn existing_struct_literals_and_destructuring_compile() {
    let data = Data {
        x: vec![vec![1., 2.]],
        y: vec![2., 4.],
        w: None,
        p0: None,
    };
    let options = FitOptions {
        budget_ms: 100.,
        record_history: true,
        lower: None,
        upper: None,
    };
    let model = compile("a*x", &["x".into()], None).unwrap();
    let FitResult {
        names,
        params,
        loss,
        status,
        message: _,
        nfev: _,
        time_ms: _,
        steps: _,
        n_nonfinite: _,
        history_ms: _,
        history_loss,
    } = model.fit(data.clone(), &options).unwrap();
    assert_eq!(names, ["a"]);
    assert_eq!(status, "converged");
    assert!(loss < 1e-20 && !history_loss.is_empty());
    let job = FitJob {
        model: FitModel::Compiled(model.into()),
        data,
        options,
    };
    let batch = fit_many(vec![job], 1, &0.into(), &false.into());
    assert_eq!(batch[0].as_ref().unwrap().params, params);
}

#[test]
fn advanced_fits_still_expose_work_limits_and_traces() {
    use symbfitrs::advanced;
    let model = compile("exp(a*x)", &["x".into()], None).unwrap();
    let data = advanced::Data {
        x: vec![vec![1.]],
        y: vec![2.],
        p0: Some(vec![0.]),
        starts: vec![vec![1.]],
        ..Default::default()
    };
    let options = advanced::FitOptions {
        budget_ms: f64::INFINITY,
        max_nfev: Some(1),
        trace: true,
        ..Default::default()
    };
    let result = model.fit_advanced(data, &options).unwrap();
    assert_eq!(result.status, "max_nfev");
    assert_eq!(result.start_losses.len(), 2);
    assert_eq!(result.trace.unwrap(), [vec![1.]]);
}
