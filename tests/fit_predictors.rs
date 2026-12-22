use nalgebra::{DMatrix, DVector};
use symbfitrs::{compile, solvers::Status};

#[test]
fn multiple_predictors_recover_both_coefficient_blocks() {
    let link = compile("u+v^2", &[], None).unwrap();
    // Paired rows identify the linear term by subtraction and the
    // squared term by addition. Start on the positive branch.
    let a = DMatrix::from_fn(128, 64, |i, j| {
        if i == j {
            1.
        } else if i == j + 64 {
            -1.
        } else {
            0.
        }
    });
    let u = DVector::from_fn(64, |j, _| (j as f64).cos());
    let v = DVector::from_fn(64, |j, _| 1. + (j as f64).sin() / 4.);
    let y = &a * &u + (&a * &v).map(|x| x * x);
    let mut start = vec![0.; 128];
    start[64..].fill(1.);
    let (status, tr) = link
        .fit_predictors(&a, y.as_slice(), &start, 2000.)
        .unwrap();
    assert_eq!(status, Status::Converged);
    assert!(tr.best_loss < 1e-18, "{}", tr.best_loss);
    assert!(tr.hist_loss.windows(2).all(|w| w[0] > w[1]));
    assert_eq!(tr.hist_loss.len(), tr.steps + 1);
    let beta = tr.best_theta.unwrap();
    for (actual, expected) in beta.iter().zip(u.iter().chain(v.iter())) {
        assert!((actual - expected).abs() < 1e-8);
    }
    let yhat = &a * DVector::from_column_slice(&beta[..64])
        + (&a * DVector::from_column_slice(&beta[64..])).map(|x| x * x);
    assert!(((y - yhat).norm_squared() / 128. - tr.best_loss).abs() < 1e-24);
}

#[test]
fn single_predictor_and_invalid_inputs() {
    let model = compile("tanh(z)", &[], None).unwrap();
    let a = DMatrix::identity(128, 128);
    let y = [0.25; 128];
    let start = [0.; 128];
    let (status, tr) = model.fit_predictors(&a, &y, &start, 2000.).unwrap();
    assert_eq!(status, Status::Converged);
    assert!(tr
        .best_theta
        .unwrap()
        .iter()
        .all(|v| (v - 0.25_f64.atanh()).abs() < 1e-10));
    assert!(model.fit_predictors(&a, &y[..1], &start, 10.).is_err());
    assert!(model.fit_predictors(&a, &y, &start[..1], 10.).is_err());
    assert!(model.fit_predictors(&a, &y, &start, f64::NAN).is_err());
    let other = compile("x*z", &["x".into()], None).unwrap();
    assert!(other.fit_predictors(&a, &y, &start, 10.).is_err());
    let (status, tr) = model.fit_predictors(&a, &y, &start, 1e-10).unwrap();
    assert_eq!(status, Status::Deadline);
    assert_eq!(tr.nfev, 0);
}

#[test]
fn nonfinite_link_does_not_report_a_solution() {
    let link = compile("log(z)", &[], None).unwrap();
    let (status, tr) = link
        .fit_predictors(&DMatrix::identity(1, 1), &[0.], &[-1.], 1000.)
        .unwrap();
    assert!(matches!(status, Status::Failure(_)));
    assert!(tr.best_theta.is_none());
    assert_eq!(tr.n_nonfinite, 1);
}

#[test]
fn noisy_fit_over_several_row_blocks_converges_to_the_minimum() {
    // 1,100 rows span three blocks. The alternating noise keeps the residual nonzero.
    let link = compile("tanh(z)", &[], None).unwrap();
    let a = DMatrix::from_fn(1100, 3, |i, j| ((i * (j + 2)) as f64).sin());
    let y = (&a * DVector::from_column_slice(&[0.5, -0.3, 0.2])).map(f64::tanh)
        + DVector::from_fn(1100, |i, _| 0.1 - 0.2 * (i % 2) as f64);
    let (status, tr) = link
        .fit_predictors(&a, y.as_slice(), &[0.; 3], 2000.)
        .unwrap();
    assert_eq!((status, tr.reason), (Status::Converged, "ftol"));
    let f = (&a * DVector::from_vec(tr.best_theta.unwrap())).map(f64::tanh);
    let r = &f - y;
    assert!((r.norm_squared() / 1100. - tr.best_loss).abs() < 1e-15);
    let gradient = a.tr_mul(&r.zip_map(&f, |r, f| r * (1. - f * f)));
    assert!(gradient.amax() < 1e-5 * r.norm(), "{gradient}");
}
