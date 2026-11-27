use super::*;

fn points(pairs: &[(f64, f64)]) -> CurvePoints {
    CurvePoints::new(
        "toy",
        "bf16",
        "mean_dnll_per_token",
        "nat/token",
        pairs
            .iter()
            .map(|(b, d)| CurvePoint::new(*b, *d, 1))
            .collect(),
    )
}

#[test]
fn linear_fit_recovers_exact_coefficients() {
    let pts = points(&[(2.0, 0.4), (3.0, 0.3), (4.0, 0.2), (5.0, 0.1)])
        .with_family(CurveFamily::Linear)
        .with_target(3.5);
    let fitted = fit(&pts).unwrap();
    assert_eq!(fitted.status, FitStatus::Fit);
    assert_eq!(fitted.n_points_used, 4);
    assert_eq!(fitted.monotone_violations, 0);
    let intercept = fitted.coefficients.intercept.unwrap();
    let slope = fitted.coefficients.slope.unwrap();
    assert!((intercept - 0.6).abs() < 1e-12);
    assert!((slope - (-0.1)).abs() < 1e-12);
    assert_eq!(fitted.r2, Some(1.0));
    let target = fitted.target.unwrap();
    assert!((target.predicted_delta_nll - 0.25).abs() < 1e-12);
    assert_eq!(target.status, PredictionStatus::Interpolated);
    assert_eq!(target.distance_bpw, 0.0);
}

#[test]
fn log_linear_fit_recovers_exact_coefficients() {
    let e = std::f64::consts::E;
    let pts = points(&[
        (1.0, 1.0),
        (e, 0.5),
        (e * e, 0.0),
        (e * e * e, -0.5),
    ])
    .with_family(CurveFamily::LogLinear)
    .with_target(e.powf(1.5));
    let fitted = fit(&pts).unwrap();
    assert!((fitted.coefficients.intercept.unwrap() - 1.0).abs() < 1e-12);
    assert!((fitted.coefficients.slope.unwrap() + 0.5).abs() < 1e-12);
    assert_eq!(fitted.coefficients.basis, "ln(bpw)");
    let target = fitted.target.unwrap();
    assert!((target.predicted_delta_nll - 0.25).abs() < 1e-9);
}

#[test]
fn isotonic_repairs_violations_and_reports_count() {
    let pts = points(&[(1.0, 0.1), (2.0, 0.2), (3.0, 0.15), (4.0, 0.05)]);
    let fitted = fit(&pts).unwrap();
    assert_eq!(fitted.monotone_violations, 1);
    let blocks = &fitted.coefficients.blocks;
    assert_eq!(blocks.len(), 3);
    assert!((blocks[0].value - 0.15).abs() < 1e-12);
    assert_eq!(blocks[0].first_index, 0);
    assert_eq!(blocks[0].last_index, 1);
    // 块内平推。
    assert!((blocks[1].value - 0.15).abs() < 1e-12);
}

#[test]
fn isotonic_interpolates_between_blocks_and_flattens_outside() {
    let pts = points(&[(1.0, 0.1), (2.0, 0.2), (3.0, 0.15), (4.0, 0.05)])
        .with_target(3.5);
    let fitted = fit(&pts).unwrap();
    let target = fitted.target.unwrap();
    assert_eq!(target.status, PredictionStatus::Interpolated);
    assert!((target.predicted_delta_nll - 0.10).abs() < 1e-12);

    let outside = points(&[(1.0, 0.1), (2.0, 0.2), (3.0, 0.15), (4.0, 0.05)])
        .with_target(6.0);
    let fitted = fit(&outside).unwrap();
    let target = fitted.target.unwrap();
    assert_eq!(target.status, PredictionStatus::Extrapolated);
    assert_eq!(target.distance_bpw, 2.0);
    assert_eq!(target.nearest_observed_bpw, 4.0);
    assert!((target.predicted_delta_nll - 0.05).abs() < 1e-12);
    assert!(fitted.notes.iter().any(|note| note == "isotonic_flat_extrapolation"));
}

#[test]
fn fewer_than_three_points_is_insufficient_not_a_fake_fit() {
    let pts = points(&[(2.0, 0.2), (4.0, 0.1)]).with_target(3.0);
    let fitted = fit(&pts).unwrap();
    assert_eq!(fitted.status, FitStatus::Insufficient);
    assert_eq!(fitted.target, None);
    assert_eq!(fitted.r2, None);
    assert_eq!(fitted.loo_rmse, None);
    assert_eq!(fitted.n_points_used, 2);
}

#[test]
fn extrapolation_is_labelled_with_distance() {
    let pts = points(&[(2.0, 0.4), (3.0, 0.3), (4.0, 0.2), (5.0, 0.1)])
        .with_family(CurveFamily::Linear)
        .with_target(7.0);
    let fitted = fit(&pts).unwrap();
    let target = fitted.target.unwrap();
    assert_eq!(target.status, PredictionStatus::Extrapolated);
    assert_eq!(target.distance_bpw, 2.0);
    assert!((target.predicted_delta_nll + 0.1).abs() < 1e-12);
}

#[test]
fn duplicate_bpw_is_weight_merged() {
    let mut pts = points(&[(2.0, 0.4), (2.0, 0.2), (4.0, 0.1), (6.0, 0.0)]);
    pts.points[0].n_chunks = 2;
    pts.points[1].n_chunks = 1;
    let fitted = fit(&pts).unwrap();
    assert_eq!(fitted.n_points_in, 4);
    assert_eq!(fitted.n_points_used, 3);
    assert!(fitted.notes.iter().any(|note| note == "duplicate_bpw_merged"));
    assert!(fitted.notes.iter().any(|note| note.starts_with("deduped_points:")));
    assert!((fitted.coefficients.blocks[0].value - (0.4 * 2.0 + 0.2) / 3.0).abs() < 1e-12);
}

#[test]
fn constant_deltas_have_no_r2_but_still_fit() {
    let pts = points(&[(1.0, 0.2), (2.0, 0.2), (3.0, 0.2)]);
    let fitted = fit(&pts).unwrap();
    assert_eq!(fitted.status, FitStatus::Fit);
    assert_eq!(fitted.r2, None);
    assert_eq!(fitted.monotone_violations, 0);
    for block in &fitted.coefficients.blocks {
        assert!((block.value - 0.2).abs() < 1e-12);
    }
}

#[test]
fn loo_is_absent_for_three_points_and_zero_for_exact_linear() {
    let three = points(&[(2.0, 0.4), (3.0, 0.3), (4.0, 0.2)])
        .with_family(CurveFamily::Linear);
    assert_eq!(fit(&three).unwrap().loo_rmse, None);

    let four = points(&[(2.0, 0.4), (3.0, 0.3), (4.0, 0.2), (5.0, 0.1)])
        .with_family(CurveFamily::Linear);
    let loo = fit(&four).unwrap().loo_rmse.unwrap();
    assert!(loo.abs() < 1e-12);
}

#[test]
fn non_finite_and_non_positive_inputs_are_rejected() {
    let mut pts = points(&[(1.0, 0.1), (2.0, 0.2), (3.0, 0.3)]);
    pts.points[1].delta_nll_per_token = f64::NAN;
    assert!(matches!(fit(&pts), Err(CurveError::NonFinite { .. })));

    let mut pts = points(&[(1.0, 0.1), (0.0, 0.2), (3.0, 0.3)]);
    pts.points[1].bits_per_weight = 0.0;
    assert!(matches!(fit(&pts), Err(CurveError::NonPositiveBpw { .. })));

    let mut pts = points(&[(1.0, 0.1), (2.0, 0.2), (3.0, 0.3)]);
    pts.schema = "atlas.capcurve_points/2".to_string();
    assert!(matches!(fit(&pts), Err(CurveError::UnknownSchema { .. })));
}

#[test]
fn empty_points_are_rejected() {
    let pts = points(&[]);
    assert_eq!(fit(&pts), Err(CurveError::EmptyPoints));
}
