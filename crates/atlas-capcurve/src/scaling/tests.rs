use super::*;
use crate::schema::ScalingObservation;

fn input(model: ScalingModel, axes: &[&str], observations: Vec<ScalingObservation>, target: &[f64]) -> ScalingInput {
    ScalingInput { schema: SCHEMA_SCALING_INPUT.into(), observations, target_scales: target.to_vec(), axes: axes.iter().map(|s| s.to_string()).collect(), threshold: Some(10.0), budget: Some(100.0), confidence_z: Some(1.96), model }
}
fn obs(scales: &[f64], value: f64) -> ScalingObservation { ScalingObservation { scales: scales.iter().map(|x| Some(*x)).collect(), value: Some(value), weight: 1.0, source: None } }

#[test]
fn single_axis_power_recovers_exponent_and_marks_extrapolation() {
    let xs = [1.0, 2.0, 4.0, 8.0];
    let observations = xs.iter().map(|x| obs(&[*x], x.powf(0.5))).collect();
    let result = estimate(&input(ScalingModel::SingleAxisPower, &["compute"], observations, &[16.0]));
    assert_eq!(result.status, ScalingStatus::Fit);
    assert!((result.exponents.unwrap()[0] - 0.5).abs() < 1e-10);
    assert_eq!(result.prediction_status, Some(ScalingPredictionStatus::Extrapolated));
    assert!(result.empirical_only);
}

#[test]
fn multiaxis_rank_deficiency_has_no_fabricated_coefficients() {
    let observations = vec![obs(&[1.0, 1.0], 1.0), obs(&[2.0, 2.0], 4.0), obs(&[4.0, 4.0], 16.0)];
    let result = estimate(&input(ScalingModel::MultiAxisPower, &["compute", "data"], observations, &[3.0, 3.0]));
    assert_eq!(result.status, ScalingStatus::RankDeficient);
    assert_eq!(result.exponents, None);
    assert!(result.rank < 3);
}

#[test]
fn prediction_interval_widens_with_leverage_at_far_targets() {
    let observations = vec![
        obs(&[1.0], 1.9),
        obs(&[2.0], 4.1),
        obs(&[4.0], 16.1),
        obs(&[8.0], 63.9),
    ];
    let near = estimate(&input(
        ScalingModel::SingleAxisPower,
        &["compute"],
        observations.clone(),
        &[3.0],
    ));
    let far = estimate(&input(
        ScalingModel::SingleAxisPower,
        &["compute"],
        observations,
        &[64.0],
    ));
    let width = |result: &ScalingEstimate| {
        let interval = result.confidence_interval.expect("区间必须产出");
        interval[1] - interval[0]
    };
    assert!(
        width(&far) > width(&near),
        "远目标的杠杆项必须让预测区间更宽：near={}, far={}",
        width(&near),
        width(&far)
    );
}

#[test]
fn missing_and_nonpositive_measurements_are_not_zero_filled() {
    let mut observations = vec![obs(&[1.0], 1.0), obs(&[2.0], 2.0), obs(&[4.0], 4.0)];
    observations.push(ScalingObservation { scales: vec![Some(8.0)], value: None, weight: 1.0, source: None });
    observations.push(obs(&[0.0], 0.5));
    let result = estimate(&input(ScalingModel::SingleAxisPower, &["compute"], observations, &[4.0]));
    assert_eq!(result.n_used, 3);
    assert_eq!(result.status, ScalingStatus::InvalidInput);
    assert_eq!(result.predicted_value, None);
}
