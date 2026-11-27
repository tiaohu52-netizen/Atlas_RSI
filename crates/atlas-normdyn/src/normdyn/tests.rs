use super::*;

fn declaration() -> NormDynamics {
    NormDynamics {
        schema: crate::SCHEMA_NORM_DYNAMICS.into(),
        recentering: Some(true),
        rescale: Some(true),
        epsilon: 0.0,
        gamma: Some(1.0),
        n_layers: Some(4),
        residual_scale: Some(vec![0.5, 0.5, 0.5, 0.5]),
        increment_variance: Some(vec![1.0, 1.0, 1.0, 1.0]),
        v0: Some(1.0),
        assumptions: Some(json!({"A1": "true", "A2": "true", "A3": "true", "A4": "true"})),
        v_max: Some(10.0),
    }
}

#[test]
fn pre_norm_recurrence_is_linear() {
    // v_L = 1 + 4·(0.25·1) = 2
    let v = pre_norm_variance(1.0, &[0.5, 0.5, 0.5, 0.5], &[1.0, 1.0, 1.0, 1.0]).unwrap();
    assert!((v - 2.0).abs() < 1e-12);
    assert_eq!(post_norm_variance(0.0, Some(1.0)).unwrap(), 1.0);
    assert!(matches!(
        post_norm_variance(1e-8, Some(1.0)),
        Err(NormdynError::Undetermined(_))
    ));
}

#[test]
fn explosion_depth_is_ceil() {
    assert_eq!(explosion_depth(1.0, 0.25, 10.0).unwrap(), 36);
    assert_eq!(explosion_depth(1.0, 0.25, 1.0).unwrap(), 0);
    assert!(matches!(
        explosion_depth(1.0, 0.0, 10.0),
        Err(NormdynError::Missing(_))
    ));
}

#[test]
fn snr_closed_form() {
    assert!((snr_pre(4.0, 1.0, 0.25).unwrap() - 8.0).abs() < 1e-12);
    assert!((snr_post(0.25).unwrap() - 4.0).abs() < 1e-12);
}

#[test]
fn ready_recurrence_carries_trajectory() {
    let recurrence = evaluate_norm_dynamics(&declaration()).unwrap();
    assert_eq!(recurrence.status, "ready");
    assert_eq!(recurrence.variance_trajectory.len(), 5);
    assert!((recurrence.final_variance.unwrap() - 2.0).abs() < 1e-12);
    assert!((recurrence.relative_increment.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(recurrence.explosion_depth, Some(36));
}

#[test]
fn missing_assumptions_are_undetermined() {
    let mut decl = declaration();
    decl.assumptions = Some(json!({"A1": "true", "A2": "unknown", "A3": "true", "A4": "true"}));
    let recurrence = evaluate_norm_dynamics(&decl).unwrap();
    assert_eq!(recurrence.status, "undetermined");
    assert!(recurrence.reasons.iter().any(|r| r.contains("A2")));
    // 递推仍保留
    assert!(recurrence.final_variance.is_some());
}

#[test]
fn missing_required_field_is_missing() {
    let mut decl = declaration();
    decl.n_layers = None;
    match evaluate_norm_dynamics(&decl) {
        Err(NormdynError::Missing(reason)) => {
            assert!(reason.contains("n_layers_absent"), "{reason}");
        }
        other => panic!("缺 n_layers 必须产出 Missing，得到 {other:?}"),
    }
}
