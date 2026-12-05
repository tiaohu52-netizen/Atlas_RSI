use std::collections::BTreeMap;

use super::*;

#[test]
fn available_axes_generate_bound_proposals() {
    let model = VirtualModelSpec::standard(7);
    let axes = model.available_axes();
    assert!(axes.iter().any(|axis| axis.axis == "median_rule"));
    assert!(axes.iter().any(|axis| axis.axis == "sim.steps"));
    let proposals = model.propose_edits("activation_rank", 2.0);
    assert!(proposals
        .iter()
        .any(|proposal| proposal.axis.axis == "hidden"));
    assert!(proposals
        .iter()
        .all(|proposal| proposal.parent_digest == model.digest()));
}

#[test]
fn edit_proposal_binds_parent_and_candidate_space() {
    let model = VirtualModelSpec::standard(7);
    let proposal = model.propose_edits("activation_rank", 2.0).into_iter()
        .find(|proposal| proposal.axis.axis == "hidden")
        .expect("hidden edit candidate");
    let edited = model.apply_proposal(&proposal).expect("proposal applies");
    assert_ne!(edited.digest(), model.digest());
    let mut stale = proposal;
    stale.parent_digest = "other-parent".into();
    assert!(model.apply_proposal(&stale).is_err());
}

#[test]
fn v3_requires_a_positive_finite_tolerance() {
    let invalid = PlaceboAxis {
        name: "below-resolution".into(),
        kind: "resolution_bounded".into(),
        tolerance: None,
    };
    assert!(!invalid.violations().is_empty());
    let valid = PlaceboAxis {
        name: "below-resolution".into(),
        kind: "resolution_bounded".into(),
        tolerance: Some(1e-4),
    };
    assert!(valid.violations().is_empty());
    let mut model = VirtualModelSpec::calibration_standard(7);
    model.placebo_axes.push(valid);
    let observed = observe_virtual_model(&model, 7).unwrap();
    let reading = observed.certificate.placebo_readings.iter().find(|reading| reading.axis == "below-resolution").unwrap();
    let effect = reading.observed_effect.expect("V3 轴有配对效应读数");
    let _ = effect;
    let probe = reading.probe_effect.expect("V3 轴有权重探针读数");
    let _ = probe;
}

#[test]
fn f3_without_placebo_is_rejected_and_calibration_standard_passes() {
    let mut spec = VirtualModelSpec::standard(7);
    spec.role = ROLE_F3_CALIBRATION.into();
    spec.placebo_axes.clear();
    let error = observe_virtual_model(&spec, 7).unwrap_err();
    assert!(error.reason().contains("安慰剂"), "{}", error.reason());

    let calibration = VirtualModelSpec::calibration_standard(7);
    assert_eq!(calibration.role, ROLE_F3_CALIBRATION);
    assert_eq!(calibration.placebo_axes.len(), 2);
    let observation = observe_virtual_model(&calibration, 7).unwrap();
    assert!(observation.certificate.substrate_violations.is_empty());
    assert!(observation
        .certificate
        .ideal_trajectory
        .iter()
        .any(|step| step.starts_with("verify:placebo_zero:")));
}

#[test]
fn apply_role_and_placebo_axes_are_named_and_fail_closed() {
    let spec = VirtualModelSpec::standard(7);
    let edited = spec
        .apply(&BTreeMap::from([
            ("role".to_string(), ROLE_F3_CALIBRATION.to_string()),
            (
                "placebo".to_string(),
                "dead-path:structural_zero".to_string(),
            ),
        ]))
        .unwrap();
    assert_eq!(edited.role, ROLE_F3_CALIBRATION);
    assert_eq!(edited.placebo_axes.len(), 1);
    assert!(edited
        .construction_trajectory()
        .iter()
        .any(|step| step.contains("placebo:dead-path")));

    let bad_role = spec.apply(&BTreeMap::from([(
        "role".to_string(),
        "fictional_engine".to_string(),
    )]));
    assert!(bad_role.is_err());
    let bad_placebo = spec.apply(&BTreeMap::from([(
        "placebo".to_string(),
        "dead-path:maybe".to_string(),
    )]));
    assert!(bad_placebo.is_err());
    assert!(bad_placebo
        .unwrap_err()
        .reason()
        .contains("structural_zero"));
}
