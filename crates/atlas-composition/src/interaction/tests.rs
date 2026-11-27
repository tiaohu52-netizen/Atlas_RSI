use super::*;
use crate::topology::{CompositionTopology, LayeredStep, topology_violations};
use std::collections::BTreeMap;

fn arms(values: Vec<(&str, Vec<f64>)>) -> CompositionArms {
    CompositionArms {
        schema: crate::SCHEMA_COMPOSITION_REQUEST.into(),
        arms: values.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        arm_descriptors: BTreeMap::new(),
        subject: "test".into(),
    }
}

#[test]
fn additive_composition_verdict_is_additive() {
    let arms = arms(vec![
        ("base", vec![1.0, 2.0]),
        ("a", vec![1.1, 2.1]),
        ("b", vec![1.2, 2.2]),
        ("a+b", vec![1.3, 2.3]),
    ]);
    let reading = evaluate_interaction(&arms, ("a", "b"), 0.01).unwrap();
    assert_eq!(reading.verdict, "additive");
    assert!(reading.mean_abs_interaction < 0.01);
}

#[test]
fn non_additive_composition_verdict_is_non_additive() {
    let arms = arms(vec![
        ("base", vec![1.0]),
        ("a", vec![1.1]),
        ("b", vec![1.2]),
        ("a+b", vec![5.0]),
    ]);
    let reading = evaluate_interaction(&arms, ("a", "b"), 0.01).unwrap();
    assert_eq!(reading.verdict, "non_additive");
    assert!(reading.mean_abs_interaction > 0.01);
}

#[test]
fn mismatched_arm_lengths_are_rejected() {
    let arms = arms(vec![
        ("base", vec![1.0, 2.0]),
        ("a", vec![1.0]),
        ("b", vec![1.0]),
        ("a+b", vec![1.0]),
    ]);
    assert!(evaluate_interaction(&arms, ("a", "b"), 0.01).is_err());
}

#[test]
fn non_finite_values_are_rejected() {
    let arms = arms(vec![
        ("base", vec![f64::NAN]),
        ("a", vec![1.0]),
        ("b", vec![1.0]),
        ("a+b", vec![1.0]),
    ]);
    assert!(evaluate_interaction(&arms, ("a", "b"), 0.01).is_err());
}

#[test]
fn missing_arm_is_named() {
    let arms = arms(vec![("base", vec![1.0]), ("a", vec![1.0])]);
    let error = evaluate_interaction(&arms, ("a", "b"), 0.01).unwrap_err();
    assert!(error.contains("b"), "{error}");
}

#[test]
fn negative_tolerance_is_rejected() {
    let arms = arms(vec![
        ("base", vec![1.0]), ("a", vec![1.0]), ("b", vec![1.0]), ("a+b", vec![1.0]),
    ]);
    assert!(evaluate_interaction(&arms, ("a", "b"), -1.0).is_err());
}

#[test]
fn pairwise_matrix_produces_upper_triangle() {
    let ids: Vec<String> = vec!["x".into(), "y".into(), "z".into()];
    let mut arm_map = BTreeMap::new();
    arm_map.insert("base".into(), vec![1.0]);
    for id in &ids {
        arm_map.insert(id.clone(), vec![1.5]);
        arm_map.insert(format!("{}+{}", ids[0], id), vec![2.0]);
    }
    arm_map.insert(format!("{}+{}", ids[1], ids[2]), vec![2.5]);
    arm_map.insert(format!("{}+{}+{}", ids[0], ids[1], ids[2]), vec![3.0]);
    let arms = CompositionArms {
        schema: crate::SCHEMA_COMPOSITION_REQUEST.into(),
        arms: arm_map,
        arm_descriptors: BTreeMap::new(),
        subject: "test".into(),
    };
    let matrix = pairwise_interaction_matrix(&arms, &ids, 0.01).unwrap();
    assert_eq!(matrix.len(), 3, "C(3,2) = 3 对");
    assert!(matrix.contains_key("x×y"));
    assert!(matrix.contains_key("x×z"));
    assert!(matrix.contains_key("y×z"));
}

#[test]
fn topology_validation_catches_empty_sequence() {
    let topology = CompositionTopology::Layered { sequence: vec![] };
    assert!(topology_violations(&topology).iter().any(|v| v.contains("为空")));
}

#[test]
fn topology_validation_catches_bad_alpha() {
    let topology = CompositionTopology::Layered {
        sequence: vec![LayeredStep {
            expert: "e".into(), module: "m".into(), round: 0,
            alpha: -1.0, attention_policy: None,
        }],
    };
    assert!(topology_violations(&topology).iter().any(|v| v.contains("alpha")));
}

#[test]
fn topology_validation_catches_unknown_policy() {
    let topology = CompositionTopology::Layered {
        sequence: vec![LayeredStep {
            expert: "e".into(), module: "m".into(), round: 0, alpha: 1.0,
            attention_policy: Some("invalid".into()),
        }],
    };
    assert!(topology_violations(&topology).iter().any(|v| v.contains("不在词表")));
}
