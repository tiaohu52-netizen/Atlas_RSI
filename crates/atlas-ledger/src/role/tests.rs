use std::collections::BTreeMap;

use super::*;
use crate::cost::Cost;
use crate::error::LedgerError;
use crate::reliability::ReliabilityType;

fn artifact() -> RoleArtifact {
    RoleArtifact {
        schema: SCHEMA_ROLE.to_string(),
        model: "toy".to_string(),
        corpus: "toy".to_string(),
        cond_threshold: 1e8,
        linearization_radius: Some(0.1),
        variables: vec![
            VariableGroup {
                id: "v1".to_string(),
                g_vv: vec![vec![2.0]],
            },
            VariableGroup {
                id: "v2".to_string(),
                g_vv: vec![vec![4.0]],
            },
        ],
        tasks: vec![TaskGradient {
            id: "body".to_string(),
            gradients: BTreeMap::from([
                ("v1".to_string(), vec![3.0]),
                ("v2".to_string(), vec![1.0]),
            ]),
        }],
        data: vec![DataPoint {
            id: "d1".to_string(),
            loss: 2.0,
            gradients: BTreeMap::from([("v1".to_string(), vec![2.0])]),
            influence_profile: vec![0.1, -0.1],
            novelty: Some(0.7),
            redundancy: Some(0.2),
            n_seeds: None,
            seed: Some(0),
            band: None,
            cost: Cost::new("backward", 1.0).unwrap(),
            null: None,
        }],
        projection: None,
        cards: Vec::new(),
        missing: Vec::new(),
        data_scalars: Vec::new(),
        replicas: Vec::new(),
    }
}

#[test]
fn aggregate_two_seeds_produces_s_band() {
    let a = build(artifact()).unwrap();
    let mut input = artifact();
    input.tasks[0].gradients.insert("v1".to_string(), vec![1.0]);
    let b = build(input).unwrap();
    let out = aggregate(&[a, b]).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert_eq!(card.status, RoleStatus::Computed);
    assert_eq!(card.role_samples, vec![-3.0, -1.0]);
    assert!((card.role.unwrap() + 2.0).abs() < 1e-12);
    assert_eq!(card.reliability.kind, ReliabilityType::S);
    assert_eq!(card.reliability.n, Some(2));
    let band = card.reliability.band.unwrap();
    assert!((band.lo + 2.0 + 2f64.sqrt()).abs() < 1e-12);
    assert!((band.hi + 2.0 - 2f64.sqrt()).abs() < 1e-12);
    assert!(out.missing.iter().any(|m| m.variable == "v2"));
    assert_eq!(out.cards.len(), 1);
}

#[test]
fn aggregate_single_input_keeps_exact_reliability() {
    let out = aggregate(&[artifact()]).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert_eq!(card.reliability.kind, ReliabilityType::E);
    assert!((card.role.unwrap() + 3.0).abs() < 1e-12);
    assert!(card.role_samples.is_empty());
}

#[test]
fn aggregate_rejects_mismatched_triples() {
    let a = artifact();
    let mut b = artifact();
    b.data[0].gradients.insert("v2".to_string(), vec![1.0]);
    assert!(matches!(
        aggregate(&[a, b]),
        Err(LedgerError::Incompatible(_))
    ));
}

#[test]
fn aggregate_recomputes_projected_scalar_from_mean() {
    let mut input = artifact();
    input.projection = Some(ScalarProjection {
        name: "body_v1".to_string(),
        task_weights: BTreeMap::from([("body".to_string(), 2.0)]),
        variable_weights: BTreeMap::from([("v1".to_string(), 1.0)]),
    });
    let a = build(input.clone()).unwrap();
    input.tasks[0].gradients.insert("v1".to_string(), vec![1.0]);
    let b = build(input).unwrap();
    let out = aggregate(&[a, b]).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert!((card.scalar.unwrap() + 4.0).abs() < 1e-12);
    assert_eq!(out.data_scalars.len(), 1);
    assert!((out.data_scalars[0].value + 4.0).abs() < 1e-12);
    assert_eq!(out.data_scalars[0].n_cards, 1);
}

#[test]
fn computes_the_three_index_formula() {
    let out = build(artifact()).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert_eq!(card.status, RoleStatus::Computed);
    assert!((card.role.unwrap() + 3.0).abs() < 1e-12);
    assert!(card.scalar.is_none());
    assert!(out.missing.iter().any(|m| m.variable == "v2"));
    assert_eq!(out.data_scalars.len(), 0);
}

#[test]
fn scalar_only_exists_with_projection() {
    let mut input = artifact();
    input.projection = Some(ScalarProjection {
        name: "body_v1".to_string(),
        task_weights: BTreeMap::from([("body".to_string(), 0.5)]),
        variable_weights: BTreeMap::from([("v1".to_string(), 2.0)]),
    });
    let out = build(input).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert!((card.scalar.unwrap() + 3.0).abs() < 1e-12);
    assert_eq!(card.projection.as_deref(), Some("body_v1"));
    assert_eq!(out.data_scalars.len(), 1);
    assert!((out.data_scalars[0].value + 3.0).abs() < 1e-12);
}

#[test]
fn projection_does_not_fabricate_zero_scalars_for_uncovered_tasks() {
    let mut input = artifact();
    input.tasks.push(TaskGradient {
        id: "tail".to_string(),
        gradients: BTreeMap::from([("v1".to_string(), vec![1.0])]),
    });
    input.projection = Some(ScalarProjection {
        name: "body_v1".to_string(),
        task_weights: BTreeMap::from([("body".to_string(), 0.5)]),
        variable_weights: BTreeMap::from([("v1".to_string(), 2.0)]),
    });
    let out = build(input).unwrap();
    let tail = out
        .cards
        .iter()
        .find(|card| card.task == "tail" && card.variable == "v1")
        .unwrap();
    assert!(tail.scalar.is_none());
    assert!(tail.projection.is_none());
    assert_eq!(out.data_scalars.len(), 1);
    assert_eq!(out.data_scalars[0].n_cards, 1);
}

#[test]
fn high_condition_is_reported_and_downgraded() {
    let mut input = artifact();
    input.variables[0].g_vv = vec![vec![1.0, 0.0], vec![0.0, 1.0e12]];
    input.tasks[0]
        .gradients
        .insert("v1".to_string(), vec![3.0, 0.0]);
    input.data[0]
        .gradients
        .insert("v1".to_string(), vec![2.0, 0.0]);
    let out = build(input).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert_eq!(card.status, RoleStatus::CondExceeded);
    assert_eq!(card.reliability.kind, ReliabilityType::U);
    assert!(card.role.is_some());
}

#[test]
fn singular_matrix_does_not_fabricate_role() {
    let mut input = artifact();
    input.variables[0].g_vv = vec![vec![0.0]];
    let out = build(input).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert_eq!(card.status, RoleStatus::Singular);
    assert!(card.role.is_none());
    assert_eq!(card.reliability.kind, ReliabilityType::U);
}

#[test]
fn dimension_mismatch_is_a_card_not_a_crash() {
    let mut input = artifact();
    input.data[0]
        .gradients
        .insert("v1".to_string(), vec![1.0, 2.0]);
    let out = build(input).unwrap();
    let card = out.cards.iter().find(|card| card.variable == "v1").unwrap();
    assert_eq!(card.status, RoleStatus::DimensionMismatch);
    assert!(card.role.is_none());
}

#[test]
fn duplicate_variable_is_rejected() {
    let mut input = artifact();
    input.variables.push(VariableGroup {
        id: "v1".to_string(),
        g_vv: vec![vec![1.0]],
    });
    assert!(build(input).is_err());
}
