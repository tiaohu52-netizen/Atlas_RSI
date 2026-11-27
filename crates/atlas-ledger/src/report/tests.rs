use super::*;
use crate::cost::Cost;
use crate::role::{DataPoint, ScalarProjection, TaskGradient, VariableGroup};
use std::collections::BTreeMap;

fn role() -> RoleArtifact {
    RoleArtifact {
        schema: "atlas.role/1".to_string(),
        model: "toy".to_string(),
        corpus: "toy".to_string(),
        cond_threshold: 1e8,
        linearization_radius: Some(0.1),
        variables: vec![VariableGroup {
            id: "v1".to_string(),
            g_vv: vec![vec![2.0]],
        }],
        tasks: vec![TaskGradient {
            id: "body".to_string(),
            gradients: BTreeMap::from([("v1".to_string(), vec![3.0])]),
        }],
        data: vec![DataPoint {
            id: "d1".to_string(),
            loss: 2.0,
            gradients: BTreeMap::from([("v1".to_string(), vec![2.0])]),
            influence_profile: vec![0.1],
            novelty: Some(0.7),
            redundancy: Some(0.2),
            n_seeds: None,
            seed: Some(7),
            band: None,
            cost: Cost::new("backward", 1.0).unwrap(),
            null: None,
        }],
        projection: Some(ScalarProjection {
            name: "body_v1".to_string(),
            task_weights: BTreeMap::from([("body".to_string(), 1.0)]),
            variable_weights: BTreeMap::from([("v1".to_string(), 1.0)]),
        }),
        cards: Vec::new(),
        missing: Vec::new(),
        data_scalars: Vec::new(),
        replicas: Vec::new(),
    }
}

#[test]
fn role_cards_become_l1_entries_with_factors() {
    let role = crate::role::build(role()).unwrap();
    let ledger = from_role(&role).unwrap();
    assert_eq!(ledger.reports.len(), 2);
    let entry = ledger
        .reports
        .iter()
        .find(|entry| entry.level == Level::L2)
        .unwrap();
    assert_eq!(entry.id, "role:d1:body:v1");
    assert_eq!(entry.allowed_use, AllowedUse::Decision);
    assert!((entry.distance.unwrap() - 3.0).abs() < 1e-12);
    assert_eq!(entry.provenance.seed, Some(7));
    assert_eq!(entry.provenance.evidence.len(), 1);
    assert!(entry.value.get("factors").unwrap().get("G_vv").is_some());
    assert!(entry.value.get("role").unwrap().is_number());

    let scalar = ledger
        .reports
        .iter()
        .find(|entry| entry.level == Level::L3)
        .unwrap();
    assert_eq!(scalar.id, "scalar:d1:body_v1");
    assert_eq!(scalar.provenance.evidence, vec!["role:d1:body:v1"]);
    assert_eq!(scalar.reliability.kind, ReliabilityType::E);
    assert_eq!(scalar.allowed_use, AllowedUse::Decision);
}

#[test]
fn scalar_band_uses_shared_seed_samples_not_independent_cards() {
    let a = crate::role::build(role()).unwrap();
    let mut input = role();
    input.tasks[0].gradients.insert("v1".to_string(), vec![1.0]);
    let b = crate::role::build(input).unwrap();
    let aggregated = crate::role::aggregate(&[a, b]).unwrap();
    let ledger = from_role(&aggregated).unwrap();
    let scalar = ledger
        .reports
        .iter()
        .find(|entry| entry.level == Level::L3)
        .unwrap();
    assert_eq!(scalar.reliability.kind, ReliabilityType::S);
    assert_eq!(scalar.reliability.n, Some(2));
    let band = scalar.reliability.band.unwrap();
    assert!((band.lo + 2.0 + 2f64.sqrt()).abs() < 1e-12);
    assert!((band.hi + 2.0 - 2f64.sqrt()).abs() < 1e-12);
    let samples = scalar.value.get("samples").unwrap().as_array().unwrap();
    assert_eq!(samples.len(), 2);
    assert!((samples[0].as_f64().unwrap() + 3.0).abs() < 1e-12);
    assert_eq!(scalar.allowed_use, AllowedUse::Decision);
}

#[test]
fn cross_model_downgrades_every_entry_to_p() {
    let role = crate::role::build(role()).unwrap();
    let mut ledger = from_role(&role).unwrap();
    assert!(ledger
        .reports
        .iter()
        .all(|entry| entry.reliability.kind == ReliabilityType::E));
    ledger.apply_cross_model().unwrap();
    assert!(ledger
        .reports
        .iter()
        .all(|entry| entry.reliability.kind == ReliabilityType::P));
    assert!(ledger
        .reports
        .iter()
        .all(|entry| entry.allowed_use == AllowedUse::ReportOnly));
}

#[test]
fn missing_factor_becomes_exploration_not_decision() {
    let mut input = role();
    input.tasks[0].gradients.clear();
    let role = crate::role::build(input).unwrap();
    let ledger = from_role(&role).unwrap();
    assert_eq!(ledger.reports.len(), 1);
    assert_eq!(ledger.reports[0].allowed_use, AllowedUse::Exploration);
    assert!(ledger.reports[0].cannot_answer.is_some());
    assert_eq!(ledger.unanswered.len(), 1);
}

#[test]
fn merge_refuses_stronger_declaration() {
    let role = crate::role::build(role()).unwrap();
    let mut ledger = from_role(&role).unwrap();
    let mut extra = ledger.clone();
    extra.reports.clear();
    extra.reports.push(SelfReportEntry {
        id: "x".to_string(),
        level: Level::L3,
        question: "预测".to_string(),
        value: json!({}),
        cost: Cost::new("forward", 1.0).unwrap(),
        provenance: Provenance {
            model: "toy".to_string(),
            corpus: "toy".to_string(),
            batch: String::new(),
            seed: None,
            evidence: Vec::new(),
        },
        reliability: Reliability::exact(),
        null: None,
        allowed_use: AllowedUse::Decision,
        cannot_answer: None,
        statistic: None,
        threshold: None,
        swing: None,
        distance: None,
    });
    assert!(ledger.merge(extra).is_err());
}
