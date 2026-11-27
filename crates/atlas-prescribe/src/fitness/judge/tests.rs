use std::collections::BTreeMap;

use super::super::hidden::{ArmHidden, BaseGrad, BaseHidden};
use super::*;
use crate::verdict::registry::OperatorRegistry;

pub(crate) fn registry() -> OperatorRegistry {
    OperatorRegistry::builtin()
}

fn attach_hidden(measurement: &mut FitnessMeasurement) {
    measurement.base_h = Some(BaseHidden {
        n_positions: 16,
        n_layers: 3,
        mid_layers: vec![1],
    });
    measurement.base_grad = Some(BaseGrad {
        fisher_norm: Some(0.3),
    });
    for arm in measurement.arms.values_mut() {
        arm.h = Some(ArmHidden {
            layers: vec![0, 1, 2],
            cka: vec![1.0, 0.99, 0.98],
            rel_drift: vec![0.0, 0.10, 0.20],
            cos_drift: vec![1.0, 0.995, 0.985],
            slice_rel_drift: BTreeMap::from([
                ("__overall__".to_string(), 0.10),
                ("head/entry".to_string(), 0.08),
                ("tail/body".to_string(), 0.12),
            ]),
            signed_slice: BTreeMap::from([
                ("__overall__".to_string(), 0.05),
                ("tail/body".to_string(), 0.02),
            ]),
            fisher_slice: BTreeMap::from([("tail/body".to_string(), 0.30)]),
            n_positions: 16,
            mid_layers: vec![1],
        });
    }
}

fn matched_null(measurement: &mut FitnessMeasurement) {
    measurement.null.insert(
        "lora".to_string(),
        super::super::types::NullBand {
            mean: 0.0,
            sd: 0.05,
            n: 2,
            source: "haar_random_lora".to_string(),
            protocol: Some(super::super::types::NullProtocol {
                operator: "lora.attn_mlp".to_string(),
                model: Some("hf:qwen2.5-0.5b".to_string()),
                corpus: Some("en_general".to_string()),
                steps: 200,
                lr: 0.0001,
                rank: Some(8),
                content: "haar_random_orthogonal".to_string(),
                seeds: vec![11, 12],
                independent_of_data: true,
                frozen_at: "2026-10-22T00:00:00Z".to_string(),
            }),
        },
    );
}

pub(super) fn measurement() -> FitnessMeasurement {
    serde_json::from_str(
        r#"{
          "schema": "atlas.fitness_test/1",
          "model": "hf:qwen2.5-0.5b",
          "corpus": "en_general",
          "args": {"steps": 200, "lr": 0.0001, "rank": 8, "alpha": 16,
                   "seed": 0, "train_chapters": 200, "holdout_chapters": 16},
          "base": {"__overall__": {"ce": 3.203, "n": 1912}},
          "arms": {
            "lora": {
              "field": {"coverage": 0.821, "capacity": 0.953},
              "before": {"__overall__": {"ce": 3.203, "n": 1912},
                         "tail/body": {"ce": 3.996, "n": 230}},
              "after": {"__overall__": {"ce": 3.035, "n": 1912},
                        "tail/body": {"ce": 4.1, "n": 230}},
              "delta_ce": {"__overall__": 0.168, "tail/body": -0.104},
              "rho": {"__overall__": 0.113, "tail/body": -0.02},
              "loss_curve": [2.8, 2.62]
            },
            "embed": {
              "field": {"coverage": 0.179, "capacity": 0.942},
              "before": {"__overall__": {"ce": 3.202, "n": 1912},
                         "tail/body": {"ce": 4.163, "n": 230}},
              "after": {"__overall__": {"ce": 3.500, "n": 1912},
                        "tail/body": {"ce": 7.2, "n": 230}},
              "delta_ce": {"__overall__": -0.298, "tail/body": -3.037},
              "rho": {"__overall__": -0.201, "tail/body": -1.0},
              "loss_curve": [2.2, 2.14]
            },
            "lora_embed": {
              "field": {"coverage": 1.0, "capacity": 0.951},
              "before": {"__overall__": {"ce": 3.203, "n": 1912},
                         "tail/body": {"ce": 4.1896, "n": 230}},
              "after": {"__overall__": {"ce": 3.492, "n": 1912},
                        "tail/body": {"ce": 7.1, "n": 230}},
              "delta_ce": {"__overall__": -0.289, "tail/body": -2.9104},
              "rho": {"__overall__": -0.195, "tail/body": -1.0},
              "loss_curve": [1.9, 1.82]
            }
          }
        }"#,
    )
    .expect("fixture parses")
}

pub(super) fn thresholds() -> FitnessThresholds {
    FitnessThresholds {
        coverage_floor: 0.0,
        capacity_floor: 0.85,
        damage_floor: 0.25,
        generalization_floor: 0.05,
        train_gap_floor: 0.50,
        identifiability_z: 1.0,
    }
}

#[test]
fn hidden_constant_capacity_is_consumed_by_reachability() {
    let mut measurement = measurement();
    let arm = measurement.arms.get_mut("lora").unwrap();
    arm.field.capacity = None;
    arm.field.capacity_basis = Some("hidden_constant_vector".to_string());
    arm.field.capacity_h = Some(0.90);
    let item = evaluate(
        &measurement,
        "lora",
        &thresholds(),
        &registry(),
        "run",
        "now",
    )
    .unwrap();
    assert_eq!(item.coverage.capacity, None);
    assert_eq!(item.coverage.capacity_h, Some(0.90));
    assert_eq!(item.gates[0].status, GateStatus::Pass);
    assert!(
        item.gates[0].why.contains("H 空间"),
        "{}",
        item.gates[0].why
    );
}

#[test]
fn hidden_constant_capacity_can_fail_reachability() {
    let mut measurement = measurement();
    let arm = measurement.arms.get_mut("lora").unwrap();
    arm.field.capacity = None;
    arm.field.capacity_basis = Some("hidden_constant_vector".to_string());
    arm.field.capacity_h = Some(0.01);
    let item = evaluate(
        &measurement,
        "lora",
        &thresholds(),
        &registry(),
        "run",
        "now",
    )
    .unwrap();
    assert_eq!(item.gates[0].status, GateStatus::Fail);
    assert!(
        item.gates[0].why.contains("capacity_h"),
        "{}",
        item.gates[0].why
    );
}

#[test]
fn hidden_constant_basis_cannot_claim_weight_capacity() {
    let mut measurement = measurement();
    let arm = measurement.arms.get_mut("lora").unwrap();
    arm.field.capacity_basis = Some("hidden_constant_vector".to_string());
    arm.field.capacity_h = Some(0.5);
    assert!(measurement.validate().is_err());
}

fn sparse_support() -> super::super::types::SparseSupport {
    super::super::types::SparseSupport {
        k: 8,
        eps: 0.02,
        layers: 4,
        n_coords: 4 * 128,
        nonzero: 32,
        positive: 20,
        negative: 12,
        sparsity: 1.0 - 32.0 / (4.0 * 128.0),
    }
}

#[test]
fn hidden_sparse_capacity_and_support_are_consumed_by_reachability() {
    let mut measurement = measurement();
    let arm = measurement.arms.get_mut("lora").unwrap();
    arm.field.capacity = None;
    arm.field.capacity_basis = Some("hidden_sparse_ternary".to_string());
    arm.field.capacity_h = Some(0.90);
    arm.ternary = Some(sparse_support());
    let item = evaluate(
        &measurement,
        "lora",
        &thresholds(),
        &registry(),
        "run",
        "now",
    )
    .unwrap();
    assert_eq!(item.coverage.capacity, None);
    assert_eq!(item.coverage.capacity_h, Some(0.90));
    assert_eq!(item.coverage.support.as_ref().map(|s| s.nonzero), Some(32));
    assert_eq!(item.gates[0].status, GateStatus::Pass);
    assert!(
        item.gates[0].why.contains("稀疏三值"),
        "{}",
        item.gates[0].why
    );
}

#[test]
fn sparse_basis_without_support_is_rejected() {
    let mut measurement = measurement();
    let arm = measurement.arms.get_mut("lora").unwrap();
    arm.field.capacity = None;
    arm.field.capacity_basis = Some("hidden_sparse_ternary".to_string());
    arm.field.capacity_h = Some(0.90);
    assert!(measurement.validate().is_err());
}

#[test]
fn lora_without_null_needs_measurement() {
    let item = evaluate(
        &measurement(),
        "lora",
        &thresholds(),
        &registry(),
        "run",
        "now",
    )
    .unwrap();
    assert_eq!(item.verdict, FitnessStatus::NeedsMeasurement);
    assert_eq!(item.gates[0].status, GateStatus::Pass);
    assert_eq!(item.gates[1].status, GateStatus::Pass);
    assert_eq!(item.gates[2].status, GateStatus::Pass);
    assert_eq!(item.gates[3].status, GateStatus::Missing);
    assert!(item
        .missing_measurements
        .contains(&"matched_null_band".to_string()));
}

#[test]
fn unmatched_null_band_needs_measurement() {
    let mut measured = measurement();
    attach_hidden(&mut measured);
    measured.null.insert(
        "lora".to_string(),
        super::super::types::NullBand {
            mean: 0.0,
            sd: 0.05,
            n: 5,
            source: "random_lora_same_rank".to_string(),
            protocol: None,
        },
    );
    let item = evaluate(&measured, "lora", &thresholds(), &registry(), "run", "now").unwrap();
    assert_eq!(item.verdict, FitnessStatus::NeedsMeasurement);
    assert_eq!(item.gates[3].status, GateStatus::Missing);
    assert_eq!(item.identifiability.status, "unmatched");
    assert!(item.gates[3].why.contains("matched null 不成立"));
    assert!(item
        .missing_measurements
        .contains(&"matched_null_band".to_string()));
}

#[test]
fn lora_with_matched_null_trains() {
    let mut measured = measurement();
    attach_hidden(&mut measured);
    matched_null(&mut measured);
    let mut items =
        vec![evaluate(&measured, "lora", &thresholds(), &registry(), "run", "now").unwrap()];
    assert_eq!(items[0].verdict, FitnessStatus::Train);
    rank(&mut items);
    assert_eq!(items[0].rank, Some(1));
}

#[test]
fn missing_hidden_drift_blocks_train() {
    let mut measured = measurement();
    matched_null(&mut measured);
    let item = evaluate(&measured, "lora", &thresholds(), &registry(), "run", "now").unwrap();
    assert_eq!(item.verdict, FitnessStatus::NeedsMeasurement);
    assert!(item.drift_h.is_none());
    assert!(item
        .missing_measurements
        .contains(&"hidden_drift".to_string()));
    assert!(item.why.iter().any(|line| line.contains("三元组不完整")));
}

#[test]
fn hidden_drift_is_reported_beside_damage() {
    let mut measured = measurement();
    attach_hidden(&mut measured);
    let item = evaluate(&measured, "lora", &thresholds(), &registry(), "run", "now").unwrap();
    let drift = item.drift_h.expect("hidden drift");
    assert!((drift.rel_drift_mid - 0.10).abs() < 1e-12);
    assert!((drift.rel_drift_last - 0.20).abs() < 1e-12);
    assert!((drift.cka_mid - 0.99).abs() < 1e-12);
    assert!((drift.cos_drift_mid - 0.995).abs() < 1e-12);
    assert_eq!(drift.tail_head_ratio, Some(1.5));
    assert_eq!(drift.signed_overall, Some(0.05));
    assert_eq!(drift.fisher_tail_body, Some(0.30));
    assert_eq!(drift.reference.basis, "holdout_hidden");
    assert_eq!(drift.reference.n_positions, 16);
    assert_eq!(drift.reference.mid_layers, vec![1]);
    assert_eq!(drift.reference.base_fisher_norm, Some(0.3));
    assert!(item.damage.tail_body.is_some());
}

#[test]
fn hidden_position_mismatch_is_rejected() {
    let mut measured = measurement();
    attach_hidden(&mut measured);
    measured.base_h.as_mut().unwrap().n_positions = 15;
    assert!(evaluate(&measured, "lora", &thresholds(), &registry(), "run", "now").is_err());
}

#[test]
fn hidden_signed_without_base_grad_is_rejected() {
    let mut measured = measurement();
    attach_hidden(&mut measured);
    measured.base_grad = None;
    assert!(evaluate(&measured, "lora", &thresholds(), &registry(), "run", "now").is_err());
}

#[test]
fn embed_is_support_damaged() {
    let item = evaluate(
        &measurement(),
        "embed",
        &thresholds(),
        &registry(),
        "run",
        "now",
    )
    .unwrap();
    assert_eq!(item.verdict, FitnessStatus::SupportDamaged);
    assert_eq!(item.gates[1].status, GateStatus::Fail);
    assert!(item.damage.tail_body.unwrap() > thresholds().damage_floor);
}

#[test]
fn coverage_floor_can_exclude_embed_early() {
    let mut limits = thresholds();
    limits.coverage_floor = 0.5;
    let item = evaluate(&measurement(), "embed", &limits, &registry(), "run", "now").unwrap();
    assert_eq!(item.verdict, FitnessStatus::StructurallyExcluded);
    assert_eq!(item.gates[0].status, GateStatus::Fail);
}

#[test]
fn composite_reports_negative_interaction() {
    let item = evaluate(
        &measurement(),
        "lora_embed",
        &thresholds(),
        &registry(),
        "run",
        "now",
    )
    .unwrap();
    let interaction = item.interaction.expect("composite has interaction");
    assert!((interaction.delta_delta + 0.159).abs() < 1e-9);
    assert_eq!(item.verdict, FitnessStatus::SupportDamaged);
}
