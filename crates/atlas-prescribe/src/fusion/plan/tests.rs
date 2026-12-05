use std::collections::BTreeMap;

use super::*;
use crate::verdict::field::{FieldCorpus, FieldModel, FieldModule, FieldSummary};
use crate::verdict::FieldArtifact;

fn module(role: &str, layer: i32, energy: f64, reach: bool, cos: f64) -> FieldModule {
    let numel = 100.0;
    FieldModule {
        module: format!("{role}.{layer}"),
        role: role.to_string(),
        weight_numel: numel,
        layer: Some(layer),
        target_rms_weight: (energy / numel).sqrt(),
        response_rms_weight: Some((energy / numel).sqrt()),
        reach_lora: u8::from(reach),
        best_capture_r: None,
        random_capture_r: None,
        cos_response_path: Some(cos),
    }
}

fn field(id: &str, modules: Vec<FieldModule>) -> FieldArtifact {
    let total: f64 = modules
        .iter()
        .map(|m| m.target_rms_weight.powi(2) * m.weight_numel)
        .sum();
    let reachable: f64 = modules
        .iter()
        .filter(|m| m.reach_lora != 0)
        .map(|m| m.target_rms_weight.powi(2) * m.weight_numel)
        .sum();
    FieldArtifact {
        schema: crate::verdict::SCHEMA_FIELD_PROBE.to_string(),
        model: FieldModel { id: id.to_string() },
        corpus: FieldCorpus {
            id: "corpus".to_string(),
        },
        summary: FieldSummary {
            target_energy_total: total,
            reachable_energy_frac: reachable / total,
        },
        field: BTreeMap::new(),
        modules,
    }
}

fn small(cos: f64) -> FieldArtifact {
    field(
        "small",
        vec![
            module("embed", -1, 20.0, false, cos),
            module("ssm", 0, 40.0, false, cos),
            module("ssm", 1, 10.0, false, cos),
            module("mlp", 2, 30.0, true, cos),
        ],
    )
}

fn big(cos: f64) -> FieldArtifact {
    field(
        "big",
        vec![
            module("embed", -1, 20.0, false, cos),
            module("mlp", 0, 20.0, true, cos),
            module("ssm", 0, 30.0, false, cos),
            module("ssm", 1, 10.0, false, cos),
            module("mlp", 2, 20.0, true, cos),
        ],
    )
}

fn cka() -> FusionCka {
    let mut table = BTreeMap::new();
    table.insert(
        "1".to_string(),
        [("0", 0.90), ("1", 0.90), ("2", 0.90)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    );
    table.insert(
        "2".to_string(),
        [("0", 0.95), ("1", 0.40), ("2", 0.92)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    );
    FusionCka {
        schema: SCHEMA_FUSION_CKA.to_string(),
        cka: table,
    }
}

fn thresholds() -> FusionThresholds {
    FusionThresholds {
        cka_floor: 0.85,
        probe_floor: 0.50,
        path_floor: -0.20,
        path_veto_floor: -0.50,
        min_tap: 1,
        budget: 1,
        top: 12,
        sensitivity_floors: vec![0.90, 0.85, 0.80, 0.70, 0.60, 0.50],
    }
}

#[test]
fn a_module_without_response_energy_is_named_not_folded_to_zero() {
    let mut small_field = small(0.2);
    small_field.modules[0].response_rms_weight = None;
    let err = plan_fusion(
        &small_field,
        &big(0.25),
        &cka(),
        thresholds(),
        "2026-10-22T00:00:00Z",
    )
    .expect_err("缺 response_rms_weight 时必须具名报错");
    assert!(
        err.contains("response_rms_weight"),
        "错误必须点名缺测字段，实际：{err}"
    );
}

fn plan(cos_big: f64, cos_small: f64) -> FusionPlan {
    plan_fusion(
        &small(cos_small),
        &big(cos_big),
        &cka(),
        thresholds(),
        "2026-10-22T00:00:00Z",
    )
    .expect("规划应成功")
}

#[test]
fn picks_earliest_reachable_bridge_and_reports_union() {
    let plan = plan(0.25, 0.2);
    let site = plan
        .possibility
        .max_structural_site
        .as_ref()
        .expect("应有桥位");
    assert_eq!((site.small_layer, site.big_tap), (0, 1));
    assert_eq!(site.status, CandidateStatus::Eligible);
    assert!((plan.possibility.max_structural_reach_frac.unwrap() - 0.80).abs() < 1e-9);
    assert_eq!(plan.selected.len(), 1);
    let chosen = &plan.selected[0];
    assert_eq!((chosen.small_layer, chosen.big_tap), (0, 1));
    assert!((chosen.newly_covered_share - 0.50).abs() < 1e-9);
    assert!((chosen.union_reach_frac - 0.80).abs() < 1e-9);
    assert!(
        (chosen.union_reach_frac - plan.possibility.max_structural_reach_frac.unwrap()).abs()
            < 1e-9
    );
    assert_eq!(chosen.interface, InterfaceClass::CausalCrossAttention);
    assert!((chosen.role_share["ssm"] - 0.50).abs() < 1e-9);
    assert_eq!(plan.candidates[0].status, CandidateStatus::Eligible);
}

#[test]
fn embed_deficit_is_never_bridge_covered() {
    let plan = plan(0.25, 0.2);
    let embed = plan
        .regions
        .iter()
        .find(|r| r.role == "embed")
        .expect("应有 embed 区域");
    assert!((embed.deficit_share - 0.20).abs() < 1e-9);
    assert!(!embed.bridge_covered);
    assert!(plan
        .missing_measurements
        .iter()
        .any(|m| m.contains("embed 欠能")));
}

#[test]
fn tap_must_not_be_shallower_than_site() {
    let plan = plan(0.25, 0.2);
    assert!(!plan.candidates.iter().any(|c| c.big_tap < c.small_layer));
}

#[test]
fn cka_below_probe_floor_is_excluded() {
    let plan = plan(0.25, 0.2);
    assert!(!plan
        .candidates
        .iter()
        .any(|c| c.small_layer == 1 && c.big_tap == 2));
}

#[test]
fn path_below_floor_needs_probe_and_blocks_selection() {
    let plan = plan(-0.30, 0.2);
    assert!(plan.possibility.gate_pass_site.is_none());
    let site = plan
        .possibility
        .conditional_site
        .as_ref()
        .expect("应有条件最优");
    assert_eq!((site.small_layer, site.big_tap), (0, 1));
    assert_eq!(site.status, CandidateStatus::NeedsProbe);
    assert!(plan.possibility.max_structural_reach_frac.unwrap() > 0.79);
    assert!(plan.selected.is_empty());
    assert!(plan
        .missing_measurements
        .iter()
        .any(|m| m.contains("没有候选同时过")));
}

#[test]
fn path_below_veto_excludes_everything() {
    let plan = plan(-0.60, 0.2);
    assert!(plan.possibility.max_structural_site.is_none());
    assert!(plan.possibility.conditional_site.is_none());
    assert!(plan.candidates.is_empty());
    assert!(plan.selected.is_empty());
    assert!(plan.regions.iter().all(|r| !r.bridge_covered));
}

#[test]
fn budget_two_saturates_at_one_bridge() {
    let mut t = thresholds();
    t.budget = 2;
    let plan = plan_fusion(&small(0.2), &big(0.25), &cka(), t, "2026-10-22T00:00:00Z")
        .expect("规划应成功");
    assert_eq!(plan.selected.len(), 1);
    let chosen = &plan.selected[0];
    assert_eq!((chosen.small_layer, chosen.big_tap), (0, 1));
    assert!((chosen.union_reach_frac - 0.80).abs() < 1e-9);
}

#[test]
fn threshold_snapshot_is_honored() {
    let mut t = thresholds();
    t.cka_floor = 0.96;
    let plan = plan_fusion(&small(0.2), &big(0.25), &cka(), t, "2026-10-22T00:00:00Z")
        .expect("规划应成功");
    assert!(plan.possibility.gate_pass_site.is_none());
    assert_eq!(plan.assumptions.cka_floor, 0.96);
}

#[test]
fn rejects_energy_summary_mismatch() {
    let mut bad = small(0.2);
    bad.summary.target_energy_total += 1.0;
    let err = plan_fusion(
        &bad,
        &big(0.25),
        &cka(),
        thresholds(),
        "2026-10-22T00:00:00Z",
    )
    .expect_err("能量不一致必须报错");
    assert!(err.contains("不一致"));
}

#[test]
fn sensitivity_floors_are_required_and_validated() {
    let mut t = thresholds();
    t.sensitivity_floors.clear();
    assert!(t.validate().is_err());
    t.sensitivity_floors = vec![1.5];
    assert!(t.validate().is_err());
    t.sensitivity_floors = vec![0.7];
    assert!(t.validate().is_ok());
}

#[test]
fn sensitivity_rows_use_the_supplied_floors() {
    let mut t = thresholds();
    t.sensitivity_floors = vec![0.70];
    let plan = plan_fusion(&small(0.2), &big(0.25), &cka(), t, "2026-10-22T00:00:00Z")
        .expect("规划应成功");
    assert_eq!(plan.sensitivity.len(), 1);
    assert!((plan.sensitivity[0].cka_floor - 0.70).abs() < 1e-12);
}
