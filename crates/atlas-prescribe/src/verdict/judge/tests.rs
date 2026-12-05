use std::collections::BTreeMap;

use super::super::field::{FieldArtifact, FieldCorpus, FieldModel, FieldModule, FieldSummary};
use super::super::registry::OperatorRegistry;
use super::*;

/// 测试用显式策略：生产代码不再提供 `Default`，阈值必须由调用方给出。
fn test_thresholds() -> Thresholds {
    Thresholds {
        struct_floor: 0.95,
        role_floor: 0.05,
        capacity_floor: 0.85,
        capacity_null_gap: 0.05,
        path_conflict_floor: -0.20,
        support_floor: 1.0,
    }
}

fn module(role: &str, energy: f64, path: f64) -> FieldModule {
    FieldModule {
        module: format!("m.{role}"),
        role: role.to_string(),
        weight_numel: 100.0,
        layer: None,
        response_rms_weight: None,
        target_rms_weight: (energy / 100.0).sqrt(),
        reach_lora: u8::from(role == "attn" || role == "mlp"),
        best_capture_r: Some(0.95),
        random_capture_r: Some(0.03),
        cos_response_path: Some(path),
    }
}

fn field(parts: &[(&str, f64, f64)]) -> FieldArtifact {
    let total: f64 = parts.iter().map(|(_, e, _)| *e).sum();
    FieldArtifact {
        schema: "atlas.field.probe/1".to_string(),
        model: FieldModel {
            id: "hf:/tmp/model".to_string(),
        },
        corpus: FieldCorpus {
            id: "/tmp/corpus.json".to_string(),
        },
        summary: FieldSummary {
            target_energy_total: total,
            reachable_energy_frac: 0.0,
        },
        field: BTreeMap::from([("null".to_string(), "random rank-8 capture".to_string())]),
        modules: parts
            .iter()
            .map(|(role, e, path)| module(role, *e, *path))
            .collect(),
    }
}

fn run(f: &FieldArtifact, id: &str) -> Verdict {
    let registry = OperatorRegistry::builtin();
    judge(
        f,
        registry.get(id).unwrap(),
        None,
        &test_thresholds(),
        "r",
        "t",
        &[],
    )
    .unwrap()
}

#[test]
fn gpt2_embed_gap_excludes_lora() {
    let f = field(&[("embed", 95.0, 0.1), ("attn", 3.0, 0.4), ("mlp", 2.0, 0.3)]);
    let v = run(&f, "lora.attn_mlp");
    assert_eq!(v.verdict, VerdictStatus::StructurallyExcluded);
    assert_eq!(v.confidence, VerdictConfidence::High);
    assert!((v.coverage.value.get().unwrap() - 0.05).abs() < 1e-9);
    assert!(v.coverage.gaps["embed"] > 0.9);
    assert_eq!(v.module_coverage.len(), 3);
    assert!(v
        .module_coverage
        .iter()
        .any(|m| m.role == "embed" && !m.covered));
    assert_eq!(v.coverage.basis, "structural_only");
}

#[test]
fn qwen_ssm_gap_excludes_lora() {
    let f = field(&[
        ("mlp", 52.0, -0.5),
        ("ssm", 33.0, -0.5),
        ("attn", 9.0, -0.4),
        ("embed", 6.0, -0.4),
    ]);
    let v = run(&f, "lora.attn_mlp");
    assert_eq!(v.verdict, VerdictStatus::StructurallyExcluded);
    assert!(v.coverage.gaps["ssm"] > 0.3);
}

#[test]
fn embed_adapter_on_gpt2_needs_probe() {
    let f = field(&[("embed", 95.0, 0.1), ("attn", 3.0, 0.4), ("mlp", 2.0, 0.3)]);
    let v = run(&f, "embed.adapter");
    assert_eq!(v.verdict, VerdictStatus::NeedsProbe);
    assert!(v.missing_measurements.contains(&"reach_func".to_string()));
}

#[test]
fn fully_covered_lora_with_path_conflict_is_pareto() {
    let f = field(&[("attn", 60.0, -0.5), ("mlp", 40.0, -0.5)]);
    let v = run(&f, "lora.attn_mlp");
    assert_eq!(v.verdict, VerdictStatus::Pareto);
    assert!(v.reach.budget.unwrap() > 0.9);
}

#[test]
fn fully_covered_lora_without_null_needs_probe() {
    let f = field(&[("attn", 60.0, 0.2), ("mlp", 40.0, 0.2)]);
    let v = run(&f, "lora.attn_mlp");
    assert_eq!(v.verdict, VerdictStatus::NeedsProbe);
    assert!(v.missing_measurements.contains(&"matched_null".to_string()));
}

#[test]
fn low_capacity_is_reported() {
    let mut f = field(&[("attn", 60.0, 0.2), ("mlp", 40.0, 0.2)]);
    for m in &mut f.modules {
        m.best_capture_r = Some(0.5);
    }
    let v = run(&f, "lora.attn_mlp");
    assert_eq!(v.verdict, VerdictStatus::CapacityLimited);
}

#[test]
fn support_without_profile_reports_unmeasured_coverage() {
    // 支撑可达率未测 ⇒ coverage 数值必须未测（缺省），不得发布成 0.0；
    // 同一分支的文本明写「未测」，数值不能自相矛盾。
    let f = field(&[("attn", 60.0, 0.2), ("mlp", 40.0, 0.2)]);
    let v = run(&f, "ngram.table");
    assert_eq!(v.verdict, VerdictStatus::NeedsProbe);
    assert!(v.missing_measurements.contains(&"reach_supp".to_string()));
    assert!(v.why.iter().any(|line| line.contains("支撑可达率未测")));
    assert_eq!(v.coverage.value.get(), None);
    // CLI 侧按数值宽度打印这个槽：未测时必须打印「未测」，不能打印 0.0000。
    assert_eq!(format!("{}", v.coverage.value), "未测");
    // 未测的数值不进 JSON（缺省，不是 0.0）。
    let json = serde_json::to_value(&v).expect("serialize verdict");
    assert!(json["coverage"].get("value").is_none(), "{json:#?}");
}

#[test]
fn every_registered_operator_produces_a_verdict() {
    let f = field(&[("attn", 60.0, 0.2), ("mlp", 40.0, 0.2)]);
    let registry = OperatorRegistry::builtin();
    for spec in registry.all() {
        let v = judge(&f, spec, None, &test_thresholds(), "r", "t", &[]).unwrap();
        assert_eq!(v.schema, SCHEMA_VERDICT);
        assert_eq!(v.operator, spec.id);
    }
}

#[test]
fn external_operator_evidence_is_recorded() {
    let f = field(&[("embed", 95.0, 0.1), ("attn", 3.0, 0.4), ("mlp", 2.0, 0.3)]);
    let spec = OperatorSpec {
        id: "embed.lora".to_string(),
        kind: OperatorKind::Tangent,
        target_roles: vec!["embed-like".to_string()],
        aliases: vec!["embed".to_string()],
        measured_rank: Some(8),
        origin: OperatorOrigin::External,
        evidence: vec!["atlas.fitness_test/1:test".to_string()],
    };
    let context = vec!["sha256:abc registry=/tmp/r.json".to_string()];
    let v = judge(&f, &spec, None, &test_thresholds(), "r", "t", &context).unwrap();
    assert!(v
        .evidence
        .contains(&"registry:external=embed.lora".to_string()));
    assert!(v
        .evidence
        .contains(&"registry:evidence=atlas.fitness_test/1:test".to_string()));
    assert!(v.evidence.contains(&context[0]));
    assert_eq!(v.operator, "embed.lora");
}
