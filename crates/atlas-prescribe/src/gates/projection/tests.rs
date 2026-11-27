use super::*;
use serde_json::json;

fn solution(status: &str) -> ProjectionSolution {
    serde_json::from_value(json!({
        "schema": SCHEMA_PROJECTION_SOLUTION,
        "run": "m__c",
        "base": "hf:/models/m",
        "base_weight_hash": "abc123",
        "data": "c",
        "data_fingerprint": "sha256:def456",
        "objective": {"kind": "sft", "metric": "fisher"},
        "requirement": {
            "capability_vector": ["x"],
            "target_roles": ["attention-like"],
            "target_rungs": ["R0"],
            "must_not_degrade": []
        },
        "evidence_level": "corpus",
        "measure": {
            "basis": "structural_only",
            "denominator": "target_role_energy",
            "field_energy": 1.0,
            "target_energy": 1.0,
            "target_share": 1.0,
            "target_roles": ["attention-like"],
            "measured_rungs": ["R0"]
        },
        "candidates": [],
        "selection": {
            "operators": ["lora.attn_mlp"],
            "coverage": 1.0,
            "covered_roles": ["attention-like"],
            "uncovered_roles": {},
            "cost": 1.0,
            "fully_covered": true,
            "interaction": null
        },
        "pareto": [],
        "interactions": [],
        "diagnostics": [],
        "missing_measurements": ["matched_null"],
        "evidence": [],
        "assumptions": {
            "metric": "fisher",
            "objective_kind": "sft",
            "coverage_basis": "structural_only",
            "measured_rungs": ["R0"],
            "path_conflict_floor": -0.2,
            "support_floor": 1.0,
            "constraint": {}
        },
        "status": status,
        "why": ["测试理由"],
        "created_at": "2026-10-22T00:00:00Z"
    }))
    .expect("测试投影解必须可反序列化")
}

fn binding() -> (String, String, Vec<String>) {
    (
        "hf:/models/m".to_string(),
        "c".to_string(),
        vec!["R0".to_string(), "R2".to_string()],
    )
}

fn check_with(
    solution: &ProjectionSolution,
    model: &str,
    corpus: &str,
    rungs: &[String],
) -> Result<ProjectionCheck, GateError> {
    let weight = "abc123".to_string();
    let path = "/data/c.json".to_string();
    let fingerprint = "sha256:def456".to_string();
    check(
        solution,
        &PlanBinding {
            model_id: model,
            weight_hash: &weight,
            corpus_id: corpus,
            corpus_path: &path,
            corpus_fingerprint: &fingerprint,
            target_rungs: rungs,
        },
    )
}

#[test]
fn covered_does_not_block() {
    let (model, corpus, rungs) = binding();
    let check = check_with(&solution("structurally_covered"), &model, &corpus, &rungs)
        .expect("绑定应通过");
    assert!(!check.blocks);
    assert_eq!(check.assessment.evidence_level, EvidenceLevel::Corpus);
    assert_eq!(check.missing, vec!["matched_null".to_string()]);
}

#[test]
fn non_covered_status_blocks() {
    for status in [
        "structurally_excluded",
        "insufficient_coverage",
        "path_conflict",
        "needs_interaction_measurement",
        "pareto",
    ] {
        let (model, corpus, rungs) = binding();
        let check = check_with(&solution(status), &model, &corpus, &rungs).expect("绑定应通过");
        assert!(check.blocks, "{status} 必须禁止推荐");
    }
}

#[test]
fn cross_model_is_rejected() {
    let (_, corpus, rungs) = binding();
    let error = check_with(
        &solution("structurally_covered"),
        "hf:/models/other",
        &corpus,
        &rungs,
    )
    .expect_err("跨模型必须拒绝");
    assert!(matches!(error, GateError::Projection(_)));
}

#[test]
fn target_rung_outside_plan_is_rejected() {
    let (model, corpus, _) = binding();
    let rungs = vec!["R0".to_string()];
    let mut value = serde_json::to_value(solution("structurally_covered")).expect("可序列化");
    value["requirement"]["target_rungs"] = json!(["R0", "R5"]);
    let solution: ProjectionSolution = serde_json::from_value(value).expect("可反序列化");
    let error =
        check_with(&solution, &model, &corpus, &rungs).expect_err("目标档不匹配必须拒绝");
    assert!(matches!(error, GateError::Projection(_)));
}

#[test]
fn fingerprint_mismatch_is_rejected() {
    let (model, corpus, rungs) = binding();
    let mut value = serde_json::to_value(solution("structurally_covered")).expect("可序列化");
    value["data_fingerprint"] = json!("sha256:ffff");
    let solution: ProjectionSolution = serde_json::from_value(value).expect("可反序列化");
    let error = check_with(&solution, &model, &corpus, &rungs).expect_err("指纹不一致必须拒绝");
    assert!(matches!(error, GateError::Projection(_)));
}
