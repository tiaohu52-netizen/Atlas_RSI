//! 信封四类产物复算规则：正例 + 每条规则一个「记录与声明对不上」的负例。
//!
//! 正例产物由 `atlas-envelope` 的判定入口对夹具请求现算，再内嵌回请求 ——
//! 复算必须逐字段一致。负例只坏一处（记录字段与声明输入脱节，或请求缺席），
//! 断言违规消息点名了具体字段。夹具刻意让 requirement id（`req_nll`）与
//! 统计量 id（`nll`）不同名，锁住「谓词按统计量 id 匹配」这条口径。

use super::*;
use atlas_envelope::{
    assess_answerability, assess_sensitivity, assess_validity, search_witness,
    AnswerableEnvelope, AnswerableRequest, ConclusionRecord, ContentRef, DependencyFacet,
    EvidenceRef, EvidenceSummary, HypothesisClass, MethodDimension, MethodObservation,
    MethodProtocol, ModelChange, NumberRef, ObservationConstraint, Predicate,
    RevalidationRequest, SensitivityRequest, StatisticIdentity, StatisticRequirement,
    StatisticValue, TargetQuestion, WitnessCandidate, WitnessRequest, WitnessTarget,
};

fn content(kind: &str, value: &str) -> ContentRef {
    ContentRef {
        kind: kind.to_string(),
        value: value.to_string(),
    }
}

fn number_ref(value: f64, unit: &str) -> NumberRef {
    NumberRef {
        value,
        unit: Some(unit.to_string()),
        reference: Some("work/e2e/margin.json".into()),
        declared_by: Some("fixture".into()),
    }
}

fn identity(id: &str) -> StatisticIdentity {
    StatisticIdentity {
        id: id.to_string(),
        quantity: "intervene.nll".into(),
        unit: Some("nll".into()),
        estimator: Some("readout".into()),
        scope: None,
        pathway: None,
        condition: None,
        model: None,
    }
}

/// 记录产物 + 内嵌请求 —— 四条复算规则约定的产物形状。
fn embedded(recorded: Value, request: Value) -> Value {
    let mut object = recorded.as_object().expect("判定产物必须是对象").clone();
    object.insert("request".into(), request);
    Value::Object(object)
}

// ---- envelope.assessment_consistency ----

fn answerable_request() -> AnswerableRequest {
    AnswerableRequest {
        schema: atlas_envelope::schema::SCHEMA_ANSWERABLE_REQUEST.into(),
        id: "request.nll".into(),
        envelope: AnswerableEnvelope {
            schema: atlas_envelope::schema::SCHEMA_ANSWERABLE_ENVELOPE.into(),
            id: "scope.nll".into(),
            problem_family: "nll".into(),
            target_question: TargetQuestion {
                id: "q".into(),
                statement: "is the declared nll reading measured?".into(),
            },
            requirements: vec![StatisticRequirement {
                id: "req_nll".into(),
                role: "measurement".into(),
                required: true,
                identity: identity("nll"),
                accepted_statuses: vec!["ok".into()],
                min_precision: None,
                truncation: None,
            }],
            assumptions: vec!["same tokenizer caliber".into()],
            predicate: Predicate::Has {
                statistic: "nll".into(),
            },
            invalidation: Vec::new(),
        },
        evidence: EvidenceSummary {
            schema: atlas_envelope::schema::SCHEMA_EVIDENCE_SUMMARY.into(),
            id: "evidence.nll".into(),
            model: content("weights_sha256", "aaaa"),
            statistics: vec![StatisticValue {
                identity: identity("nll"),
                status: "ok".into(),
                value: Some(4.5),
                uncertainty: None,
                truncation: None,
                evidence: Some(EvidenceRef {
                    id: "work/e2e/backend.json".into(),
                    schema: "atlas.backend_result/1".into(),
                    digest: Some("sha256:abc".into()),
                }),
            }],
        },
    }
}

fn assessment_artifact() -> Value {
    let request = answerable_request();
    let recorded = serde_json::to_value(
        assess_answerability(&request).expect("夹具请求应能判定"),
    )
    .expect("判定产物应能序列化");
    embedded(recorded, serde_json::to_value(&request).unwrap())
}

#[test]
fn assessment_reproduced_from_embedded_request_is_quiet() {
    let report = check_artifact("evidence_assessment", &assessment_artifact());
    assert!(
        entry_of(&report, "envelope.assessment_consistency").ok,
        "由同一声明复算得出的判定不该被拦：{:?}",
        entry_of(&report, "envelope.assessment_consistency").details
    );
}

#[test]
fn assessment_recorded_answerable_against_empty_evidence_is_flagged() {
    let mut artifact = assessment_artifact();
    // 只坏一处：内嵌请求的证据清空，记录仍声称 answerable 且 req_nll 满足。
    artifact["request"]["evidence"]["statistics"] = json!([]);
    let report = check_artifact("evidence_assessment", &artifact);
    assert_rule_fired(&report, "envelope.assessment_consistency");
    assert_others_quiet(&report, "envelope.assessment_consistency");
    let entry = entry_of(&report, "envelope.assessment_consistency");
    assert!(
        entry.details.iter().any(|d| d.contains("`status`")),
        "消息必须点名 status：{:?}",
        entry.details
    );
    assert!(
        entry.details.iter().any(|d| d.contains("`missing`")),
        "消息必须点名 missing：{:?}",
        entry.details
    );
}

#[test]
fn assessment_without_embedded_request_is_flagged() {
    let mut artifact = assessment_artifact();
    artifact.as_object_mut().unwrap().remove("request");
    let report = check_artifact("evidence_assessment", &artifact);
    assert_rule_fired(&report, "envelope.assessment_consistency");
    let entry = entry_of(&report, "envelope.assessment_consistency");
    assert!(
        entry.details.iter().any(|d| d.contains("`request`")),
        "缺声明输入的消息必须点名 request：{:?}",
        entry.details
    );
}

// ---- envelope.update_consistency ----

fn revalidation_request() -> RevalidationRequest {
    RevalidationRequest {
        schema: atlas_envelope::schema::SCHEMA_REVALIDATION_REQUEST.into(),
        id: "request.revalidate".into(),
        conclusion: ConclusionRecord {
            schema: atlas_envelope::schema::SCHEMA_CONCLUSION_RECORD.into(),
            id: "conclusion.nll-drop".into(),
            statement: "nll drops after the intervention".into(),
            level: "observation".into(),
            margin: Some(number_ref(0.5, "ratio")),
            dependencies: vec![DependencyFacet {
                kind: "model".into(),
                id: "m".into(),
                content: Some(content("weights_sha256", "aaaa")),
            }],
            dependencies_complete: true,
            evidence: Vec::new(),
        },
        change: ModelChange {
            schema: atlas_envelope::schema::SCHEMA_MODEL_CHANGE.into(),
            id: "change.step-1000".into(),
            change_kind: "parameter_update".into(),
            from: content("weights_sha256", "aaaa"),
            to: content("weights_sha256", "bbbb"),
            changed: vec![DependencyFacet {
                kind: "corpus".into(),
                id: "d1".into(),
                content: Some(content("fs_digest", "d1-digest")),
            }],
            declared_bound: Some(number_ref(0.4, "ratio")),
        },
    }
}

fn update_artifact() -> Value {
    let request = revalidation_request();
    let recorded = serde_json::to_value(assess_validity(&request).expect("夹具应能判定"))
        .expect("判定产物应能序列化");
    embedded(recorded, serde_json::to_value(&request).unwrap())
}

#[test]
fn update_reproduced_from_embedded_request_is_quiet() {
    let report = check_artifact("update_assessment", &update_artifact());
    assert!(
        entry_of(&report, "envelope.update_consistency").ok,
        "bound<=margin 且复算为 bounded 的产物不该被拦：{:?}",
        entry_of(&report, "envelope.update_consistency").details
    );
}

#[test]
fn update_recorded_unaffected_with_reproduced_overlap_is_flagged() {
    let mut artifact = update_artifact();
    // 只坏一处：模型内容 from!=to 且依赖旧内容，复算必是 bounded；记录写成 unaffected。
    artifact["status"] = json!("unaffected");
    let report = check_artifact("update_assessment", &artifact);
    assert_rule_fired(&report, "envelope.update_consistency");
    assert_others_quiet(&report, "envelope.update_consistency");
    let entry = entry_of(&report, "envelope.update_consistency");
    assert!(
        entry.details.iter().any(|d| d.contains("`status`")),
        "消息必须点名 status：{:?}",
        entry.details
    );
}

// ---- envelope.witness_consistency ----

fn witness_request() -> WitnessRequest {
    WitnessRequest {
        schema: atlas_envelope::schema::SCHEMA_WITNESS_REQUEST.into(),
        id: "request.witness".into(),
        hypothesis: HypothesisClass {
            id: "h.linear-quadratic".into(),
            candidates: vec![
                WitnessCandidate {
                    id: "f".into(),
                    name: "f".into(),
                    formula: "formula f(x: scalar) -> scalar = x".into(),
                },
                WitnessCandidate {
                    id: "g".into(),
                    name: "g".into(),
                    formula: "formula g(x: scalar) -> scalar = x + x * (x - 1)".into(),
                },
            ],
            assumptions: vec!["候选都是标量函数".into()],
        },
        observations: vec![
            ObservationConstraint {
                id: "o0".into(),
                input: 0.0,
                expected: 0.0,
                tolerance: 0.0,
            },
            ObservationConstraint {
                id: "o1".into(),
                input: 1.0,
                expected: 1.0,
                tolerance: 0.0,
            },
        ],
        target: WitnessTarget {
            id: "q2".into(),
            input: 2.0,
        },
        mismatch_tolerance: 0.5,
    }
}

fn witness_artifact() -> Value {
    let request = witness_request();
    let recorded = serde_json::to_value(search_witness(&request).expect("夹具应能搜索"))
        .expect("见证产物应能序列化");
    embedded(recorded, serde_json::to_value(&request).unwrap())
}

#[test]
fn witness_reproduced_from_embedded_request_is_quiet() {
    let report = check_artifact("executable_witness", &witness_artifact());
    assert!(
        entry_of(&report, "envelope.witness_consistency").ok,
        "由声明候选类重评出的 verified 见证不该被拦：{:?}",
        entry_of(&report, "envelope.witness_consistency").details
    );
}

#[test]
fn witness_recorded_admissible_candidate_that_is_not_reproduced_is_flagged() {
    let mut artifact = witness_artifact();
    // 只坏一处：记录把声明之外的候选 h 也列成 admissible。
    artifact["admissible"] = json!(["f", "g", "h"]);
    let report = check_artifact("executable_witness", &artifact);
    assert_rule_fired(&report, "envelope.witness_consistency");
    assert_others_quiet(&report, "envelope.witness_consistency");
    let entry = entry_of(&report, "envelope.witness_consistency");
    assert!(
        entry.details.iter().any(|d| d.contains("`admissible`")),
        "消息必须点名 admissible：{:?}",
        entry.details
    );
}

// ---- envelope.sensitivity_consistency ----

fn sensitivity_request() -> SensitivityRequest {
    let observation =
        |id: &str, alignment: &str, window: &str, value: f64, conclusion: &str| {
            MethodObservation {
                id: id.into(),
                variant: vec![
                    atlas_envelope::DimensionVariant {
                        dimension: "alignment".into(),
                        value: alignment.into(),
                    },
                    atlas_envelope::DimensionVariant {
                        dimension: "window".into(),
                        value: window.into(),
                    },
                ],
                statistic: "intervene.nll".into(),
                value: Some(value),
                conclusion: Some(conclusion.into()),
                controls: vec!["same_weights_sha256".into()],
            }
        };
    SensitivityRequest {
        schema: atlas_envelope::schema::SCHEMA_SENSITIVITY_REQUEST.into(),
        id: "request.sensitivity".into(),
        protocol: MethodProtocol {
            schema: atlas_envelope::schema::SCHEMA_METHOD_PROTOCOL.into(),
            id: "protocol.alignment".into(),
            dimensions: vec![
                MethodDimension {
                    name: "alignment".into(),
                    variants: vec!["next_token".into(), "double_shift".into()],
                },
                MethodDimension {
                    name: "window".into(),
                    variants: vec!["full".into(), "last_half".into()],
                },
            ],
            required_controls: vec!["same_weights_sha256".into()],
            declared_tolerance: None,
        },
        observations: vec![
            observation("o1", "next_token", "full", 4.13, "exceeds"),
            observation("o2", "double_shift", "full", 4.10, "within"),
            observation("o3", "next_token", "last_half", 4.13, "exceeds"),
            observation("o4", "double_shift", "last_half", 4.10, "within"),
        ],
    }
}

fn sensitivity_artifact() -> Value {
    let request = sensitivity_request();
    let recorded =
        serde_json::to_value(assess_sensitivity(&request).expect("夹具应能判定"))
            .expect("敏感性产物应能序列化");
    embedded(recorded, serde_json::to_value(&request).unwrap())
}

#[test]
fn sensitivity_reproduced_from_embedded_request_is_quiet() {
    let report = check_artifact("method_sensitivity", &sensitivity_artifact());
    assert!(
        entry_of(&report, "envelope.sensitivity_consistency").ok,
        "由声明网格与结论标签复算出的 sensitive 不该被拦：{:?}",
        entry_of(&report, "envelope.sensitivity_consistency").details
    );
}

#[test]
fn sensitivity_recorded_stable_despite_declared_flip_is_flagged() {
    let mut artifact = sensitivity_artifact();
    // 只坏一处：alignment 维度上声明的结论标签互相翻转，复算必是 sensitive；记录写成 stable。
    artifact["status"] = json!("stable");
    let report = check_artifact("method_sensitivity", &artifact);
    assert_rule_fired(&report, "envelope.sensitivity_consistency");
    assert_others_quiet(&report, "envelope.sensitivity_consistency");
    let entry = entry_of(&report, "envelope.sensitivity_consistency");
    assert!(
        entry.details.iter().any(|d| d.contains("`status`")),
        "消息必须点名 status：{:?}",
        entry.details
    );
}

// ---- 注册即接线 ----

#[test]
fn envelope_rules_are_registered_with_their_artifact_kinds() {
    for (id, kind) in [
        ("envelope.assessment_consistency", "evidence_assessment"),
        ("envelope.update_consistency", "update_assessment"),
        ("envelope.witness_consistency", "executable_witness"),
        ("envelope.sensitivity_consistency", "method_sensitivity"),
    ] {
        let rule = rule_by_id(id).unwrap_or_else(|| panic!("规则 {id} 没有注册进规则表"));
        assert_eq!(rule.kind, kind, "规则 {id} 的 kind 必须是产物种类 {kind}");
        assert!(
            lint_rules().iter().any(|r| r.id == id),
            "规则 {id} 不在 lint 表里（一致性规则属于语义 lint 层）"
        );
        assert!(
            rules_for_kind(kind).iter().any(|r| r.id == id),
            "kind `{kind}` 的规则表里没有 {id}"
        );
    }
}
