//! 闸证据收集的正反例：状态、计数、预览与上游指纹被改即被拒。

use super::*;

// ---- recursion.gate_evidence_collection_sound ----

use atlas_envelope::{
    assess_answerability, AnswerableEnvelope, AnswerableRequest, ContentRef, EvidenceSummary,
    Predicate, StatisticIdentity, StatisticRequirement, StatisticValue, TargetQuestion,
};
use atlas_foundry::{AxisTwin, AxisTwins, SCHEMA_FOUNDRY_AXIS_TWINS};
use atlas_recursion::{
    collect_gate_evidence, EvidenceSource, GateEvidenceRequest,
    SCHEMA_GATE_EVIDENCE_REQUEST, SOURCE_ENVELOPE_ASSESS, SOURCE_FOUNDRY_AXIS_TWINS,
};


fn twin_pair(axis: &str, realized: bool) -> AxisTwin {
    AxisTwin {
        axis: axis.into(),
        left_spec: format!("fictional_left_{axis}"),
        right_spec: format!("fictional_right_{axis}"),
        left_value: "rmsnorm".into(),
        right_value: "layernorm".into(),
        left_fingerprint: "sha256:left".into(),
        right_fingerprint: if realized {
            "sha256:right".into()
        } else {
            "sha256:left".into()
        },
        realized,
    }
}

/// 一份混合孪生报告：norm_kind 已实现、moe 未实现（诚实负结果）。
fn twins_report() -> AxisTwins {
    AxisTwins {
        schema: SCHEMA_FOUNDRY_AXIS_TWINS.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        spec_digest: "sha256:specs".into(),
        axes: vec!["norm_kind".into(), "moe".into()],
        input_ids: vec![1, 2, 3, 4],
        pairs: vec![twin_pair("norm_kind", true), twin_pair("moe", false)],
    }
}

/// envelope.assess 的真实产物（由 owning crate 现算，内嵌请求）。
fn envelope_assessment_value() -> Value {
    let identity = StatisticIdentity {
        id: "nll".into(),
        quantity: "intervene.nll".into(),
        unit: Some("nll".into()),
        estimator: Some("readout".into()),
        scope: None,
        pathway: None,
        condition: None,
        model: None,
    };
    let request = AnswerableRequest {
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
                identity: identity.clone(),
                accepted_statuses: vec!["ok".into()],
                min_precision: None,
                truncation: None,
            }],
            assumptions: vec![],
            predicate: Predicate::Has {
                statistic: "nll".into(),
            },
            invalidation: vec![],
        },
        evidence: EvidenceSummary {
            schema: atlas_envelope::schema::SCHEMA_EVIDENCE_SUMMARY.into(),
            id: "evidence.nll".into(),
            model: ContentRef {
                kind: "weights_sha256".into(),
                value: "aaaa".into(),
            },
            statistics: vec![StatisticValue {
                identity,
                status: "ok".into(),
                value: Some(4.5),
                uncertainty: None,
                truncation: None,
                evidence: None,
            }],
        },
    };
    serde_json::to_value(assess_answerability(&request).expect("夹具请求应能判定")).unwrap()
}

fn gate_evidence_value() -> Value {
    let artifact = serde_json::to_value(twins_report()).unwrap();
    let request = GateEvidenceRequest {
        schema: SCHEMA_GATE_EVIDENCE_REQUEST.into(),
        proposal: evidence_proposal(&["axis.norm_kind", "axis.moe", "envelope"]),
        sources: vec![
            EvidenceSource {
                requirement: "axis.norm_kind".into(),
                kind: SOURCE_FOUNDRY_AXIS_TWINS.into(),
                reference: "artifact:twins.1".into(),
                axis: Some("norm_kind".into()),
                artifact: artifact.clone(),
            },
            EvidenceSource {
                requirement: "axis.moe".into(),
                kind: SOURCE_FOUNDRY_AXIS_TWINS.into(),
                reference: "artifact:twins.1".into(),
                axis: Some("moe".into()),
                artifact,
            },
            EvidenceSource {
                requirement: "envelope".into(),
                kind: SOURCE_ENVELOPE_ASSESS.into(),
                reference: "artifact:assess.1".into(),
                axis: None,
                artifact: envelope_assessment_value(),
            },
        ],
        provenance: "test:check".into(),
    };
    serde_json::to_value(collect_gate_evidence(request).expect("收集应当成功")).unwrap()
}

#[test]
fn sound_gate_evidence_collection_passes() {
    let value = gate_evidence_value();
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["counts"]["requirements"], json!(3));
    assert_eq!(value["counts"]["satisfied"], json!(2));
    assert_eq!(value["counts"]["refuted"], json!(1));
    assert_eq!(value["counts"]["missing"], json!(0));
    assert_eq!(value["verdict_preview"], json!("rejected"));
    assert_eq!(value["authority"], json!("proposal"));
}

#[test]
fn tampered_gate_evidence_status_fails() {
    let mut value = gate_evidence_value();
    value["evidence"][1]["status"] = json!("satisfied");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("evidence[1].status")),
        "{violations:?}"
    );
}

#[test]
fn tampered_gate_evidence_counts_fail() {
    let mut value = gate_evidence_value();
    value["counts"]["satisfied"] = json!(3);
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("counts.satisfied")),
        "{violations:?}"
    );
}

#[test]
fn tampered_gate_evidence_preview_fails() {
    let mut value = gate_evidence_value();
    value["verdict_preview"] = json!("accepted_for_review");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("verdict_preview")),
        "{violations:?}"
    );
}

#[test]
fn tampered_upstream_artifact_inside_the_request_fails() {
    let mut value = gate_evidence_value();
    // 只改内嵌上游产物的指纹：norm_kind 立刻变成未实现，记录的 satisfied 对不上。
    value["request"]["sources"][0]["artifact"]["pairs"][0]["right_fingerprint"] =
        json!("sha256:left");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("evidence[0].status")),
        "{violations:?}"
    );
}

#[test]
fn escalated_gate_evidence_authority_fails() {
    let mut value = gate_evidence_value();
    value["authority"] = json!("user_ratified");
    let violations = check_gate_evidence_collection_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("authority")),
        "{violations:?}"
    );
}

#[test]
fn malformed_gate_evidence_collection_is_reported() {
    let violations = check_gate_evidence_collection_sound(
        &json!({"schema": "atlas.gate_evidence_collection/1"}),
    );
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

