//! 内核改进计划编排的正反例：阶段、次阶段、完整性与授权被改即被拒。

use super::*;

// ---- recursion.kernel_improvement_plan_sound ----

use atlas_recursion::{
    improve_kernel, compute_instrument_state, EVIDENCE_SATISFIED, InstrumentFaces,
    KernelImproveRequest, Ratification, StageEvidence, SCHEMA_KERNEL_IMPROVE_REQUEST,
    STAGE_CALIBRATION, STAGE_DIVERGENCE, STAGE_GATE, STAGE_INVALIDATION, STAGE_REVALIDATION,
};

fn ratification() -> Ratification {
    Ratification {
        approved: true,
        adjudicator: "user".into(),
        code_version: "v2".into(),
        reference: "record:ratification.1".into(),
    }
}

fn kernel_plan_value_with(record: Option<Ratification>) -> Value {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let stage = |name: &str| StageEvidence {
        stage: name.into(),
        status: EVIDENCE_SATISFIED.into(),
        reference: format!("artifact:{name}.1"),
    };
    let request = KernelImproveRequest {
        schema: SCHEMA_KERNEL_IMPROVE_REQUEST.into(),
        proposal: evidence_proposal(&["divergence", "calibration"]),
        instrument: compute_instrument_state(&faces),
        evidence: vec![
            stage(STAGE_DIVERGENCE),
            stage(STAGE_CALIBRATION),
            stage(STAGE_GATE),
            stage(STAGE_INVALIDATION),
            stage(STAGE_REVALIDATION),
        ],
        ratification: record,
        provenance: "test:check".into(),
    };
    serde_json::to_value(improve_kernel(request).expect("编排应当成功")).unwrap()
}

fn kernel_plan_value() -> Value {
    kernel_plan_value_with(Some(ratification()))
}

#[test]
fn sound_kernel_improvement_plan_passes() {
    let value = kernel_plan_value();
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["complete"], json!(true));
    assert_eq!(value["next_stage"], json!(""));
}

#[test]
fn kernel_plan_without_ratification_stops_at_the_action_boundary() {
    let value = kernel_plan_value_with(None);
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["complete"], json!(false));
    assert_eq!(value["next_stage"], json!("ratification"));
    assert_eq!(value["stages"][5]["status"], json!("blocked"));
}

#[test]
fn tampered_kernel_plan_stage_fails() {
    let mut value = kernel_plan_value();
    value["stages"][1]["status"] = json!("missing");
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("stages")),
        "{violations:?}"
    );
}

#[test]
fn tampered_kernel_plan_next_stage_fails() {
    let mut value = kernel_plan_value_with(None);
    value["next_stage"] = json!("gate");
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("next_stage")),
        "{violations:?}"
    );
}

#[test]
fn flipped_kernel_plan_complete_fails() {
    let mut value = kernel_plan_value_with(None);
    value["complete"] = json!(true);
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("complete")),
        "{violations:?}"
    );
}

#[test]
fn escalated_kernel_plan_authority_fails() {
    let mut value = kernel_plan_value();
    value["authority"] = json!("user_ratified");
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("authority")),
        "{violations:?}"
    );
}

#[test]
fn hidden_kernel_plan_action_boundary_fails() {
    let mut value = kernel_plan_value();
    value["action_boundary"] = json!([]);
    let violations = check_kernel_improvement_plan_sound(&value);
    assert!(
        violations
            .iter()
            .any(|v| v.message.contains("action_boundary")),
        "{violations:?}"
    );
}

#[test]
fn malformed_kernel_improvement_plan_is_reported() {
    let violations =
        check_kernel_improvement_plan_sound(&json!({"schema": "atlas.kernel_improvement_plan/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

