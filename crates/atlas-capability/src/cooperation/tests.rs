use super::*;
use crate::artifacts::ArtifactRef;
use serde_json::json;
use std::collections::BTreeMap;

fn good_digest() -> String {
    format!("sha256:{}", "a".repeat(64))
}

fn artifact(schema: &str, level: &str, digest: &str) -> ArtifactRef {
    ArtifactRef {
        schema: schema.into(),
        kind: "fixture".into(),
        level: level.into(),
        precision: None,
        digest: digest.into(),
        id: "run-1".into(),
    }
}

fn base_request() -> CooperationRequest {
    CooperationRequest {
        schema: SCHEMA_COOPERATION_REQUEST.into(),
        mode: CooperationMode::Discover,
        inputs: BTreeMap::new(),
        held_inputs: BTreeMap::new(),
        targets: vec!["goal".into()],
        max_solves: 4,
        max_routes: 2,
        omit_operations: Vec::new(),
    }
}

#[test]
fn old_request_json_without_held_inputs_parses_to_empty_map() {
    let json = r#"{
        "schema": "atlas.cooperation_request/1",
        "mode": "discover",
        "inputs": {},
        "targets": ["goal"],
        "max_solves": 4,
        "max_routes": 2
    }"#;
    let request: CooperationRequest = serde_json::from_str(json).unwrap();
    assert!(request.held_inputs.is_empty());
    assert!(request.omit_operations.is_empty());
    assert_eq!(request.targets, vec!["goal".to_string()]);
    assert_eq!(request.max_solves, 4);
    assert!(held_inputs_violations(&request).is_empty());
}

#[test]
fn held_input_name_colliding_with_inline_input_is_a_named_violation() {
    let mut request = base_request();
    request.inputs.insert(
        "shared".into(),
        TypedValue {
            schema: "goal".into(),
            value: json!(1),
        },
    );
    request
        .held_inputs
        .insert("shared".into(), artifact("goal", "L2", &good_digest()));
    let violations = held_inputs_violations(&request);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("键冲突") && v.contains("shared")),
        "{violations:?}"
    );
}

#[test]
fn bad_digest_and_bad_level_are_reported_with_reference_and_field() {
    let mut request = base_request();
    request.held_inputs.insert(
        "broken".into(),
        artifact("goal", "L9", "sha256:not-a-digest"),
    );
    let violations = held_inputs_violations(&request);
    assert!(
        violations
            .iter()
            .any(|v| v.contains("held_inputs `broken`") && v.contains("digest")),
        "{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("held_inputs `broken`") && v.contains("level")),
        "{violations:?}"
    );
    assert_eq!(
        cooperation_request_violations(&request),
        held_inputs_violations(&request)
    );
}

#[test]
fn blank_held_input_name_is_a_named_violation() {
    let mut request = base_request();
    request
        .held_inputs
        .insert("   ".into(), artifact("goal", "L2", &good_digest()));
    let violations = held_inputs_violations(&request);
    assert!(
        violations.iter().any(|v| v.contains("去首尾空白后为空")),
        "{violations:?}"
    );
}
