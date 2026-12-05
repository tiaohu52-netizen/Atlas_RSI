//! 仪器失效集的正反例：失效集合与增量被改即被拒。

use super::*;

// ---- recursion.instrument_invalidation_sound ----

use atlas_recursion::{invalidate_instrument, ArtifactDependency, InvalidationRequest, compute_instrument_state, InstrumentFaces};

fn invalidation_value() -> Value {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let before = compute_instrument_state(&faces);
    let mut after_faces = faces.clone();
    after_faces.rules.push("recursion.transition_sound".into());
    let after = compute_instrument_state(&after_faces);
    let request = InvalidationRequest {
        before,
        after,
        artifacts: vec![
            ArtifactDependency {
                id: "plan-cache".into(),
                kind: "plan".into(),
                requires: vec!["rule_digest".into()],
            },
            ArtifactDependency {
                id: "witness".into(),
                kind: "witness".into(),
                requires: vec!["formula_digest".into()],
            },
        ],
        provenance: "check-test".into(),
    };
    serde_json::to_value(invalidate_instrument(request).unwrap()).unwrap()
}

#[test]
fn invalidation_passes_the_rule() {
    let value = invalidation_value();
    let violations = check_instrument_invalidation_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
    assert_eq!(value["delta"], json!(["rule_digest"]));
    assert_eq!(value["invalidated"], json!(["plan-cache"]));
    assert_eq!(value["retained"], json!(["witness"]));
}

#[test]
fn tampered_invalidated_set_fails() {
    let mut value = invalidation_value();
    value["invalidated"] = json!([]);
    value["retained"] = json!(["plan-cache", "witness"]);
    let violations = check_instrument_invalidation_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("invalidated")),
        "{violations:?}"
    );
}

#[test]
fn tampered_delta_fails() {
    let mut value = invalidation_value();
    value["delta"] = json!([]);
    let violations = check_instrument_invalidation_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("delta")),
        "{violations:?}"
    );
}

#[test]
fn unknown_dependency_face_fails() {
    let mut value = invalidation_value();
    value["artifacts"][0]["requires"] = json!(["not_a_face"]);
    let violations = check_instrument_invalidation_sound(&value);
    assert!(
        violations.iter().any(|v| v.message.contains("未知仪器面")),
        "{violations:?}"
    );
}

#[test]
fn malformed_invalidation_is_reported() {
    let violations =
        check_instrument_invalidation_sound(&json!({"schema": "atlas.instrument_invalidation/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

