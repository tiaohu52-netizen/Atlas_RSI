//! 仪器面与仪器状态的正反例：指纹被改或目录为空即被拒。

use super::*;

// ---- instrument.state_sound / instrument.faces_sound ----

use atlas_recursion::{compute_instrument_state, InstrumentFaces};


#[test]
fn instrument_state_passes_the_rule() {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let value = serde_json::to_value(compute_instrument_state(&faces)).unwrap();
    let violations = check_instrument_state_sound(&value);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn tampered_instrument_digest_fails() {
    let faces: InstrumentFaces = serde_json::from_value(instrument_faces_value()).unwrap();
    let mut state = compute_instrument_state(&faces);
    state.catalog_digest = "sha256:short".into();
    let value = serde_json::to_value(state).unwrap();
    let violations = check_instrument_state_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("catalog_digest")), "{violations:?}");
}

#[test]
fn null_catalog_faces_fails() {
    let mut value = instrument_faces_value();
    value["catalog"] = Value::Null;
    let violations = check_instrument_faces_sound(&value);
    assert!(violations.iter().any(|v| v.message.contains("catalog")), "{violations:?}");
}

#[test]
fn malformed_instrument_state_is_reported() {
    let violations = check_instrument_state_sound(&json!({"schema": "atlas.instrument_state/1"}));
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("无法按"));
}

