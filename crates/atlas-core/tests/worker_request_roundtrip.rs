//! Guard the worker request against silently losing probe-specific fields.
//!
//! This test documents a known integration gap until `WorkerRequest` preserves
//! these fields. It must be run after a Rust test toolchain is available.

use atlas_core::WorkerRequest;
use serde_json::json;

#[test]
fn probe_request_extensions_survive_typed_round_trip() {
    let input = json!({
        "op": "probe",
        "probe": "condition",
        "model": "synthetic",
        "attn_frame": "evaluated",
        "attnflow_topk": 4,
        "conditions": {
            "C_empty": {
                "input_ids": [1, 2, 3],
                "target_ids": [-100, 2, 3],
                "seg_ids": [0, 0, 0],
                "positions": [false, true, true]
            }
        },
        "primitives": [{"primitive": "ablate", "target": "layer.0"}],
        "future_probe_option": {"mode": "new-backend"}
    });
    let request: WorkerRequest = serde_json::from_value(input.clone()).unwrap();
    let output = serde_json::to_value(request).unwrap();
    for key in ["attn_frame", "attnflow_topk", "conditions", "primitives", "future_probe_option"] {
        assert_eq!(output.get(key), input.get(key), "lost worker request field {key}");
    }
}

#[test]
fn extensions_cannot_replace_a_protocol_field() {
    let mut request: WorkerRequest = serde_json::from_value(json!({
        "op": "probe", "probe": "readout", "model": "expected-model"
    })).unwrap();
    request.extensions.insert("model".to_string(), json!("different-model"));
    let error = serde_json::to_value(request).expect_err("duplicate model must not serialize");
    assert!(error.to_string().contains("model"));
}
