use super::*;
use serde_json::json;

fn base() -> Value {
    json!({
        "schema": "atlas.operation_result/1",
        "operation": "compute.evaluate",
        "status": "ready",
        "output": {"value": 1.0},
        "provenance": {"component": "compute", "version": "1"}
    })
}

#[test]
fn valid_producer_documents_pass() {
    assert!(check_operation_result(&base()).is_empty());
    assert!(check_composition_result(&json!({
        "schema": "atlas.composition_result/1", "id": "c", "complete": true,
        "outputs": {"eval": {"value": 1}},
        "steps": [{"id": "eval", "result": {"status": "ready"}}]
    }))
    .is_empty());
    assert!(check_capture_result(&json!({
        "schema": "atlas.capture.result/1", "tap": "o0", "sequence": 0,
        "status": "observed", "payload": {"mode": "summary"},
        "summary": {"mean": 0.0}
    }))
    .is_empty());
    assert!(check_traj_trace(&json!({
        "schema": "atlas.traj_trace/1", "steps": [{"step": 0}, {"step": 100}],
        "synthetic": true, "meta": {"evidence_level": "synthetic-only"}
    }))
    .is_empty());
}

#[test]
fn contradictions_are_reported_not_folded() {
    let mut failed = base();
    failed["status"] = json!("error");
    failed.as_object_mut().unwrap().remove("output");
    assert!(!check_operation_result(&failed).is_empty(), "error 必须有 issues");

    let mut mixed = base();
    mixed["issues"] = json!([{"code": "x", "unlock": "y"}]);
    assert!(!check_operation_result(&mixed).is_empty(), "ready 不许带 issues");

    assert!(!check_composition_result(&json!({
        "complete": true, "outputs": [],
        "steps": [{"id": "a", "result": {"status": "error"}},
                  {"id": "a", "result": {"status": "ready"}}]
    }))
    .is_empty());
    assert!(!check_capture_result(&json!({
        "status": "missing", "summary": {"mean": 0.0}
    }))
    .is_empty());
    assert!(!check_traj_trace(&json!({
        "steps": [{"step": 100}, {"step": 0}],
        "synthetic": true, "meta": {"evidence_level": "real_evidence"}
    }))
    .is_empty());
}

#[test]
fn zero_is_a_legal_observation_not_a_missing_value() {
    assert!(check_capture_result(&json!({
        "status": "observed", "summary": {"mean": 0.0}, "payload": {}
    }))
    .is_empty());
}
