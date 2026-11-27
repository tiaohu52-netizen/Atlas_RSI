use super::*;
use serde_json::json;

#[test]
fn v1_is_upgraded_without_inventing_measurements() {
    let legacy = json!({
        "schema": "atlas.computation/1",
        "id": "demo",
        "inputs": [{"id": "corpus", "role": "corpus", "uri": "x.txt"}],
        "nodes": [{
            "id": "n0", "op": "corpus.line_count",
            "args": [{"port": "corpus", "input": "corpus"}],
            "outputs": [{"name": "count", "unit": "count"}]
        }],
        "outputs": [{
            "id": "lines", "node": "n0", "port": "count",
            "quantity": "corpus.line_count", "pathway": "file",
            "scope": "train", "unit": "count",
            "estimator": "atlas.internal.corpus.file",
            "corpus": "corpus"
        }]
    });
    let upgraded = migrate(&legacy);
    assert_eq!(upgraded["schema"], SCHEMA_COMPUTATION);
    assert_eq!(upgraded["nodes"][0]["level"], "l1");
    assert_eq!(
        upgraded["nodes"][0]["outputs"][0]["identity"]["estimator"],
        "atlas.internal.corpus.file"
    );
    assert_eq!(
        upgraded["nodes"][0]["outputs"][0]["identity"]["quantity"],
        "corpus.line_count"
    );
    let computation = load_computation(&legacy).unwrap();
    assert!(computation.violations().is_empty());
}

#[test]
fn unknown_ops_migrate_to_unknown_level_not_a_guess() {
    let legacy = json!({
        "schema": "atlas.computation/1",
        "id": "demo",
        "inputs": [],
        "nodes": [{
            "id": "n0", "op": "mystery.probe",
            "args": [],
            "outputs": [{"name": "y", "unit": "count"}]
        }],
        "outputs": [{"id": "o", "node": "n0", "port": "y"}]
    });
    let upgraded = migrate(&legacy);
    assert_eq!(upgraded["nodes"][0]["level"], "unknown");
    assert_eq!(
        upgraded["nodes"][0]["outputs"][0]["identity"]["estimator"],
        "unknown"
    );
}

#[test]
fn conflicting_registrations_leave_the_port_undeclared() {
    let legacy = json!({
        "schema": "atlas.computation/1",
        "id": "demo",
        "inputs": [],
        "nodes": [{
            "id": "n0", "op": "atlas.const",
            "args": [],
            "outputs": [{"name": "y", "unit": "count"}]
        }],
        "outputs": [
            {"id": "a", "node": "n0", "port": "y", "quantity": "a",
             "scope": "train", "unit": "count", "estimator": "e1"},
            {"id": "b", "node": "n0", "port": "y", "quantity": "b",
             "scope": "test", "unit": "count", "estimator": "e2"}
        ]
    });
    let upgraded = migrate(&legacy);
    let identity = &upgraded["nodes"][0]["outputs"][0]["identity"];
    assert!(identity.get("quantity").is_none());
    assert_eq!(identity["estimator"], "unknown");
    assert_eq!(identity["scope"], "n/a");
}
