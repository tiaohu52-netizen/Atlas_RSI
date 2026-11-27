use super::*;
use crate::basis::measurement_basis;
use crate::plan::{OperationPort, OperationSpec};
use serde_json::json;

fn port(role: &str, schema: &str) -> OperationPort {
    OperationPort { role: role.into(), schema: schema.into(), required: true, value: None }
}

fn op(id: &str, input: &str, output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "test".into(),
        inputs: vec![port("x", input)],
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

fn single_tap_basis() -> MeasurementBasis {
    let ops = vec![op("op.q1.from.a", "l1.a", "q1"), op("op.q2.from.a", "l1.a", "q2")];
    measurement_basis(&ops, &["l1.a"], &["q1", "q2"], 12)
}

fn two_tap_basis() -> MeasurementBasis {
    let ops = vec![op("op.q1.from.a", "l1.a", "q1"), op("op.q2.from.b", "l1.b", "q2")];
    measurement_basis(&ops, &["l1.a", "l1.b"], &["q1", "q2"], 12)
}

fn request(basis: MeasurementBasis, costs: BTreeMap<String, Value>) -> BasisCostRequest {
    BasisCostRequest {
        schema: SCHEMA_BASIS_COST_REQUEST.into(),
        basis,
        costs,
        provenance: "s".into(),
    }
}

fn valid_report() -> BasisCostFace {
    let mut costs = BTreeMap::new();
    costs.insert("l1.a".into(), json!({"memory_gb": 2.0}));
    basis_cost(request(single_tap_basis(), costs)).unwrap()
}

#[test]
fn cost_face_annotates_selected_taps() {
    let mut costs = BTreeMap::new();
    costs.insert("l1.a".into(), json!({"memory_gb": 2.0, "forward_ms": 10.0}));
    let report = basis_cost(request(single_tap_basis(), costs)).unwrap();
    assert_eq!(report.cost_face.get("l1.a"), Some(&json!({"memory_gb": 2.0, "forward_ms": 10.0})));
    assert!(report.missing_taps.is_empty());
    assert!(report.complete);
    assert!(basis_cost_violations(&report).is_empty());
}

#[test]
fn missing_cost_is_named_not_zero_filled() {
    let mut costs = BTreeMap::new();
    costs.insert("l1.a".into(), json!({"memory_gb": 2.0}));
    let report = basis_cost(request(two_tap_basis(), costs)).unwrap();
    assert_eq!(report.missing_taps, vec!["l1.b".to_string()]);
    assert!(!report.complete);
    assert!(report.cost_face.get("l1.b").is_none());
    assert!(basis_cost_violations(&report).is_empty());
}

#[test]
fn empty_basis_cost_face_is_vacuously_complete() {
    let basis = measurement_basis(&[], &[], &["q1"], 12);
    let report = basis_cost(request(basis, BTreeMap::new())).unwrap();
    assert!(report.basis.required_l1.is_empty());
    assert!(report.cost_face.is_empty());
    assert!(report.missing_taps.is_empty());
    assert!(report.complete);
}

#[test]
fn cost_for_unselected_tap_not_in_face() {
    let mut costs = BTreeMap::new();
    costs.insert("l1.a".into(), json!({"memory_gb": 2.0}));
    costs.insert("l1.b".into(), json!({"memory_gb": 9.0}));
    let report = basis_cost(request(single_tap_basis(), costs)).unwrap();
    assert_eq!(report.cost_face.len(), 1);
    assert!(report.cost_face.get("l1.b").is_none());
    assert!(report.complete);
}

#[test]
fn tampered_cost_face_is_flagged() {
    let mut report = valid_report();
    report.cost_face.insert("l1.a".into(), json!({"memory_gb": 999.0}));
    let violations = basis_cost_violations(&report);
    assert!(violations.iter().any(|m| m.contains("cost_face")), "{violations:?}");
}

#[test]
fn tampered_missing_taps_is_flagged() {
    let mut report = valid_report();
    report.missing_taps = vec!["l1.a".into()];
    let violations = basis_cost_violations(&report);
    assert!(violations.iter().any(|m| m.contains("missing_taps")), "{violations:?}");
}

#[test]
fn tampered_complete_is_flagged() {
    let mut report = valid_report();
    report.complete = false;
    let violations = basis_cost_violations(&report);
    assert!(violations.iter().any(|m| m.contains("complete")), "{violations:?}");
}

#[test]
fn empty_provenance_is_error() {
    let mut req = request(single_tap_basis(), BTreeMap::new());
    req.provenance = " ".into();
    assert!(basis_cost(req).is_err());
}

#[test]
fn bad_basis_schema_is_error() {
    let mut basis = single_tap_basis();
    basis.schema = "wrong".into();
    assert!(basis_cost(request(basis, BTreeMap::new())).is_err());
}