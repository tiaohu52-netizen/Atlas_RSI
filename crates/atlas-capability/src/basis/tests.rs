use super::*;
use crate::plan::{OperationPort, SCHEMA_CAPABILITY_PLAN};

fn port(role: &str, schema: &str) -> OperationPort {
    OperationPort {
        role: role.into(),
        schema: schema.into(),
        required: true,
        value: None,
    }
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

/// `a -> q1`, `a -> q2`, `b -> q1`: only `a` covers both wants.
fn fixture() -> Vec<OperationSpec> {
    vec![
        op("op.q1.from.a", "l1.a", "q1"),
        op("op.q2.from.a", "l1.a", "q2"),
        op("op.q1.from.b", "l1.b", "q1"),
    ]
}

#[test]
fn exact_basis_picks_the_single_covering_tap() {
    let basis = measurement_basis(&fixture(), &["l1.a", "l1.b"], &["q1", "q2"], 12);
    assert_eq!(basis.approximation.method, "exact");
    assert_eq!(basis.required_l1, vec!["l1.a".to_string()]);
    assert!(basis.complete);
    assert!(basis.uncovered_q.is_empty());
    assert_eq!(basis.approximation.ratio_value, 1.0);
    for (target, derivation) in &basis.plan {
        assert_eq!(derivation.schema, SCHEMA_CAPABILITY_PLAN);
        assert_eq!(&derivation.target_schema, target);
        assert!(crate::plan::plan_violations(derivation).is_empty());
        assert!(derivation
            .inputs
            .iter()
            .all(|input| basis.required_l1.contains(&input.schema)));
    }
}

#[test]
fn basis_request_round_trips_through_the_contract() {
    let request = MeasurementBasisRequest {
        schema: SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: vec!["l1.a".into(), "l1.b".into()],
        targets: vec!["q1".into(), "q2".into()],
        operations: fixture(),
        exact_limit: 12,
    };
    let basis = measurement_basis_from(&request);
    assert_eq!(basis.approximation.method, "exact");
    assert_eq!(basis.required_l1, vec!["l1.a".to_string()]);
    assert!(basis.complete);
    assert_eq!(
        basis.meta.get("request_schema").and_then(Value::as_str),
        Some(SCHEMA_MEASUREMENT_BASIS_REQUEST)
    );
    let round_trip: MeasurementBasisRequest =
        serde_json::from_value(serde_json::to_value(&request).expect("request serializes"))
            .expect("request parses back");
    assert_eq!(round_trip, request);
}

#[test]
fn greedy_basis_declares_harmonic_bound() {
    let basis = measurement_basis(&fixture(), &["l1.a", "l1.b"], &["q1", "q2"], 0);
    assert_eq!(basis.approximation.method, "greedy");
    assert_eq!(basis.required_l1, vec!["l1.a".to_string()]);
    assert_eq!(basis.approximation.max_cover, 2);
    assert!((basis.approximation.ratio_value - 1.5).abs() < 1e-9);
    assert_eq!(basis.approximation.ratio_symbol, "H(max_cover)");
    assert!(basis.complete);
}

#[test]
fn unreachable_target_is_reported_with_reason() {
    let basis = measurement_basis(&fixture(), &["l1.a"], &["q1", "q9"], 12);
    assert!(!basis.complete);
    assert_eq!(basis.covered_q, vec!["q1".to_string()]);
    assert_eq!(basis.uncovered_q.len(), 1);
    assert_eq!(basis.uncovered_q[0].schema, "q9");
    assert_eq!(basis.uncovered_q[0].reason, "no_producer_chain");
}

#[test]
fn empty_candidates_leave_every_target_uncovered() {
    let basis = measurement_basis(&fixture(), &[], &["q1"], 12);
    assert!(!basis.complete);
    assert!(basis.required_l1.is_empty());
    assert_eq!(basis.plan.len(), 0);
    assert_eq!(basis.uncovered_q[0].reason, "no_producer_chain");
}

#[test]
fn non_read_only_operations_do_not_create_coverage() {
    let mut operations = fixture();
    operations[0].read_only = false;
    let basis = measurement_basis(&operations, &["l1.a"], &["q1"], 12);
    assert!(!basis.complete);
    assert_eq!(basis.uncovered_q[0].reason, "no_producer_chain");
}
