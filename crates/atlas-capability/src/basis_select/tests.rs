use super::*;
use crate::plan::{OperationPort, OperationSpec};
use serde_json::json;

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

/// `a` covers both wants alone; `b`+`c` together also cover both, cheaper on time.
fn fixture() -> Vec<OperationSpec> {
    vec![
        op("op.q1.from.a", "l1.a", "q1"),
        op("op.q2.from.a", "l1.a", "q2"),
        op("op.q1.from.b", "l1.b", "q1"),
        op("op.q2.from.c", "l1.c", "q2"),
    ]
}

fn costs() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("l1.a".to_string(), json!({"time": 10.0, "memory": 4.0})),
        ("l1.b".to_string(), json!({"time": 3.0, "memory": 1.0})),
        ("l1.c".to_string(), json!({"time": 4.0, "memory": 1.0})),
    ])
}

fn basis_request(candidates: &[&str], targets: &[&str], exact_limit: usize) -> MeasurementBasisRequest {
    MeasurementBasisRequest {
        schema: SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: candidates.iter().map(|item| item.to_string()).collect(),
        targets: targets.iter().map(|item| item.to_string()).collect(),
        operations: fixture(),
        exact_limit,
    }
}

fn request(costs: BTreeMap<String, Value>, budgets: BTreeMap<String, f64>) -> BasisCostSelectRequest {
    BasisCostSelectRequest {
        schema: SCHEMA_BASIS_COST_SELECT_REQUEST.into(),
        basis: basis_request(&["l1.a", "l1.b", "l1.c"], &["q1", "q2"], 12),
        costs,
        objective: "time".into(),
        budgets,
        provenance: "test:basis_select".into(),
    }
}

fn select(costs: BTreeMap<String, Value>, budgets: BTreeMap<String, f64>) -> BasisCostSelection {
    basis_cost_select(request(costs, budgets)).expect("选择应当成功")
}

#[test]
fn cheaper_two_tap_basis_beats_single_tap_cardinality() {
    let selection = select(costs(), BTreeMap::new());
    assert_eq!(selection.selected, vec!["l1.b".to_string(), "l1.c".to_string()]);
    assert!(selection.complete);
    assert_eq!(selection.covered_q, vec!["q1".to_string(), "q2".to_string()]);
    assert_eq!(selection.cost_totals["time"], 7.0);
    assert_eq!(selection.cost_totals["memory"], 2.0);
    assert_eq!(selection.approximation.method, "exact");
    assert_eq!(selection.evaluations, 7);
    assert!(selection.unpriced.is_empty());
    assert!(basis_cost_selection_violations(&selection).is_empty());
}

#[test]
fn budget_excludes_the_expensive_full_cover() {
    let selection = select(costs(), BTreeMap::from([("memory".to_string(), 2.0)]));
    assert_eq!(selection.selected, vec!["l1.b".to_string(), "l1.c".to_string()]);
    assert!(selection.complete);
    assert_eq!(selection.budget_lines.len(), 1);
    assert_eq!(selection.budget_lines[0].dimension, "memory");
    assert_eq!(selection.budget_lines[0].used, 2.0);
    assert!(selection.budget_lines[0].within);
}

#[test]
fn infeasible_budget_keeps_a_frontier_and_names_the_gap() {
    let selection = select(costs(), BTreeMap::from([("memory".to_string(), 1.5)]));
    assert!(!selection.complete);
    assert_eq!(selection.selected, vec!["l1.b".to_string()]);
    assert_eq!(selection.covered_q, vec!["q1".to_string()]);
    assert_eq!(selection.uncovered_q.len(), 1);
    assert_eq!(selection.uncovered_q[0].schema, "q2");
    assert_eq!(selection.uncovered_q[0].reason, "budget_exceeded");
    assert_eq!(selection.budget_lines[0].used, 1.0);
    assert!(selection.budget_lines[0].within);
    assert_eq!(selection.frontier.len(), 1);
    assert_eq!(selection.frontier[0].selected, vec!["l1.b".to_string()]);
    assert_eq!(selection.frontier[0].covered, 1);
}

#[test]
fn exact_frontier_is_pareto_on_coverage_and_declared_objective() {
    let selection = select(costs(), BTreeMap::new());
    assert_eq!(selection.frontier.len(), 2);
    assert_eq!(selection.frontier[0].selected, vec!["l1.b".to_string(), "l1.c".to_string()]);
    assert_eq!(selection.frontier[0].covered, 2);
    assert_eq!(selection.frontier[1].selected, vec!["l1.b".to_string()]);
    assert_eq!(selection.frontier[1].covered, 1);
}

#[test]
fn missing_cost_is_named_not_priced_as_zero() {
    let mut partial = costs();
    partial.remove("l1.c");
    let selection = select(partial, BTreeMap::new());
    assert_eq!(selection.unpriced, vec!["l1.c".to_string()]);
    assert_eq!(selection.selected, vec!["l1.a".to_string()]);
    assert!(selection.complete);
    assert_eq!(selection.cost_totals["time"], 10.0);
    assert_eq!(selection.cost_totals["memory"], 4.0);
}

#[test]
fn want_reachable_only_through_an_unpriced_tap_is_cost_missing() {
    let mut ops = fixture();
    ops.retain(|item| item.id != "op.q2.from.a");
    let mut req = request(costs(), BTreeMap::new());
    req.basis.operations = ops;
    req.costs.remove("l1.c");
    let selection = basis_cost_select(req).expect("选择应当成功");
    assert!(!selection.complete);
    assert_eq!(selection.uncovered_q[0].schema, "q2");
    assert_eq!(selection.uncovered_q[0].reason, "cost_missing");
}

#[test]
fn want_without_any_producer_chain_is_named() {
    let mut req = request(costs(), BTreeMap::new());
    req.basis.targets.push("q9".into());
    let selection = basis_cost_select(req).expect("选择应当成功");
    let gap = selection
        .uncovered_q
        .iter()
        .find(|item| item.schema == "q9")
        .expect("q9 应当有缺口");
    assert_eq!(gap.reason, "no_producer_chain");
}

#[test]
fn greedy_mode_carries_the_harmonic_bound_and_no_frontier() {
    let mut req = request(costs(), BTreeMap::new());
    req.basis.exact_limit = 1;
    let selection = basis_cost_select(req).expect("选择应当成功");
    assert_eq!(selection.approximation.method, "greedy");
    assert_eq!(selection.approximation.max_cover, 2);
    assert_eq!(selection.approximation.ratio_symbol, "H(2)");
    assert_eq!(selection.approximation.ratio_value, harmonic(2));
    assert!(selection.frontier.is_empty());
    assert!(selection.complete);
}

#[test]
fn non_numeric_cost_dimensions_are_carried_not_aggregated() {
    let mut with_boolean = costs();
    with_boolean.insert(
        "l1.a".to_string(),
        json!({"time": 10.0, "memory": 4.0, "worker_compatible": true}),
    );
    let selection = select(with_boolean, BTreeMap::new());
    assert!(!selection.cost_totals.contains_key("worker_compatible"));
    assert_eq!(selection.cost_totals["time"], 7.0);
}

#[test]
fn empty_candidates_is_honest_empty() {
    let mut req = request(costs(), BTreeMap::new());
    req.basis.candidates = Vec::new();
    let selection = basis_cost_select(req).expect("选择应当成功");
    assert!(selection.selected.is_empty());
    assert!(!selection.complete);
    assert_eq!(selection.uncovered_q.len(), 2);
    assert!(selection
        .uncovered_q
        .iter()
        .all(|gap| gap.reason == "no_producer_chain"));
}

#[test]
fn tampered_selection_is_violations() {
    let mut selection = select(costs(), BTreeMap::new());
    selection.selected = vec!["l1.a".to_string()];
    assert!(basis_cost_selection_violations(&selection)
        .iter()
        .any(|item| item.contains("selected")));
}

#[test]
fn tampered_cost_totals_are_violations() {
    let mut selection = select(costs(), BTreeMap::new());
    selection.cost_totals.insert("time".into(), 0.0);
    assert!(basis_cost_selection_violations(&selection)
        .iter()
        .any(|item| item.contains("cost_totals")));
}

#[test]
fn hidden_unpriced_candidate_is_violations() {
    let mut partial = costs();
    partial.remove("l1.c");
    let mut selection = select(partial, BTreeMap::new());
    selection.unpriced.clear();
    assert!(basis_cost_selection_violations(&selection)
        .iter()
        .any(|item| item.contains("unpriced")));
}

#[test]
fn cleared_frontier_is_violations() {
    let mut selection = select(costs(), BTreeMap::new());
    selection.frontier.clear();
    assert!(basis_cost_selection_violations(&selection)
        .iter()
        .any(|item| item.contains("frontier")));
}

#[test]
fn flipped_complete_is_violations() {
    let mut selection = select(costs(), BTreeMap::from([("memory".to_string(), 1.5)]));
    selection.complete = true;
    assert!(basis_cost_selection_violations(&selection)
        .iter()
        .any(|item| item.contains("complete")));
}

#[test]
fn empty_objective_is_refused() {
    let mut req = request(costs(), BTreeMap::new());
    req.objective = "  ".into();
    let error = basis_cost_select(req).expect_err("空目标轴必须被拒");
    assert!(error.reason().contains("objective"));
}

#[test]
fn negative_budget_is_refused() {
    let error = basis_cost_select(request(
        costs(),
        BTreeMap::from([("memory".to_string(), -1.0)]),
    ))
    .expect_err("负预算必须被拒");
    assert!(error.reason().contains("budgets"));
}

#[test]
fn wrong_request_schema_is_refused() {
    let mut req = request(costs(), BTreeMap::new());
    req.schema = SCHEMA_BASIS_COST_SELECTION.into();
    assert!(basis_cost_select(req).is_err());
}