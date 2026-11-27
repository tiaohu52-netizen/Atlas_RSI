use super::*;
use crate::plan::plan_violations;
use crate::plan::OperationConstraint;
use crate::plan::OperationPort;

fn port(role: &str, schema: &str) -> OperationPort {
    OperationPort {
        role: role.into(),
        schema: schema.into(),
        required: true,
        value: None,
    }
}

fn op(id: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "test".into(),
        inputs: inputs
            .iter()
            .map(|(role, schema)| port(role, schema))
            .collect(),
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

fn request(max_depth: usize, max_nodes: usize) -> CapabilityClosureRequest {
    let operations = vec![
        op("a.q1", &[("x", "l1.a")], "q1"),
        op("a.q2", &[("x", "l1.a")], "q2"),
        op("q3", &[("x", "q1"), ("y", "q2")], "q3"),
    ];
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["l1.a".into()],
        operations,
        max_depth,
        max_nodes,
    }
}

#[test]
fn fixed_point_reaches_transitive_schemas_with_witnesses() {
    let closure = capability_closure(&request(8, 1024));
    let schemas: Vec<&str> = closure
        .reachable
        .iter()
        .map(|entry| entry.schema.as_str())
        .collect();
    assert_eq!(schemas, vec!["q1", "q2", "q3"]);
    assert!(!closure.truncated);
    assert!(closure.frontier.is_empty());
    for entry in &closure.reachable {
        assert!(entry.plan.complete);
        assert!(plan_violations(&entry.plan).is_empty());
        // 见证计划从请求输入出发，不借用中间结果、也不引用自己。
        for input in &entry.plan.inputs {
            assert!(
                closure.inputs.contains(&input.schema),
                "witness input `{}` is not a request input",
                input.schema
            );
        }
    }
}

#[test]
fn depth_budget_reports_frontier_instead_of_completeness() {
    let closure = capability_closure(&request(1, 1024));
    assert!(closure.truncated);
    assert!(closure.frontier.contains(&"q3".to_string()));
    assert!(closure.reachable.iter().all(|entry| entry.schema != "q3"));
}

#[test]
fn frontier_causes_are_split_and_reassemble_to_the_union() {
    for (depth, nodes) in [(8, 1024), (1, 1024), (8, 2)] {
        let closure = capability_closure(&request(depth, nodes));
        let mut union: Vec<String> = closure
            .budget_truncated
            .iter()
            .chain(closure.missing_producer.iter())
            .cloned()
            .collect();
        union.sort();
        union.dedup();
        assert_eq!(union, closure.frontier, "depth={depth} nodes={nodes}");
        assert_eq!(closure.truncated, !closure.frontier.is_empty());
        for schema in &closure.budget_truncated {
            assert!(!closure.missing_producer.contains(schema), "成因必须唯一");
        }
    }
}

#[test]
fn depth_cut_is_labelled_budget_not_missing_producer() {
    let closure = capability_closure(&request(1, 1024));
    assert_eq!(closure.budget_truncated, vec!["q3".to_string()]);
    assert!(closure.missing_producer.is_empty());
}

#[test]
fn node_budget_truncates_and_keeps_partial_result() {
    let closure = capability_closure(&request(8, 2));
    assert!(closure.truncated);
    assert!(!closure.frontier.is_empty());
    assert!(closure.reachable.len() <= 2);
}

#[test]
fn constraints_gate_the_fixed_point() {
    let mut request = request(8, 1024);
    request.available.push("l1.b".into());
    let mut constrained = op("either", &[("x", "l1.a"), ("y", "l1.b")], "q9");
    constrained.constraints = vec![OperationConstraint {
        kind: "exactly_one".into(),
        ports: vec!["x".into(), "y".into()],
    }];
    request.operations.push(constrained);
    let closure = capability_closure(&request);
    assert!(closure.reachable.iter().all(|entry| entry.schema != "q9"));
}
