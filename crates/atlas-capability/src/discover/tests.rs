use super::*;
use crate::plan::{OperationConstraint, OperationPort};

fn op(id: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "test".into(),
        inputs: inputs
            .iter()
            .map(|(role, schema)| OperationPort {
                role: role.to_string(),
                schema: schema.to_string(),
                required: true,
                value: None,
            })
            .collect(),
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

#[test]
fn cross_port_constraints_block_zero_input_shortcuts() {
    let mut report = op("report", &[("role", "s.role"), ("extra", "s.extra")], "s.report");
    report.inputs[0].required = false;
    report.inputs[1].required = false;
    report.constraints = vec![OperationConstraint {
        kind: "at_least_one".into(),
        ports: vec!["role".into(), "extra".into()],
    }];
    let ops = vec![report, op("use", &[("report", "s.report")], "s.result")];
    let empty = discover(&ops, &[], 4, 100);
    assert!(empty.targets.iter().all(|target| target.schema != "s.report"));
    assert!(empty.targets.iter().all(|target| target.schema != "s.result"));
    let skipped = empty.meta["constraint_skipped"].as_object().unwrap();
    let reasons = skipped["report"].as_array().unwrap();
    assert!(reasons
        .iter()
        .any(|reason| reason.as_str().unwrap().contains("at_least_one")));
    let bound = discover(&ops, &["s.extra"], 4, 100);
    assert!(bound.targets.iter().any(|target| target.schema == "s.result"));
    assert!(!bound.meta.contains_key("constraint_skipped"));
}

#[test]
fn preferred_producer_controls_discovered_plan() {
    let ops = vec![
        op("a", &[("x", "s.x")], "s.t"),
        op("z", &[("x", "s.x"), ("y", "s.y")], "s.t"),
    ];
    let default = discover(&ops, &["s.x", "s.y"], 2, 100);
    let plan = default
        .targets
        .iter()
        .find(|target| target.schema == "s.t")
        .and_then(|target| target.plan.as_ref())
        .expect("s.t plan");
    assert_eq!(plan.nodes[0].operation, "a");
    let preferred =
        discover_with_preferences(&ops, &["s.x", "s.y"], 2, 100, true, true, &["z"]);
    let plan = preferred
        .targets
        .iter()
        .find(|target| target.schema == "s.t")
        .and_then(|target| target.plan.as_ref())
        .expect("s.t plan");
    assert_eq!(plan.nodes[0].operation, "z");
    assert_eq!(
        preferred.meta.get("preferred_operations"),
        Some(&Value::from(vec!["z"]))
    );
    assert_eq!(
        preferred.meta.get("preference_used"),
        Some(&Value::from(vec!["z"]))
    );
}

#[test]
fn optional_ports_do_not_block_discovery() {
    let mut consumer = op("b", &[("y", "s.y"), ("z", "s.z")], "s.t");
    consumer.inputs[1].required = false;
    let ops = vec![op("a", &[("x", "s.x")], "s.y"), consumer];
    let found = discover(&ops, &["s.x"], 4, 100);
    let target = found
        .targets
        .iter()
        .find(|target| target.schema == "s.t")
        .expect("optional port must not block s.t");
    let plan = target.plan.as_ref().expect("plan should be rebuilt");
    let node = plan.nodes.iter().find(|node| node.operation == "b").unwrap();
    assert!(!node.inputs.contains_key("z"));
    assert_eq!(
        plan.inputs,
        vec![PlanInput { name: "s.x".into(), schema: "s.x".into() }]
    );
}

#[test]
fn discovers_second_and_third_order_combinations() {
    let ops = vec![
        op("d", &[("a", "s.a")], "s.x"),
        op("a", &[("x", "s.x")], "s.y"),
        op("c", &[("x", "s.x")], "s.z"),
        op("b", &[("y", "s.y"), ("z", "s.z")], "s.t"),
    ];
    let found = discover(&ops, &["s.a", "s.extra"], 4, 100);
    assert!(!found.truncated);
    let schemas: Vec<&str> = found.targets.iter().map(|target| target.schema.as_str()).collect();
    assert!(schemas.contains(&"s.x"));
    assert!(schemas.contains(&"s.y"));
    assert!(schemas.contains(&"s.z"));
    assert!(schemas.contains(&"s.t"));
    let t = found.targets.iter().find(|target| target.schema == "s.t").unwrap();
    assert_eq!(t.path, vec!["d", "a", "c", "b"]);
    assert!(t.plan.as_ref().unwrap().complete);
    assert_eq!(t.plan.as_ref().unwrap().nodes.len(), 4);
    assert_eq!(
        t.plan.as_ref().unwrap().inputs,
        vec![PlanInput { name: "s.a".into(), schema: "s.a".into() }]
    );
    assert!(found.combinations.len() >= 4);
}

#[test]
fn truncates_at_the_state_limit() {
    let mut ops = Vec::new();
    for index in 0..20 {
        ops.push(op(
            &format!("o{index}"),
            &[("seed", "s.a")],
            &format!("s.{index}"),
        ));
    }
    let found = discover(&ops, &["s.a"], 1, 3);
    assert!(found.truncated);
    assert!(found.states_explored <= 3);
}

#[test]
fn compact_discovery_omits_full_plans() {
    let ops = vec![op("d", &[("a", "s.a")], "s.x")];
    let found = discover_with_options(&ops, &["s.a"], 2, 10, false, true);
    assert!(!found.targets.is_empty());
    assert!(found.targets.iter().all(|target| target.plan.is_none()));
}

#[test]
fn summary_discovery_omits_transitions_and_plans() {
    let ops = vec![op("d", &[("a", "s.a")], "s.x")];
    let found = discover_with_options(&ops, &["s.a"], 2, 10, false, false);
    assert!(!found.targets.is_empty());
    assert!(found.combinations.is_empty());
    assert!(found.targets.iter().all(|target| target.plan.is_none()));
}

#[test]
fn discovery_is_deterministic_and_bounded() {
    let mut ops = Vec::new();
    for index in 0..30 {
        let dep = if index == 0 { "s.seed".to_string() } else { format!("s.{}", index - 1) };
        ops.push(op(
            &format!("o{index}"),
            &[("x", dep.as_str())],
            &format!("s.{index}"),
        ));
    }
    let first = discover(&ops, &["s.seed"], 3, 20);
    let second = discover(&ops, &["s.seed"], 3, 20);
    assert_eq!(first, second);
    assert!(first.states_explored <= 20);
    assert!(first.combinations.len() <= first.transition_limit);
    for target in &first.targets {
        if let Some(plan) = &target.plan {
            assert!(plan_violations(plan).is_empty(), "{plan:?}");
        }
    }
}
