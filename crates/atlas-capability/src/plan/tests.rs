use super::*;

fn port(role: &str, schema: &str) -> OperationPort {
    OperationPort { role: role.into(), schema: schema.into(), required: true, value: None }
}

fn op(id: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "test".into(),
        inputs: inputs.iter().map(|(role, schema)| port(role, schema)).collect(),
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

#[test]
fn cross_port_constraints_reject_zero_input_candidates() {
    let mut report = op("report", &[("role", "s.role"), ("extra", "s.extra")], "s.report");
    report.inputs[0].required = false;
    report.inputs[1].required = false;
    report.constraints = vec![OperationConstraint {
        kind: "at_least_one".into(),
        ports: vec!["role".into(), "extra".into()],
    }];
    let ops = vec![report];
    let empty = plan(&ops, &[], "s.report");
    assert!(!empty.complete);
    assert!(empty.missing.contains(&"s.report".to_string()));
    let bound = plan(&ops, &["s.extra"], "s.report");
    assert!(bound.complete, "{bound:?}");
    assert_eq!(bound.nodes[0].inputs["extra"], "input:s.extra");
    assert!(!bound.nodes[0].inputs.contains_key("role"));
}

#[test]
fn preferred_producer_wins_over_order_and_port_count() {
    let ops = vec![
        op("a", &[("x", "s.x")], "s.t"),
        op("z", &[("x", "s.x"), ("y", "s.y")], "s.t"),
    ];
    let default = plan(&ops, &["s.x", "s.y"], "s.t");
    assert_eq!(default.nodes[0].operation, "a");
    let preferred = plan_with_preferences(&ops, &["s.x", "s.y"], "s.t", &["z"]);
    assert_eq!(preferred.nodes[0].operation, "z");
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
fn constraint_kinds_are_explicit() {
    let ports = vec!["a".to_string(), "b".to_string()];
    let both = BTreeSet::from(["a".to_string(), "b".to_string()]);
    let one = BTreeSet::from(["a".to_string()]);
    assert!(kind_holds("at_least_one", &ports, &both));
    assert!(!kind_holds("at_most_one", &ports, &both));
    assert!(!kind_holds("exactly_one", &ports, &both));
    assert!(kind_holds("all_or_none", &ports, &both));
    assert!(kind_holds("at_most_one", &ports, &one));
    assert!(kind_holds("exactly_one", &ports, &one));
    assert!(!kind_holds("nope", &ports, &both));
}

#[test]
fn incomplete_plan_reports_blocked_candidates() {
    let mut report = op("report", &[("role", "s.role"), ("extra", "s.extra")], "s.report");
    report.inputs[0].required = false;
    report.inputs[1].required = false;
    report.constraints = vec![OperationConstraint {
        kind: "at_least_one".into(),
        ports: vec!["role".into(), "extra".into()],
    }];
    let missing = plan(&[report.clone()], &[], "s.report");
    assert!(!missing.complete);
    let diagnostics = missing.meta["diagnostics"].as_object().unwrap();
    let reasons = diagnostics["s.report"].as_array().unwrap();
    assert!(reasons
        .iter()
        .any(|reason| reason.as_str().unwrap().contains("at_least_one")));
    let complete = plan(&[report], &["s.extra"], "s.report");
    assert!(complete.complete);
    assert!(!complete.meta.contains_key("diagnostics"));

    let consumer = op("consumer", &[("x", "s.x")], "s.y");
    let missing = plan(&[consumer], &[], "s.y");
    let diagnostics = missing.meta["diagnostics"].as_object().unwrap();
    let reasons = diagnostics["s.y"].as_array().unwrap();
    assert!(reasons.iter().any(|reason| reason
        .as_str()
        .unwrap()
        .contains("missing required port `x: s.x`")));
}

#[test]
fn resolves_all_ports_and_shares_one_producer() {
    let ops = vec![
        op("d", &[("a", "s.a")], "s.x"),
        op("a", &[("x", "s.x")], "s.y"),
        op("c", &[("x", "s.x")], "s.z"),
        op("b", &[("y", "s.y"), ("z", "s.z")], "s.t"),
    ];
    let plan = plan(&ops, &["s.a"], "s.t");
    assert!(plan.complete, "{plan:?}");
    assert_eq!(plan.inputs, vec![PlanInput { name: "s.a".into(), schema: "s.a".into() }]);
    assert_eq!(plan.nodes.len(), 4);
    let d = plan.nodes.iter().find(|node| node.operation == "d").unwrap();
    let a = plan.nodes.iter().find(|node| node.operation == "a").unwrap();
    let c = plan.nodes.iter().find(|node| node.operation == "c").unwrap();
    assert_eq!(a.inputs["x"], format!("cell:{}", d.id));
    assert_eq!(c.inputs["x"], format!("cell:{}", d.id));
    assert_eq!(plan.roots.len(), 1);
    assert!(plan.roots[0].starts_with("cell:"));
}

#[test]
fn optional_ports_are_skipped_or_bound_when_available() {
    let mut consumer = op("b", &[("y", "s.y"), ("z", "s.z")], "s.t");
    consumer.inputs[1].required = false;
    let ops = vec![op("a", &[("x", "s.x")], "s.y"), consumer];
    let skipped = plan(&ops, &["s.x"], "s.t");
    assert!(skipped.complete, "{skipped:?}");
    let node = skipped.nodes.iter().find(|node| node.operation == "b").unwrap();
    assert!(!node.inputs.contains_key("z"));
    assert!(skipped.missing.is_empty());
    let bound = plan(&ops, &["s.x", "s.z"], "s.t");
    let node = bound.nodes.iter().find(|node| node.operation == "b").unwrap();
    assert_eq!(node.inputs["z"], "input:s.z");
}

#[test]
fn cycles_and_unknown_inputs_are_missing() {
    let ops = vec![
        op("a", &[("x", "s.x")], "s.y"),
        op("b", &[("y", "s.y")], "s.x"),
    ];
    let plan = plan(&ops, &["s.z"], "s.x");
    assert!(!plan.complete);
    assert!(plan.missing.contains(&"s.x".to_string()));
    assert!(plan.nodes.is_empty());
}

#[test]
fn target_that_is_already_available_needs_no_node() {
    let plan = plan(&[], &["s.a"], "s.a");
    assert!(plan.complete);
    assert!(plan.nodes.is_empty());
    assert_eq!(plan.roots, vec!["input:s.a"]);
}

#[test]
fn plan_law_rejects_dangling_roots_and_late_cells() {
    let ops = vec![op("a", &[("x", "s.x")], "s.y")];
    let mut plan = plan(&ops, &["s.x"], "s.y");
    assert!(plan_violations(&plan).is_empty());
    plan.roots = vec!["cell:missing".into()];
    assert!(plan_violations(&plan)
        .iter()
        .any(|error| error.contains("unknown node")));
    plan.roots = vec!["cell:n1".into()];
    plan.nodes[0].inputs.insert("x".into(), "cell:n1".into());
    assert!(plan_violations(&plan)
        .iter()
        .any(|error| error.contains("not earlier")));
}

#[test]
fn plan_law_requires_target_root_and_no_orphans() {
    let ops = vec![
        op("a", &[("x", "s.x")], "s.y"),
        op("b", &[("y", "s.y")], "s.z"),
    ];
    let mut generated = plan(&ops, &["s.x"], "s.y");
    assert!(plan_violations(&generated).is_empty());
    generated.target_schema = "s.z".into();
    assert!(plan_violations(&generated)
        .iter()
        .any(|error| error.contains("no root produces")));

    let mut orphan = plan(&ops, &["s.x"], "s.z");
    orphan.nodes.push(PlanNode {
        id: "orphan".into(),
        operation: "a".into(),
        component: "test".into(),
        inputs: BTreeMap::from([("x".into(), "input:s.x".into())]),
        output_schema: "s.y".into(),
        semantic_key: String::new(),
    });
    assert!(plan_violations(&orphan)
        .iter()
        .any(|error| error.contains("not reachable from any root")));
}

// ---- T2-13 具名值绑定 ----

fn named(name: &str, schema: &str) -> NamedValue {
    NamedValue { name: name.into(), schema: schema.into() }
}

#[test]
fn two_named_values_of_one_schema_bind_to_distinct_roles() {
    // before/after 同 schema：端口角色与值名一致时分别绑定，不共享 cell。
    let ops = vec![op("diff", &[("before", "s.num"), ("after", "s.num")], "s.delta")];
    let have = vec![named("before", "s.num"), named("after", "s.num")];
    let plan = plan_named(&ops, &have, "s.delta", &[]);
    assert!(plan.complete, "{plan:?}");
    assert_eq!(plan.nodes[0].inputs["before"], "input:before");
    assert_eq!(plan.nodes[0].inputs["after"], "input:after");
    assert_eq!(plan.inputs.len(), 2);
    assert!(plan_violations(&plan).is_empty());
}

#[test]
fn ambiguous_named_values_fail_with_a_named_diagnostic() {
    // 两个同 schema 值，端口角色谁都不匹配 ⇒ 不静默选一个。
    let ops = vec![op("pick", &[("x", "s.num")], "s.out")];
    let have = vec![named("a", "s.num"), named("b", "s.num")];
    let plan = plan_named(&ops, &have, "s.out", &[]);
    assert!(!plan.complete);
    let diagnostics = format!("{:?}", plan.meta.get("diagnostics"));
    assert!(diagnostics.contains("ambiguous"), "{diagnostics}");
    assert!(diagnostics.contains("a, b"), "{diagnostics}");
}

#[test]
fn explicit_port_value_binds_a_named_value() {
    let mut pick = op("pick", &[("x", "s.num")], "s.out");
    pick.inputs[0].value = Some("b".into());
    let have = vec![named("a", "s.num"), named("b", "s.num")];
    let plan = plan_named(&[pick], &have, "s.out", &[]);
    assert!(plan.complete, "{plan:?}");
    assert_eq!(plan.nodes[0].inputs["x"], "input:b");
    // 只消费了 b，a 不进 inputs。
    assert_eq!(plan.inputs.len(), 1);
    assert_eq!(plan.inputs[0].name, "b");
}

#[test]
fn explicit_port_value_with_wrong_schema_is_rejected() {
    let mut pick = op("pick", &[("x", "s.num")], "s.out");
    pick.inputs[0].value = Some("a".into());
    let have = vec![named("a", "s.other")];
    let plan = plan_named(&[pick], &have, "s.out", &[]);
    assert!(!plan.complete);
    let diagnostics = format!("{:?}", plan.meta.get("diagnostics"));
    assert!(diagnostics.contains("s.other"), "{diagnostics}");
}

#[test]
fn explicit_port_value_does_not_fall_through_to_producer() {
    // 声明了具名值但该值未提供：即使存在同 schema 生产者也不得冒用。
    let mut pick = op("pick", &[("x", "s.num")], "s.out");
    pick.inputs[0].value = Some("wanted".into());
    let producer = op("make", &[], "s.num");
    let plan = plan_named(&[pick, producer], &[], "s.out", &[]);
    assert!(!plan.complete);
}

#[test]
fn legacy_schema_only_requests_keep_their_behavior() {
    let ops = vec![op("a", &[("x", "s.x")], "s.y")];
    let legacy = plan(&ops, &["s.x"], "s.y");
    let via_named = plan_named(&ops, &[named("s.x", "s.x")], "s.y", &[]);
    assert_eq!(legacy, via_named);
    assert_eq!(legacy.inputs[0].name, "s.x");
}

#[test]
fn named_target_value_resolves_as_root() {
    let have = vec![named("before", "s.num"), named("after", "s.num")];
    // 目标本身是具名值之一：角色空串不匹配任何值名 ⇒ 歧义，不猜。
    let ambiguous = plan_named(&[], &have, "s.num", &[]);
    assert!(!ambiguous.complete);
    // 单值时目标直接作根。
    let single = plan_named(&[], &[named("only", "s.num")], "s.num", &[]);
    assert!(single.complete);
    assert_eq!(single.roots, vec!["input:only"]);
}

#[test]
fn shared_producer_still_one_cell_with_named_inputs() {
    // 两个具名输入喂同一生产者的不同端口，生产者仍只算一次。
    let ops = vec![
        op("spec", &[("m", "s.matrix")], "s.spectrum"),
        op("bound", &[("s", "s.spectrum")], "s.bound"),
        op("tail", &[("s", "s.spectrum")], "s.tail"),
        op("join", &[("b", "s.bound"), ("t", "s.tail")], "s.report"),
    ];
    let have = vec![named("m", "s.matrix")];
    let plan = plan_named(&ops, &have, "s.report", &[]);
    assert!(plan.complete, "{plan:?}");
    let spec_cells: Vec<&PlanNode> = plan
        .nodes
        .iter()
        .filter(|node| node.operation == "spec")
        .collect();
    assert_eq!(spec_cells.len(), 1);
    assert!(plan_violations(&plan).is_empty());
}
