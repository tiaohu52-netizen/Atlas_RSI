use super::*;
use crate::alternatives::enumerate;
use crate::cooperation::{CooperationRequest, RouteOutcome, TypedValue};
use crate::{NamedValue, OperationPort, OperationSpec, PlanReceipt, SCHEMA_PLAN_RECEIPT};
use atlas_assembly_contract::{
    SharedNode, SharedPlan, SharedPlanResult, SharedStepResult, SCHEMA_SHARED_PLAN,
    SCHEMA_SHARED_PLAN_RESULT,
};
use serde_json::json;

fn op(id: &str, output: &str, ports: &[(&str, &str, Option<&str>)]) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "fixture".into(),
        inputs: ports.iter().map(|&(role, schema, value)| OperationPort {
            role: role.into(), schema: schema.into(), required: true, value: value.map(str::to_owned),
        }).collect(),
        constraints: vec![], output_schema: output.into(), read_only: true, deterministic: true,
    }
}

fn cell(id: &str, operation: &str, schema: &str, inputs: &[(&str, &str)]) -> SharedNode {
    SharedNode {
        id: id.into(), operation: operation.into(), output_schema: schema.into(), effect: "read".into(),
        kind: atlas_assembly_contract::shared_plan::NODE_KIND_CATALOG.into(),
        inputs: inputs.iter().map(|&(k, v)| (k.into(), v.into())).collect(),
        semantic_key: String::new(), semantic: None,
    }
}

fn planned(targets: &[&str], max_solves: usize) -> CooperationReport {
    let request = CooperationRequest {
        schema: SCHEMA_COOPERATION_REQUEST.into(), mode: CooperationMode::Discover,
        inputs: ["before", "after"].into_iter().map(|name| (name.into(), TypedValue {
            schema: "sample".into(), value: json!(name),
        })).collect(),
        targets: targets.iter().map(|&s| s.to_string()).collect(),
        omit_operations: vec![], max_solves, max_routes: 2,
        held_inputs: Default::default(),
    };
    let ops = [
        op("baseline", "basis", &[("sample", "sample", Some("before"))]),
        op("left", "mid", &[("basis", "basis", None), ("sample", "sample", Some("before"))]),
        op("right", "mid", &[("basis", "basis", None), ("sample", "sample", Some("after"))]),
        op("finish", "goal", &[("value", "mid", None)]),
    ];
    let inputs: Vec<_> = request.inputs.iter().map(|(name, v)| NamedValue {
        name: name.clone(), schema: v.schema.clone(),
    }).collect();
    let search = enumerate(&ops, &inputs, &request.targets, &[], max_solves, request.max_routes).unwrap();
    let routes = search.routes.iter().map(|r| RouteOutcome {
        route_id: r.id.clone(), target: r.target.clone(), status: "planned".into(), root: None, output: None,
    }).collect();
    CooperationReport {
        schema: SCHEMA_COOPERATION_REPORT.into(), catalog_digest: digest(&ops).unwrap(),
        request, search, routes, execution: None, report_digest: String::new(),
    }
}

// Independent fixture for the merged receipt. Both roots invoke `finish` and
// produce `goal`; they share the baseline and differ one level below the root.
fn evaluated() -> CooperationReport {
    let mut report = planned(&["goal"], 16);
    assert_eq!(report.routes.len(), 2);
    report.request.mode = CooperationMode::Evaluate;
    let nodes = vec![
        cell("base", "baseline", "basis", &[("sample", "global:before")]),
        cell("mid-a", "left", "mid", &[("basis", "cell:base"), ("sample", "global:before")]),
        cell("mid-b", "right", "mid", &[("basis", "cell:base"), ("sample", "global:after")]),
        cell("a", "finish", "goal", &[("value", "cell:mid-a")]),
        cell("b", "finish", "goal", &[("value", "cell:mid-b")]),
    ];
    let plan = SharedPlan {
        schema: SCHEMA_SHARED_PLAN.into(), id: "fixture".into(), globals: report.request.inputs.clone(),
        nodes, derivations: vec![], roots: vec!["b".into(), "a".into()],
    };
    let steps = plan.nodes.iter().map(|n| (n.id.clone(), SharedStepResult {
        operation: n.operation.clone(), status: "ready".into(),
        output: Some(TypedValue { schema: n.output_schema.clone(), value: json!(n.id) }),
        hit_kind: Some("computed".into()), key: None, provenance: None, reason: None, derivation: None,
    })).collect::<BTreeMap<_, _>>();
    for (outcome, route) in report.routes.iter_mut().zip(&report.search.routes) {
        let root = if route.plan.nodes.iter().any(|n| n.operation == "left") { "a" } else { "b" };
        outcome.root = Some(root.into());
        outcome.status = steps[root].status.clone();
        outcome.output = steps[root].output.clone();
    }
    let result = SharedPlanResult {
        schema: SCHEMA_SHARED_PLAN_RESULT.into(), id: plan.id.clone(), complete: true,
        evaluations: 5, cache_hits: 0, roots: plan.roots.clone(),
        root_schemas: plan.roots.iter().map(|r| (r.clone(), "goal".into())).collect(),
        steps, source_session: None, input_sources: BTreeMap::new(), code_version: None,
    };
    report.execution = Some(PlanReceipt {
        schema: SCHEMA_PLAN_RECEIPT.into(), plan, result, conditions: BTreeMap::new(), execution_id: None,
        upstream: Vec::new(),
    });
    report
}

fn reseal(report: &mut CooperationReport) {
    report.report_digest.clear();
    report.report_digest = digest(report).unwrap();
}

fn check(mut report: CooperationReport) -> Vec<String> {
    reseal(&mut report);
    structural_violations(&report)
}

#[test]
fn same_schema_outcomes_cannot_exchange_values_or_whole_root_bindings_after_rehash() {
    let mut report = evaluated();
    assert_eq!(check(report.clone()), Vec::<String>::new());
    let (first, second) = report.routes.split_at_mut(1);
    assert_eq!(first[0].target, second[0].target);
    assert_ne!(first[0].output, second[0].output);
    std::mem::swap(&mut first[0].output, &mut second[0].output);
    assert!(check(report.clone()).iter().any(|e| e.contains("differs from its root step")));

    // Now even status, output, root operation and root schema agree with the
    // reported step. Only the binding to the planned ancestor DAG distinguishes them.
    let (first, second) = report.routes.split_at_mut(1);
    std::mem::swap(&mut first[0].root, &mut second[0].root);
    assert!(check(report).iter().any(|e| e.contains("not the execution DAG")));
}

#[test]
fn named_bindings_and_roles_matter_below_the_root() {
    let mut report = evaluated();
    let plan = &mut report.execution.as_mut().unwrap().plan;
    let original = shared_graph_keys(plan).unwrap();
    plan.nodes.iter_mut().find(|n| n.id == "mid-a").unwrap().inputs
        .insert("sample".into(), "global:after".into());
    let changed = shared_graph_keys(plan).unwrap();
    assert_ne!(original["a"], changed["a"]);
    assert_eq!(original["b"], changed["b"]);
    assert!(check(report).iter().any(|e| e.contains("not the execution DAG")));

    let mut report = evaluated();
    let plan = &mut report.execution.as_mut().unwrap().plan;
    let inputs = &mut plan.nodes.iter_mut().find(|n| n.id == "mid-a").unwrap().inputs;
    let sample = inputs.remove("sample").unwrap();
    inputs.insert("different_role".into(), sample);
    assert!(check(report).iter().any(|e| e.contains("not the execution DAG")));
}

#[test]
fn discover_and_zero_budget_evaluate_do_not_invent_observations() {
    let mut discovery = planned(&["goal"], 16);
    assert_eq!(check(discovery.clone()), Vec::<String>::new());
    discovery.routes[0].output = Some(TypedValue { schema: "goal".into(), value: json!(7) });
    assert!(!check(discovery).is_empty());

    let mut none = planned(&["sample", "absent"], 0);
    none.request.mode = CooperationMode::Evaluate;
    assert!(none.search.truncated && none.routes.is_empty());
    assert_eq!(none.search.targets[0].already_held.len(), 2);
    assert_eq!(check(none), Vec::<String>::new());
}

#[test]
fn blocked_roots_have_no_value_and_cached_steps_are_not_fresh_evaluations() {
    let mut report = evaluated();
    let result = &mut report.execution.as_mut().unwrap().result;
    let missing = result.steps.get_mut("mid-a").unwrap();
    missing.status = "needs_input".into();
    missing.output = None;
    missing.hit_kind = None;
    let blocked = result.steps.get_mut("a").unwrap();
    blocked.status = "blocked".into();
    blocked.output = None;
    blocked.hit_kind = None;
    let cached = result.steps.get_mut("b").unwrap();
    cached.status = "cached".into();
    cached.hit_kind = Some("exact".into());
    // A successfully returned value may itself describe an incomplete answer.
    cached.output.as_mut().unwrap().value = json!({"status": "partial", "missing": ["probe"]});
    result.complete = false;
    result.evaluations = 2;
    result.cache_hits = 1;
    for route in &mut report.routes {
        let step = &result.steps[route.root.as_ref().unwrap()];
        route.status = step.status.clone();
        route.output = step.output.clone();
    }
    assert_eq!(check(report.clone()), Vec::<String>::new());
    let mut double_counted = report.clone();
    double_counted.execution.as_mut().unwrap().result.evaluations += 1;
    assert!(check(double_counted).iter().any(|e| e.contains("counts disagree")));
    let blocked = report.routes.iter_mut().find(|r| r.status == "blocked").unwrap();
    blocked.output = Some(TypedValue { schema: "goal".into(), value: json!(0) });
    report.execution.as_mut().unwrap().result.steps.get_mut("a").unwrap().output = blocked.output.clone();
    assert!(!check(report).is_empty());
}

#[test]
fn digest_omissions_and_request_values_are_independent_checks() {
    let mut report = evaluated();
    reseal(&mut report);
    report.report_digest.push('x');
    assert!(structural_violations(&report).iter().any(|e| e.contains("report_digest")));
    report.request.inputs.get_mut("before").unwrap().value = json!("replaced");
    assert!(check(report.clone()).iter().any(|e| e.contains("execution globals")));
    report.request.omit_operations.push("left".into());
    report.search.excluded.push("left".into());
    assert!(check(report).iter().any(|e| e.contains("excluded operation `left`")));
}
