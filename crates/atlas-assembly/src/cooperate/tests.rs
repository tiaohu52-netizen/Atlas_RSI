use super::*;
use crate::{
    failure, operation, operation_result_ready, Component, ComponentAdapter, CompositionDefinition,
    CompositionStep, InputValue, Operation, OperationResult, ResultStatus, TypedOutput,
    SCHEMA_COMPONENT_DEFINITION,
};
use atlas_capability::cooperation::structural_violations;
use serde_json::json;
use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};

// Both routes have the same target, local root n3 and terminal operation.
// Only their *bound ancestry* identifies the correct output.
struct Branches {
    operations: Vec<Operation>,
    prefix_calls: Arc<AtomicUsize>,
    fail_right: bool,
}

fn edge(owner: &str, name: &str, from: &str, to: &str) -> Operation {
    operation(owner, name, &[("x", from, "source")], ("out", to, "result"), true, None)
}

impl ComponentAdapter for Branches {
    fn component(&self) -> Component {
        Component {
            id: "fixture".into(), version: "1".into(), operations: self.operations.clone(),
            non_authorities: vec![],
        }
    }

    fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let value = match op.id.as_str() {
            "fixture.prefix" => {
                self.prefix_calls.fetch_add(1, Ordering::SeqCst);
                inputs["x"].value.clone()
            }
            "fixture.right" if self.fail_right => {
                return failure(op, ResultStatus::Undetermined, "no_bound", "x", "bound missing", "supply bound");
            }
            "fixture.left" | "fixture.right" => {
                json!({"status": "undetermined", "via": op.id, "known": inputs["x"].value})
            }
            "fixture.finish" => inputs["x"].value.clone(),
            id => panic!("ineligible operation was invoked: {id}"),
        };
        operation_result_ready(op, value, inputs)
    }
}

fn fixture(fail_right: bool) -> (Catalog, Arc<AtomicUsize>) {
    let prefix_calls = Arc::new(AtomicUsize::new(0));
    let mut catalog = Catalog::new();
    catalog.register(Branches {
        operations: vec![
            edge("fixture", "prefix", "seed", "middle"),
            edge("fixture", "left", "middle", "branch"),
            edge("fixture", "right", "middle", "branch"),
            edge("fixture", "finish", "branch", "target"),
        ],
        prefix_calls: prefix_calls.clone(), fail_right,
    });
    (catalog, prefix_calls)
}

fn request(target: &str, mode: CooperationMode) -> CooperationRequest {
    CooperationRequest {
        schema: SCHEMA_COOPERATION_REQUEST.into(), mode,
        inputs: BTreeMap::from([
            ("sample:before".into(), TypedValue { schema: "seed".into(), value: json!(37) }),
            ("unused".into(), TypedValue { schema: "other".into(), value: json!(false) }),
        ]),
        targets: vec![target.into()], max_solves: 32, max_routes: 8, omit_operations: vec![],
        held_inputs: BTreeMap::new(),
    }
}

fn wrap(catalog: &mut Catalog, name: &str, inner: &str) {
    let op = catalog.operation(inner).unwrap();
    let definition = CompositionDefinition {
        schema: SCHEMA_COMPONENT_DEFINITION.into(), id: name.into(), version: "1".into(),
        inputs: op.inputs.clone(),
        steps: vec![CompositionStep {
            id: "value".into(), operation: inner.into(),
            inputs: BTreeMap::from([("x".into(), InputValue::Named { name: "x".into(), schema: op.inputs[0].schema.clone() })]),
        }],
        outputs: vec!["value".into()], locked_operations: BTreeMap::new(),
        typed_output: Some(TypedOutput { step: "value".into(), schema: op.output.schema.clone() }),
    };
    catalog.register_composition(definition).unwrap();
}

#[test]
fn same_schema_same_terminal_distinct_roots_and_one_real_prefix_call() {
    let (catalog, calls) = fixture(false);
    let mut req = request("target", CooperationMode::Discover);
    let planned = run(&catalog, &req).unwrap();
    assert_eq!(planned.routes.len(), 2);
    assert!(planned.routes.iter().all(|r| r.status == "planned" && r.root.is_none() && r.output.is_none()));
    assert!(planned.execution.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    req.mode = CooperationMode::Evaluate;
    let report = run(&catalog, &req).unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(structural_violations(&report).is_empty());
    let receipt = report.execution.as_ref().unwrap();
    assert_eq!((receipt.result.evaluations, receipt.result.cache_hits), (5, 0));
    assert!(receipt.execution_id.is_none());
    assert_eq!(receipt.plan.globals["sample:before"].value, json!(37));
    assert!(!receipt.plan.globals.contains_key("unused"));
    let mut by_plan_id: Vec<_> = report.search.routes.iter().collect();
    by_plan_id.sort_by(|a, b| a.plan.id.cmp(&b.plan.id));
    for (route, expected) in by_plan_id.iter().zip(["n3", "n5"]) {
        assert_eq!(route.plan.roots, ["cell:n3"]);
        let outcome = report.routes.iter().find(|r| r.route_id == route.id).unwrap();
        assert_eq!(outcome.root.as_deref(), Some(expected));
        assert_eq!(outcome.status, "ready");
        let value = &outcome.output.as_ref().unwrap().value;
        assert_eq!(value["status"], "undetermined");
        assert_eq!(value["via"], route.plan.nodes[1].operation.as_str());
        assert_eq!(value["known"], 37);
    }
    assert_eq!(run(&catalog, &req).unwrap(), report);
    assert_eq!(calls.load(Ordering::SeqCst), 2); // no reuse across runs, no invented execution id
}

#[test]
fn indexed_merge_includes_aliases_and_multiple_roots_without_changing_the_legacy_plan() {
    let (catalog, calls) = fixture(false);
    let req = request("target", CooperationMode::Discover);
    let report = run(&catalog, &req).unwrap();
    let mut a = shared_plan_from(&report.search.routes[0].plan, &req.inputs).unwrap();
    a.id = "a".into();
    let mut b = a.clone();
    b.id = "b".into();
    b.nodes.last_mut().unwrap().id = "last".into();
    b.roots = vec!["last".into(), "n1".into()];

    let (merged, index) = merge_shared_plans_indexed(&[b.clone(), a.clone()]).unwrap();
    assert_eq!(merged, crate::merge_shared_plans(&[a, b]).unwrap());
    assert_eq!(index, BTreeMap::from([
        (("a".into(), "n3".into()), "n3".into()),
        (("b".into(), "last".into()), "n3".into()),
        (("b".into(), "n1".into()), "n1".into()),
    ]));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn failure_blocks_its_own_root_without_erasing_the_other_route() {
    let (catalog, calls) = fixture(true);
    let report = run(&catalog, &request("target", CooperationMode::Evaluate)).unwrap();
    let receipt = report.execution.as_ref().unwrap();
    assert!(!receipt.result.complete);
    assert!(receipt.result.steps.values().any(|s| s.operation == "fixture.right" && s.status == "undetermined"));
    assert!(report.routes.iter().any(|r| r.status == "blocked" && r.output.is_none()));
    assert!(report.routes.iter().any(|r| r.status == "ready" && r.output.is_some()));
    assert!(structural_violations(&report).is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn omission_cannot_reenter_through_nested_approved_steps_and_definition_changes_digest() {
    let (mut a, _) = fixture(false);
    let mut b = a.clone();
    wrap(&mut a, "approved.alias", "fixture.left");
    wrap(&mut b, "approved.alias", "fixture.right");
    for catalog in [&mut a, &mut b] {
        wrap(catalog, "approved.outer", "approved.alias");
    }
    let mut req = request("branch", CooperationMode::Evaluate);
    let full = run(&a, &req).unwrap();
    let result = &full.execution.as_ref().unwrap().result;
    let outer = result.steps.values().find(|s| s.operation == "approved.outer").unwrap();
    assert_eq!(outer.status, "ready");
    assert_eq!(outer.output.as_ref().unwrap().value["via"], "fixture.left");
    assert_eq!(outer.provenance.as_ref().unwrap()["steps"][0]["provenance"]["steps"][0]["status"], "ready");
    assert_eq!(a.manifest(), b.manifest()); // identical public operations, different locked DAGs
    assert_ne!(full.catalog_digest, run(&b, &req).unwrap().catalog_digest);
    req.omit_operations = vec!["fixture.left".into()];
    let ablated = run(&a, &req).unwrap();
    assert_eq!(ablated.catalog_digest, full.catalog_digest);
    assert_eq!(ablated.search.excluded, ["approved.alias", "approved.outer", "fixture.left"]);
    assert_eq!(ablated.routes.len(), 1);
    assert_eq!(ablated.routes[0].output.as_ref().unwrap().value["via"], "fixture.right");
}

#[test]
fn eligibility_is_transitive_and_reentry_points_never_run() {
    let mut gated = edge("gate", "unavailable", "seed", "target");
    gated.availability = crate::Availability::Unavailable;
    let mut action = edge("gate", "action", "seed", "target");
    action.read_only = false;
    let mut random = edge("gate", "random", "seed", "target");
    random.deterministic = false;
    let mut catalog = Catalog::new();
    catalog.register(Branches {
        operations: vec![gated, action, random, edge("capability", "cooperate", "seed", "target"),
            edge("recursion", "specimen_lab", "seed", "target")],
        prefix_calls: Arc::new(AtomicUsize::new(0)), fail_right: false,
    });
    for op in catalog.operations() {
        let name = format!("wrapper.{}", op.id);
        wrap(&mut catalog, &name, &op.id);
        wrap(&mut catalog, &format!("outer.{}", op.id), &name);
    }
    let report = run(&catalog, &request("target", CooperationMode::Evaluate)).unwrap();
    assert!(report.search.routes.is_empty() && report.execution.is_none());
    assert!(!report.search.targets[0].gaps.is_empty());
}

#[test]
fn preflight_compares_the_live_output_not_only_the_two_plan_edge_labels() {
    let (catalog, calls) = fixture(false);
    let report = run(&catalog, &request("target", CooperationMode::Discover)).unwrap();
    let mut forged = report.search.routes[0].plan.clone();
    forged.target_schema = "wrong".into();
    forged.nodes.last_mut().unwrap().output_schema = "wrong".into();
    assert!(atlas_capability::plan_violations(&forged).is_empty());
    let error = validate_plan_ports(&[forged], &catalog).unwrap_err();
    assert!(error.contains("fixture.finish") && error.contains("wrong") && error.contains("target"), "{error}");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}
