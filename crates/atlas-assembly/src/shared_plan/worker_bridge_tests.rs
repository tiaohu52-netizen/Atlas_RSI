//! worker 桥接线自检：目录节点逐字一致、缺桥具名阻塞、有桥产出可复算证据。

use super::*;
use crate::{operation, operation_result_ready, Component, ComponentAdapter, Operation};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Arithmetic;

impl ComponentAdapter for Arithmetic {
    fn component(&self) -> Component {
        Component {
            id: "arithmetic".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "arithmetic",
                    "add",
                    &[
                        ("a", "atlas.value.scalar/1", "left"),
                        ("b", "atlas.value.scalar/1", "right"),
                    ],
                    ("sum", "atlas.value.scalar/1", "sum"),
                    true,
                    None,
                ),
                operation(
                    "arithmetic",
                    "scale",
                    &[
                        ("value", "atlas.value.scalar/1", "input"),
                        ("factor", "atlas.value.scalar/1", "scale"),
                    ],
                    ("product", "atlas.value.scalar/1", "product"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let value = match operation.id.as_str() {
            "arithmetic.add" => {
                inputs["a"].value.as_f64().unwrap() + inputs["b"].value.as_f64().unwrap()
            }
            "arithmetic.scale" => {
                inputs["value"].value.as_f64().unwrap()
                    * inputs["factor"].value.as_f64().unwrap()
            }
            _ => f64::NAN,
        };
        operation_result_ready(operation, json!(value), inputs)
    }
}

fn catalog() -> Catalog {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    catalog
}

fn scalar(value: f64) -> TypedValue {
    TypedValue {
        schema: "atlas.value.scalar/1".into(),
        value: json!(value),
    }
}

fn node(
    id: &str,
    operation: &str,
    kind: &str,
    effect: &str,
    inputs: BTreeMap<String, String>,
    semantic_key: &str,
) -> SharedNode {
    SharedNode {
        id: id.into(),
        operation: operation.into(),
        kind: kind.into(),
        effect: effect.into(),
        inputs,
        semantic_key: semantic_key.into(),
        semantic: None,
        output_schema: "atlas.value.scalar/1".into(),
    }
}

fn plan(nodes: Vec<SharedNode>, roots: &[&str]) -> SharedPlan {
    SharedPlan {
        schema: SCHEMA_SHARED_PLAN.into(),
        id: "worker-bridge-test".into(),
        globals: BTreeMap::from([
            ("a".into(), scalar(2.0)),
            ("b".into(), scalar(3.0)),
            ("f".into(), scalar(4.0)),
        ]),
        nodes,
        derivations: Vec::new(),
        roots: roots.iter().map(|root| (*root).to_string()).collect(),
    }
}

fn sum_plan() -> SharedPlan {
    plan(
        vec![node(
            "sum",
            "arithmetic.add",
            NODE_KIND_CATALOG,
            "read",
            BTreeMap::from([
                ("a".into(), "global:a".into()),
                ("b".into(), "global:b".into()),
            ]),
            "",
        )],
        &["sum"],
    )
}

fn mixed_plan() -> SharedPlan {
    plan(
        vec![
            node(
                "sum",
                "arithmetic.add",
                NODE_KIND_CATALOG,
                "read",
                BTreeMap::from([
                    ("a".into(), "global:a".into()),
                    ("b".into(), "global:b".into()),
                ]),
                "",
            ),
            node(
                "worker",
                "worker.multiply",
                NODE_KIND_WORKER,
                "read",
                BTreeMap::from([
                    ("value".into(), "cell:sum".into()),
                    ("factor".into(), "global:f".into()),
                ]),
                "",
            ),
        ],
        &["sum", "worker"],
    )
}

#[test]
fn catalog_plan_is_identical_with_and_without_bridge() {
    let catalog = catalog();
    let plan = sum_plan();
    let without = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
    let calls = AtomicUsize::new(0);
    let bridge_fn = |_call: &WorkerCall| -> Result<TypedValue, String> {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(scalar(0.0))
    };
    let bridge = &bridge_fn;
    let with = run_shared_plan_with_worker_bridge(
        &catalog,
        None,
        &plan,
        &plan.roots,
        None,
        None,
        None,
        Some(bridge),
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(without, with);
    assert!(with.complete);
    assert_eq!(with.steps["sum"].status, "ready");
    assert_eq!(with.steps["sum"].output.as_ref().unwrap().value, json!(5.0));
}

#[test]
fn worker_node_without_bridge_is_blocked_and_leaves_catalog_steps_untouched() {
    let catalog = catalog();
    let plan = mixed_plan();
    let result = run_shared_plan(&catalog, None, &plan, &plan.roots, None).unwrap();
    assert!(!result.complete);
    assert_eq!(result.steps["sum"].status, "ready");
    assert_eq!(
        result.steps["sum"].output.as_ref().unwrap().value,
        json!(5.0)
    );
    let worker = &result.steps["worker"];
    assert_eq!(worker.status, "blocked");
    assert!(worker.output.is_none());
    let reason = worker.reason.as_ref().unwrap();
    assert!(reason.contains("缺少 bridge"), "{reason}");

    let catalog_only =
        run_shared_plan(&catalog, None, &sum_plan(), &["sum".to_string()], None).unwrap();
    assert_eq!(result.steps["sum"], catalog_only.steps["sum"]);
}

#[test]
fn worker_node_with_bridge_is_ready_and_records_provenance() {
    let catalog = catalog();
    let plan = mixed_plan();
    let calls = AtomicUsize::new(0);
    let bridge_fn = |call: &WorkerCall| -> Result<TypedValue, String> {
        calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(call.op, "worker.multiply");
        let value = call.inputs["value"].value.as_f64().unwrap()
            * call.inputs["factor"].value.as_f64().unwrap();
        Ok(scalar(value))
    };
    let bridge = &bridge_fn;
    let result = run_shared_plan_with_worker_bridge(
        &catalog,
        None,
        &plan,
        &plan.roots,
        None,
        None,
        None,
        Some(bridge),
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(result.complete);
    let worker = &result.steps["worker"];
    assert_eq!(worker.status, "ready");
    assert_eq!(worker.output.as_ref().unwrap().value, json!(20.0));
    assert!(worker.key.is_none(), "worker 节点默认不进语义缓存");
    let provenance = worker.provenance.as_ref().expect("provenance");
    assert!(provenance.is_object());
    assert_eq!(provenance["op"], json!("worker.multiply"));
    assert!(provenance["bridge"].is_string());
}

#[test]
fn node_violations_name_kind_and_worker_read_constraints() {
    let valid = node(
        "n",
        "worker.op",
        NODE_KIND_WORKER,
        "read",
        BTreeMap::new(),
        "",
    );
    assert!(valid.node_violations().is_empty());

    let bad_kind = node("n", "worker.op", "action", "read", BTreeMap::new(), "");
    assert!(bad_kind
        .node_violations()
        .iter()
        .any(|violation| violation.contains("kind")));

    let bad_effect = node(
        "n",
        "worker.op",
        NODE_KIND_WORKER,
        "write",
        BTreeMap::new(),
        "",
    );
    assert!(bad_effect
        .node_violations()
        .iter()
        .any(|violation| violation.contains("effect") && violation.contains("只读纯性")));

    let empty_id = node(
        " ",
        "worker.op",
        NODE_KIND_CATALOG,
        "read",
        BTreeMap::new(),
        "",
    );
    assert!(empty_id
        .node_violations()
        .iter()
        .any(|violation| violation.contains("id")));

    let empty_operation = node("n", " ", NODE_KIND_CATALOG, "read", BTreeMap::new(), "");
    assert!(empty_operation
        .node_violations()
        .iter()
        .any(|violation| violation.contains("operation")));
}

#[test]
fn legacy_plan_json_without_kind_parses_as_catalog_and_keeps_behavior() {
    let legacy: SharedPlan = serde_json::from_value(json!({
        "schema": SCHEMA_SHARED_PLAN,
        "id": "legacy",
        "globals": {
            "a": {"schema": "atlas.value.scalar/1", "value": 2.0},
            "b": {"schema": "atlas.value.scalar/1", "value": 3.0}
        },
        "nodes": [{
            "id": "sum",
            "operation": "arithmetic.add",
            "effect": "read",
            "inputs": {"a": "global:a", "b": "global:b"},
            "semantic_key": "",
            "output_schema": "atlas.value.scalar/1"
        }],
        "roots": ["sum"]
    }))
    .unwrap();
    assert_eq!(legacy.nodes[0].kind, NODE_KIND_CATALOG);
    assert!(legacy.nodes[0].node_violations().is_empty());

    let catalog = catalog();
    let plain = run_shared_plan(&catalog, None, &legacy, &legacy.roots, None).unwrap();
    let bridge_fn = |_call: &WorkerCall| -> Result<TypedValue, String> { Ok(scalar(0.0)) };
    let bridge = &bridge_fn;
    let with_bridge = run_shared_plan_with_worker_bridge(
        &catalog,
        None,
        &legacy,
        &legacy.roots,
        None,
        None,
        None,
        Some(bridge),
    )
    .unwrap();
    assert_eq!(plain, with_bridge);
    assert!(plain.complete);
    assert_eq!(plain.steps["sum"].status, "ready");
    assert_eq!(
        plain.steps["sum"].output.as_ref().unwrap().value,
        json!(5.0)
    );
}
