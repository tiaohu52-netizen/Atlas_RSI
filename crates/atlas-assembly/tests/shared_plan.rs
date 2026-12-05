use atlas_assembly::{
    operation, operation_result_ready, Component, ComponentAdapter, Operation, OperationResult,
    SharedNode, SharedPlan, TypedValue,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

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
                        ("factor", "atlas.value.scalar/1", "factor"),
                    ],
                    ("product", "atlas.value.scalar/1", "product"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![],
        }
    }
    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let value = match operation.id.as_str() {
            "arithmetic.add" => inputs["a"].value.as_f64().unwrap() + inputs["b"].value.as_f64().unwrap(),
            "arithmetic.scale" => inputs["value"].value.as_f64().unwrap() * inputs["factor"].value.as_f64().unwrap(),
            _ => f64::NAN,
        };
        if value.is_finite() {
            operation_result_ready(operation, json!(value), inputs)
        } else {
            atlas_assembly::failure(operation, atlas_assembly::ResultStatus::Error, "math", "value", "non-finite", "fix inputs")
        }
    }
}

struct Nondeterministic;
impl ComponentAdapter for Nondeterministic {
    fn component(&self) -> Component {
        let mut tick = operation(
            "nondet",
            "tick",
            &[],
            ("value", "atlas.value.scalar/1", "value"),
            true,
            None,
        );
        tick.deterministic = false;
        Component {
            id: "nondet".into(),
            version: "1".into(),
            operations: vec![tick],
            non_authorities: vec![],
        }
    }
    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        operation_result_ready(operation, json!(1.0), inputs)
    }
}

fn scalar(value: f64) -> TypedValue {
    TypedValue { schema: "atlas.value.scalar/1".into(), value: json!(value) }
}

fn node(id: &str, operation: &str, inputs: BTreeMap<String, String>, key: &str, effect: &str) -> SharedNode {
    SharedNode {
        id: id.into(),
        operation: operation.into(),
        kind: atlas_assembly::shared_plan::NODE_KIND_CATALOG.into(),
        effect: effect.into(),
        inputs,
        semantic_key: key.into(),
        semantic: None,
        output_schema: "atlas.value.scalar/1".into(),
    }
}

fn fixture(a: f64, roots: &[&str]) -> SharedPlan {
    let mut sum = BTreeMap::new();
    sum.insert("a".into(), "global:a".into());
    sum.insert("b".into(), "global:b".into());
    let mut s1 = BTreeMap::new();
    s1.insert("value".into(), "cell:sum".into());
    s1.insert("factor".into(), "global:f1".into());
    let mut s2 = BTreeMap::new();
    s2.insert("value".into(), "cell:sum".into());
    s2.insert("factor".into(), "global:f2".into());
    let mut globals = BTreeMap::new();
    globals.insert("a".into(), scalar(a));
    globals.insert("b".into(), scalar(3.0));
    globals.insert("f1".into(), scalar(4.0));
    globals.insert("f2".into(), scalar(5.0));
    SharedPlan {
        schema: atlas_assembly::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: "shared-arithmetic".into(),
        globals,
        nodes: vec![
            node("sum", "arithmetic.add", sum, "arithmetic.add|v1", "read"),
            node("scaled1", "arithmetic.scale", s1, "arithmetic.scale|v1|f1", "read"),
            node("scaled2", "arithmetic.scale", s2, "arithmetic.scale|v1|f2", "read"),
        ],
        derivations: Vec::new(),
        roots: roots.iter().map(|s| s.to_string()).collect(),
    }
}

fn cache_path() -> PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("atlas-shared-plan-{}-{nanos}.json", std::process::id()))
}

fn sum_only(a: f64) -> SharedPlan {
    let mut plan = fixture(a, &["sum"]);
    plan.id = "sum-plan".into();
    plan.nodes.truncate(1);
    plan.globals.remove("f1");
    plan.globals.remove("f2");
    plan
}

fn scaled(a: f64) -> SharedPlan {
    let mut plan = fixture(a, &["scaled1"]);
    plan.id = "scaled-plan".into();
    plan
}

#[path = "shared_plan/cache_policy.rs"]
mod cache_policy;
#[path = "shared_plan/derivation.rs"]
mod derivation;
#[path = "shared_plan/plan_basics.rs"]
mod plan_basics;
#[path = "shared_plan/promotion.rs"]
mod promotion;
#[path = "shared_plan/worker_bridge.rs"]
mod worker_bridge;
