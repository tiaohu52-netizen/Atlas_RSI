use super::*;
use atlas_assembly::{
    operation, operation_result_ready, Component, ComponentAdapter, Operation, OperationResult,
    TypedValue,
};
use atlas_capability::PlanNode;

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

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        operation_result_ready(operation, Value::from(1.0), inputs)
    }
}

#[test]
fn preflight_rejects_nondeterministic_operations() {
    let mut catalog = Catalog::new();
    catalog.register(Nondeterministic);
    let plan = CapabilityPlan {
        schema: atlas_capability::SCHEMA_CAPABILITY_PLAN.into(),
        id: "p".into(),
        target_schema: "atlas.value.scalar/1".into(),
        inputs: Vec::new(),
        nodes: vec![PlanNode {
            id: "n1".into(),
            operation: "nondet.tick".into(),
            component: "nondet".into(),
            inputs: BTreeMap::new(),
            output_schema: "atlas.value.scalar/1".into(),
            semantic_key: String::new(),
        }],
        roots: vec!["cell:n1".into()],
        complete: true,
        missing: Vec::new(),
        meta: serde_json::Map::new(),
    };
    let error = validate_plan_ports(&[plan], &catalog).unwrap_err();
    assert!(error.to_string().contains("不是确定性"), "{error}");
}
