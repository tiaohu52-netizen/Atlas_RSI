use super::*;
use atlas_assembly::{
    operation, operation_result_ready, Component, ComponentAdapter, Operation, OperationResult,
    TypedValue,
};
use atlas_capability::PlanNode;

struct Gated;

impl ComponentAdapter for Gated {
    fn component(&self) -> Component {
        Component {
            id: "gated".into(),
            version: "1".into(),
            operations: vec![operation(
                "gated",
                "op",
                &[],
                ("value", "atlas.value.scalar/1", "value"),
                false,
                Some("feature gated"),
            )],
            non_authorities: vec![],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        operation_result_ready(operation, Value::from(0.0), inputs)
    }
}

#[test]
fn preflight_rejects_unavailable_operations() {
    let mut catalog = Catalog::new();
    catalog.register(Gated);
    let plan = CapabilityPlan {
        schema: atlas_capability::SCHEMA_CAPABILITY_PLAN.into(),
        id: "p".into(),
        target_schema: "atlas.value.scalar/1".into(),
        inputs: Vec::new(),
        nodes: vec![PlanNode {
            id: "n1".into(),
            operation: "gated.op".into(),
            component: "gated".into(),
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
    assert!(error.to_string().contains("feature gated"), "{error}");
}
