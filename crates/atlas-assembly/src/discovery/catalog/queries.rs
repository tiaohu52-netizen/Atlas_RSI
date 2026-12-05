//! 目录查询面：组件、operation、variant 名单与机器可读清单。

use super::*;

impl Catalog {
    /// Variant names registered for one operation.
    pub fn variants(&self, id: &str) -> Vec<String> {
        self.variants
            .get(id)
            .map(|entries| entries.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Current parallel component descriptors.
    pub fn components(&self) -> Vec<Component> {
        self.components.values().cloned().collect()
    }

    /// Operation descriptor by stable id.
    pub fn operation(&self, id: &str) -> Option<&Operation> {
        self.operations.get(id)
    }

    /// Current operation descriptors in deterministic id order.
    pub fn operations(&self) -> Vec<Operation> {
        self.matching_operations(None, None)
    }

    /// Find operations by component id and/or output schema.
    pub fn matching_operations(&self, component: Option<&str>, output_schema: Option<&str>) -> Vec<Operation> {
        self.operations.values().filter(|operation| {
            component.map_or(true, |id| operation.component == id)
                && output_schema.map_or(true, |schema| operation.output.schema == schema)
        }).cloned().collect()
    }

    /// Machine-readable catalog including absent-feature explanations.
    pub fn manifest(&self) -> Value {
        let variants: Vec<Value> = self
            .variants
            .iter()
            .flat_map(|(operation, entries)| {
                entries.keys().map(move |variant| {
                    json!({"operation": operation, "variant": variant})
                })
            })
            .collect();
        serde_json::json!({
            "schema": crate::SCHEMA_ASSEMBLY,
            "components": self.components(),
            "operations": self.operations(),
            "variants": variants,
            "authority": "Typed operations declare their own effects. Model writes require explicit invocation. Training and external actions remain caller-owned.",
        })
    }
}
