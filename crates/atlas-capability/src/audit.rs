//! Connectivity audit for the declared operation graph.
//!
//! This is a measurement of the current catalog, not a quality verdict. It
//! exposes where a schema has producers/consumers, where the graph depends on
//! external request values, and where an operation remains isolated.

#![forbid(unsafe_code)]

use crate::plan::{OperationConstraint, OperationSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Capability audit contract id.
pub const SCHEMA_CAPABILITY_AUDIT: &str = "atlas.capability_audit/1";

/// Producers and consumers of one schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SchemaFanout {
    /// Schema id.
    pub schema: String,
    /// Operations that produce it.
    pub producers: Vec<String>,
    /// Operations that consume it.
    pub consumers: Vec<String>,
}

/// Optional ports and cross-port constraints declared by one operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperationPolicyFact {
    /// Operation id.
    pub operation: String,
    /// Input roles that may be absent.
    pub optional_ports: Vec<String>,
    /// Declared cross-port constraints.
    pub constraints: Vec<OperationConstraint>,
}

/// Current connectivity facts over declared operation ports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityAudit {
    /// Schema id; must equal [`SCHEMA_CAPABILITY_AUDIT`].
    pub schema: String,
    /// Stable audit id.
    pub id: String,
    /// Number of operations.
    pub operations: usize,
    /// Number of distinct schemas mentioned by any port.
    pub schemas: usize,
    /// Number of direct producer -> consumer links (one per schema edge).
    pub direct_links: usize,
    /// Operations whose output is consumed by at least one operation.
    pub operations_with_consumed_output: usize,
    /// Operations with at least one input produced by another operation.
    pub operations_with_produced_input: usize,
    /// Operations declaring at least one optional input port.
    #[serde(default)]
    pub operations_with_optional_ports: usize,
    /// Operations declaring cross-port constraints.
    #[serde(default)]
    pub operations_with_constraints: usize,
    /// Components participating in at least one cross-operation link.
    pub components_with_cross_links: usize,
    /// Distinct components.
    pub components: usize,
    /// Output schemas with no consumer operation.
    pub unconsumed_outputs: Vec<String>,
    /// Input schemas with no producer operation (external declarations).
    pub producerless_inputs: Vec<String>,
    /// Schemas with more than one producer.
    pub multi_producer: Vec<SchemaFanout>,
    /// Schemas with more than one consumer.
    pub multi_consumer: Vec<SchemaFanout>,
    /// Optional ports and constraints, one entry per operation that declares them.
    #[serde(default)]
    pub policy_operations: Vec<OperationPolicyFact>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Compute connectivity facts from operation declarations.
pub fn audit(operations: &[OperationSpec]) -> CapabilityAudit {
    let mut producers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut consumers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut components = BTreeSet::new();
    let mut operations_with_consumed_output = BTreeSet::new();
    let mut operations_with_produced_input = BTreeSet::new();
    let mut linked_components = BTreeSet::new();
    for operation in operations {
        components.insert(operation.component.as_str());
        producers
            .entry(operation.output_schema.clone())
            .or_default()
            .insert(operation.id.clone());
        for port in &operation.inputs {
            consumers
                .entry(port.schema.clone())
                .or_default()
                .insert(operation.id.clone());
        }
    }
    let mut direct_links = 0usize;
    for (schema, output_ops) in &producers {
        if let Some(input_ops) = consumers.get(schema) {
            for producer in output_ops {
                for consumer in input_ops {
                    direct_links += 1;
                    operations_with_consumed_output.insert(producer.as_str());
                    operations_with_produced_input.insert(consumer.as_str());
                    // Component-level links are only used for the count.
                    if let Some(operation) = operations.iter().find(|item| &item.id == producer) {
                        linked_components.insert(operation.component.as_str());
                    }
                    if let Some(operation) = operations.iter().find(|item| &item.id == consumer) {
                        linked_components.insert(operation.component.as_str());
                    }
                }
            }
        }
    }
    let schemas: BTreeSet<&str> = producers
        .keys()
        .chain(consumers.keys())
        .map(String::as_str)
        .collect();
    let mut multi_producer = Vec::new();
    let mut multi_consumer = Vec::new();
    for schema in &schemas {
        if let Some(items) = producers.get(*schema) {
            if items.len() > 1 {
                multi_producer.push(SchemaFanout {
                    schema: (*schema).to_string(),
                    producers: items.iter().cloned().collect(),
                    consumers: consumers
                        .get(*schema)
                        .map(|set| set.iter().cloned().collect())
                        .unwrap_or_default(),
                });
            }
        }
        if let Some(items) = consumers.get(*schema) {
            if items.len() > 1 {
                multi_consumer.push(SchemaFanout {
                    schema: (*schema).to_string(),
                    producers: producers
                        .get(*schema)
                        .map(|set| set.iter().cloned().collect())
                        .unwrap_or_default(),
                    consumers: items.iter().cloned().collect(),
                });
            }
        }
    }
    let mut policy_operations: Vec<OperationPolicyFact> = operations
        .iter()
        .filter_map(|operation| {
            let optional_ports: Vec<String> = operation
                .inputs
                .iter()
                .filter(|port| !port.required)
                .map(|port| port.role.clone())
                .collect();
            if optional_ports.is_empty() && operation.constraints.is_empty() {
                return None;
            }
            Some(OperationPolicyFact {
                operation: operation.id.clone(),
                optional_ports,
                constraints: operation.constraints.clone(),
            })
        })
        .collect();
    policy_operations.sort_by(|left, right| left.operation.cmp(&right.operation));
    let operations_with_optional_ports = policy_operations
        .iter()
        .filter(|operation| !operation.optional_ports.is_empty())
        .count();
    let operations_with_constraints = policy_operations
        .iter()
        .filter(|operation| !operation.constraints.is_empty())
        .count();
    let mut meta = Map::new();
    meta.insert(
        "definitions".into(),
        Value::from(
            "producerless inputs are external declarations; unconsumed outputs are terminal capabilities",
        ),
    );
    CapabilityAudit {
        schema: SCHEMA_CAPABILITY_AUDIT.into(),
        id: "catalog-connectivity".into(),
        operations: operations.len(),
        schemas: schemas.len(),
        direct_links,
        operations_with_consumed_output: operations_with_consumed_output.len(),
        operations_with_produced_input: operations_with_produced_input.len(),
        operations_with_optional_ports,
        operations_with_constraints,
        components_with_cross_links: linked_components.len(),
        components: components.len(),
        unconsumed_outputs: schemas
            .iter()
            .filter(|schema| !consumers.contains_key(**schema))
            .map(|schema| (*schema).to_string())
            .collect(),
        producerless_inputs: schemas
            .iter()
            .filter(|schema| !producers.contains_key(**schema))
            .map(|schema| (*schema).to_string())
            .collect(),
        multi_producer,
        multi_consumer,
        policy_operations,
        meta,
    }
}

#[cfg(test)]
mod tests;
