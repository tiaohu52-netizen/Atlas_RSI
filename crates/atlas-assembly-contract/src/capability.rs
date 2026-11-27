//! Capability graph contracts.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use crate::*;

/// One node in the capability graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CapabilityNode {
    /// Stable node id (`schema:…`, `operation:…`, `component:…`, `rule:…`).
    pub id: String,
    /// Node kind.
    pub kind: String,
    /// Human-readable label.
    pub label: String,
    /// Owning family, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
}

/// One directed relation in the capability graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CapabilityEdge {
    /// Source node id.
    pub from: String,
    /// Target node id.
    pub to: String,
    /// `owns` / `consumes` / `produces` / `validates`.
    pub relation: String,
}

/// A deterministic snapshot of what the current catalog, registry and rules
/// can produce and consume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CapabilityGraph {
    /// Schema id.
    pub schema: String,
    /// Nodes in stable id order.
    pub nodes: Vec<CapabilityNode>,
    /// Edges in stable `(from, to, relation)` order.
    pub edges: Vec<CapabilityEdge>,
    /// Counts and provenance of the sources used to build the graph.
    #[serde(default)]
    pub generated_from: BTreeMap<String, serde_json::Value>,
}

impl CapabilityGraph {
    /// Structural validation: unique nodes, known endpoints, non-empty relations.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA_CAPABILITY_GRAPH {
            errors.push(format!(
                "schema 必须是 {SCHEMA_CAPABILITY_GRAPH}，得到 {}",
                self.schema
            ));
        }
        let mut ids = BTreeSet::new();
        for node in &self.nodes {
            if node.id.trim().is_empty() {
                errors.push("node id 不能为空".into());
            }
            if !ids.insert(node.id.as_str()) {
                errors.push(format!("node `{}` 重复", node.id));
            }
            if node.kind.trim().is_empty() || node.label.trim().is_empty() {
                errors.push(format!("node `{}` 的 kind/label 不能为空", node.id));
            }
        }
        let mut seen = BTreeSet::new();
        for edge in &self.edges {
            if !ids.contains(edge.from.as_str()) || !ids.contains(edge.to.as_str()) {
                errors.push(format!(
                    "edge {} -> {} 的端点不在 nodes 里",
                    edge.from, edge.to
                ));
            }
            if edge.relation.trim().is_empty() {
                errors.push("edge relation 不能为空".into());
            }
            if !seen.insert((edge.from.as_str(), edge.to.as_str(), edge.relation.as_str())) {
                errors.push(format!(
                    "edge {} -> {} ({}) 重复",
                    edge.from, edge.to, edge.relation
                ));
            }
        }
        errors
    }
}
