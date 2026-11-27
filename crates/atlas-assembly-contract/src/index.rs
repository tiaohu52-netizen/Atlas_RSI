//! Component and operation index contracts.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use crate::*;

/// A source location contributing to a component index record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SourceRef {
    /// Source kind, such as `crate`, `module`, `manifest`, or `runtime`.
    pub kind: String,
    /// Stable source identifier or path.
    pub id: String,
    /// Optional source revision or version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Open source metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

/// A reference to evidence emitted or consumed by an operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EvidenceRef {
    /// Evidence schema id, including version.
    pub schema: String,
    /// Direction relative to the operation or component.
    pub direction: String,
    /// Optional semantic role or port name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Open evidence metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

/// One operation entry in a component index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OperationRecord {
    /// Stable operation id.
    pub id: String,
    /// Operation contract version.
    pub version: String,
    /// Declared input schemas keyed by port name.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// Output schema id.
    pub output: String,
    /// Implementation availability.
    pub availability: Availability,
    /// Evidence schemas associated with the operation.
    #[serde(default)]
    pub evidence: Vec<EvidenceRef>,
    /// Sources supporting this record.
    #[serde(default)]
    pub sources: Vec<SourceRef>,
    /// Open operation metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

/// One component entry in a component index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ComponentRecord {
    /// Stable component id.
    pub id: String,
    /// Component contract version.
    pub version: String,
    /// Operations exposed by the component.
    #[serde(default)]
    pub operations: Vec<OperationRecord>,
    /// Capabilities explicitly outside the component's authority.
    #[serde(default)]
    pub non_authorities: Vec<String>,
    /// Sources supporting this record.
    #[serde(default)]
    pub sources: Vec<SourceRef>,
    /// Open component metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

/// A deterministic, language-neutral index of available components and operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ComponentIndex {
    /// Schema id.
    pub schema: String,
    /// Index identity or snapshot id.
    pub id: String,
    /// Components in stable id order.
    #[serde(default)]
    pub components: Vec<ComponentRecord>,
    /// Sources used to build this index.
    #[serde(default)]
    pub sources: Vec<SourceRef>,
    /// Counts and source metadata used to generate this index.
    ///
    /// 提供方（`atlas-assembly::index::provider`）用它记录条目数与后端清单数；
    /// 写进契约是为了让**同一个 id 只有一种形状**：以前提供方带着这个字段却不带契约要求的
    /// `id`，于是 `atlas component index` 的产物过不了自己生成的 schema。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub generated_from: BTreeMap<String, Value>,
    /// Open index metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

impl ComponentIndex {
    /// Build a stable index from the existing assembly component declarations.
    pub fn from_components<I>(id: impl Into<String>, components: I) -> Self
    where
        I: IntoIterator<Item = Component>,
    {
        let mut records: Vec<_> = components.into_iter().map(|component| ComponentRecord {
            id: component.id,
            version: component.version,
            operations: component.operations.into_iter().map(|operation| OperationRecord {
                id: operation.id,
                version: operation.version,
                inputs: operation.inputs.into_iter().map(|port| (port.name, port.schema)).collect(),
                output: operation.output.schema,
                availability: operation.availability,
                evidence: Vec::new(),
                sources: Vec::new(),
                extensions: BTreeMap::new(),
            }).collect(),
            non_authorities: component.non_authorities,
            sources: Vec::new(),
            extensions: BTreeMap::new(),
        }).collect();
        records.sort_by(|a, b| a.id.cmp(&b.id));
        for record in &mut records { record.operations.sort_by(|a, b| a.id.cmp(&b.id)); }
        Self {
            schema: SCHEMA_COMPONENT_INDEX.into(),
            id: id.into(),
            components: records,
            sources: Vec::new(),
            generated_from: BTreeMap::new(),
            extensions: BTreeMap::new(),
        }
    }
}
#[cfg(test)]
mod tests;
