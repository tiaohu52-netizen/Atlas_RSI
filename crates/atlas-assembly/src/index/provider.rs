//! Rust provider for a deterministic component index.
//!
//! The index is derived from the live assembly catalog, backend registry entries,
//! and atlas-registry schema ownership. It is descriptive only: it does not
//! execute backends or infer capabilities that are not declared by those inputs.

use crate::{Catalog, Component, Operation, Port};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[cfg(feature = "core_components")]
use atlas_backend::BackendRegistry;

/// Source-level evidence retained for a component record.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLevels {
    /// Facts explicitly declared by a component or manifest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared: Vec<String>,
    /// Facts deterministically derived from declarations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived: Vec<String>,
    /// Runtime observations supplied by the caller.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed: Vec<String>,
}

/// A stable port description in the provider output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderPort {
    /// Port name.
    pub name: String,
    /// Port schema id.
    pub schema: String,
    /// Port meaning.
    pub description: String,
    /// Whether the port is required.
    pub required: bool,
}

/// One component or backend record produced by the Rust provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentRecord {
    /// Stable record id.
    pub id: String,
    /// Record kind (`component` or `backend`).
    pub kind: String,
    /// Contract version.
    pub version: String,
    /// Implementation language, when known.
    pub implementation_language: String,
    /// Declared, derived, and observed evidence levels.
    pub source_levels: SourceLevels,
    /// Responsibility statement.
    pub responsibility: String,
    /// Explicit non-authorities.
    pub non_authorities: Vec<String>,
    /// Input and output ports grouped by operation id.
    pub ports: BTreeMap<String, Vec<ProviderPort>>,
    /// Operation availability copied from the catalog.
    #[serde(default)]
    pub operation_status: BTreeMap<String, String>,
    /// Operations owned by this component, in the shared contract's shape.
    ///
    /// 字段名与 `atlas.component_index/1` 契约的 `ComponentRecord::operations` 一致：
    /// 一个契约 id 不允许有两种形状，两个入口对同一个事实必须用同名同型的字段。
    /// 曾经的事实：`component explain` 只给 `operation_status`（id→状态映射），
    /// 消费方在里面找 `operations` 找不到，把有 2 个 operation 的 `structure`
    /// 误记成"零操作"（2026-11-03 审计实测到该误判）。
    #[serde(default)]
    pub operations: Vec<atlas_assembly_contract::index::OperationRecord>,
    /// Synthetic records are descriptive fixtures and never executable.
    #[serde(default)]
    pub synthetic: bool,
    /// Current availability/status.
    pub status: String,
    /// Evidence references and summaries.
    pub evidence: Vec<String>,
    /// Known limitations and missing authority.
    pub limitations: Vec<String>,
    /// Original source, such as `<catalog>` or a manifest path.
    pub source: String,
}

/// Deterministic component index exposed by the provider.
///
/// 这个类型与 `atlas-assembly-contract` 的 `ComponentIndex` 共用 `atlas.component_index/1`，
/// 所以它必须满足那份契约（契约由后者生成）：`id` 是契约的必填项，早先的写法接住调用方给的
/// id 却把它丢掉，于是 `atlas component index` 的产物过不了 Atlas 自己的 `atlas check`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentIndex {
    /// Provider protocol id.
    pub schema: String,
    /// 索引身份：由谁生成这份索引（契约要求必填）。
    pub id: String,
    /// Components sorted by stable id.
    pub components: Vec<ComponentRecord>,
    /// Counts and source metadata used to generate the index.
    pub generated_from: BTreeMap<String, Value>,
}

impl ComponentIndex {
    /// Build an index from component declarations without backend metadata.
    pub fn from_components<I>(id: impl Into<String>, components: I) -> Self
    where
        I: IntoIterator<Item = Component>,
    {
        let mut records = components.into_iter().map(|component| component_record(&component)).collect::<Vec<_>>();
        records.sort_by(|a, b| a.id.cmp(&b.id));
        let mut generated_from = BTreeMap::new();
        generated_from.insert("catalog_components".into(), json!(records.len()));
        Self {
            schema: "atlas.component_index/1".into(),
            id: id.into(),
            components: records,
            generated_from,
        }
    }

    /// Validate this index against the live assembly catalog.
    pub fn check(&self, catalog: &Catalog) -> Vec<String> {
        #[cfg(feature = "core_components")]
        let expected = ComponentIndex::from_catalog(catalog, None);
        #[cfg(not(feature = "core_components"))]
        let expected = ComponentIndex::from_catalog(catalog);
        let mut errors = Vec::new();
        if self.schema != expected.schema { errors.push(format!("schema_mismatch: expected {}, got {}", expected.schema, self.schema)); }

        let actual_components: std::collections::BTreeSet<_> = self.components.iter().map(|item| item.id.as_str()).collect();
        let expected_components: std::collections::BTreeSet<_> = expected.components.iter().map(|item| item.id.as_str()).collect();
        for id in expected_components.difference(&actual_components) { errors.push(format!("component_missing: {id}")); }
        for id in actual_components.difference(&expected_components) { errors.push(format!("component_extra: {id}")); }

        for record in &self.components {
            let Some(current) = expected.components.iter().find(|item| item.id == record.id) else { continue; };
            if record.version != current.version { errors.push(format!("version_drift: {}", record.id)); }
            let actual_operations: std::collections::BTreeSet<_> = record.ports.keys().map(String::as_str).collect();
            let expected_operations: std::collections::BTreeSet<_> = current.ports.keys().map(String::as_str).collect();
            for id in expected_operations.difference(&actual_operations) { errors.push(format!("operation_missing:{}:{}", record.id, id)); }
            for id in actual_operations.difference(&expected_operations) { errors.push(format!("operation_extra:{}:{}", record.id, id)); }
            if record.ports != current.ports { errors.push(format!("port_drift: {}", record.id)); }
            if record.operation_status != current.operation_status { errors.push(format!("operation_status_drift: {}", record.id)); }
            if record.operations != current.operations { errors.push(format!("operations_list_drift: {}", record.id)); }
            if record.synthetic { errors.push(format!("synthetic_executable: {}", record.id)); }
            if record.evidence != current.evidence || record.source != current.source {
                errors.push(format!("provenance_drift: {}", record.id));
            }
            if record.source_levels.observed.iter().any(|item| record.source_levels.declared.contains(item)) {
                errors.push(format!("evidence_drift: {} promotes declared evidence to observed", record.id));
            }
        }
        errors
    }

    /// Explain one component without inventing operation metadata.
    pub fn explain(&self, id: &str) -> Option<&ComponentRecord> {
        self.components.iter().find(|item| item.id == id)
    }

    /// Build an index from an assembly catalog and optional backend registry.
    #[cfg(feature = "core_components")]
    pub fn from_catalog(catalog: &Catalog, backends: Option<&BackendRegistry>) -> Self {
        let mut records = catalog
            .components()
            .iter()
            .map(component_record)
            .collect::<Vec<_>>();
        if let Some(registry) = backends {
            records.extend(registry.entries().iter().map(backend_record));
        }
        records.sort_by(|a, b| a.id.cmp(&b.id));
        let mut generated_from = BTreeMap::new();
        generated_from.insert("catalog_components".into(), json!(catalog.components().len()));
        generated_from.insert("catalog_operations".into(), json!(catalog.operations().len()));
        generated_from.insert(
            "backend_manifests".into(),
            json!(backends.map_or(0, |registry| registry.entries().len())),
        );
        generated_from.insert("schema_families".into(), json!(atlas_registry::family_names()));
        Self {
            schema: "atlas.component_index/1".into(),
            // 身份说清索引来自哪里；条目数与后端清单数记在 generated_from 里。
            id: if backends.is_some() { "catalog+backends".to_string() } else { "catalog".to_string() },
            components: records,
            generated_from,
        }
    }

    /// Build an index when the optional backend integration is disabled.
    #[cfg(not(feature = "core_components"))]
    pub fn from_catalog(catalog: &Catalog) -> Self {
        let mut records = catalog.components().iter().map(component_record).collect::<Vec<_>>();
        records.sort_by(|a, b| a.id.cmp(&b.id));
        let mut generated_from = BTreeMap::new();
        generated_from.insert("catalog_components".into(), json!(catalog.components().len()));
        generated_from.insert("catalog_operations".into(), json!(catalog.operations().len()));
        Self {
            schema: "atlas.component_index/1".into(),
            id: "catalog".to_string(),
            components: records,
            generated_from,
        }
    }
}

/// 把目录里的 operation 映射成共享契约的形状。
///
/// 契约 `atlas.component_index/1` 的 `OperationRecord` 要求 `version`，而目录里的
/// operation 不带自己的版本 ⇒ 取所属组件的版本，而不是在这里编一个常量：
/// 版本是数据，不是可以就地写死的字面量。
fn operation_record(operation: &Operation) -> atlas_assembly_contract::index::OperationRecord {
    atlas_assembly_contract::index::OperationRecord {
        id: operation.id.clone(),
        version: operation.version.clone(),
        inputs: operation
            .inputs
            .iter()
            .map(|item| (item.name.clone(), item.schema.clone()))
            .collect(),
        output: operation.output.schema.clone(),
        availability: match operation.availability {
            crate::Availability::Ready => atlas_assembly_contract::contract::Availability::Ready,
            crate::Availability::Unavailable => atlas_assembly_contract::contract::Availability::Unavailable,
        },
        evidence: Vec::new(),
        sources: vec![atlas_assembly_contract::index::SourceRef {
            kind: "catalog".into(),
            id: format!("operation:{}", operation.id),
            revision: None,
            extensions: Default::default(),
        }],
        extensions: Default::default(),
    }
}

fn component_record(component: &Component) -> ComponentRecord {
    let mut ports = BTreeMap::new();
    let mut operation_status = BTreeMap::new();
    let mut operations = Vec::new();
    let mut declared = vec![format!("component:{}", component.id)];
    let mut derived = Vec::new();
    for operation in &component.operations {
        let mut operation_ports = operation.inputs.iter().map(port).collect::<Vec<_>>();
        operation_ports.push(port(&operation.output));
        ports.insert(operation.id.clone(), operation_ports);
        operation_status.insert(operation.id.clone(), match operation.availability { crate::Availability::Ready => "ready", crate::Availability::Unavailable => "not_ready" }.into());
        operations.push(operation_record(operation));
        declared.push(format!("operation:{}", operation.id));
        derived.push(format!("availability:{}={:?}", operation.id, operation.availability));
    }
    ComponentRecord {
        id: component.id.clone(),
        kind: "component".into(),
        version: component.version.clone(),
        implementation_language: "rust".into(),
        source_levels: SourceLevels { declared, derived, observed: Vec::new() },
        responsibility: "pure evidence computation and typed operation routing".into(),
        non_authorities: component.non_authorities.clone(),
        ports,
        operation_status,
        operations,
        synthetic: false,
        status: if component.operations.iter().all(|op| matches!(op.availability, crate::Availability::Ready)) { "ready".into() } else { "partially_available".into() },
        evidence: vec!["atlas-assembly::Catalog".into()],
        limitations: vec!["runtime observations are not inferred by the provider".into()],
        source: "<catalog>".into(),
    }
}

fn port(port: &Port) -> ProviderPort {
    ProviderPort { name: port.name.clone(), schema: port.schema.clone(), description: port.description.clone(), required: port.required }
}

#[cfg(feature = "core_components")]
fn backend_record(entry: &atlas_backend::BackendEntry) -> ComponentRecord {
    let manifest = &entry.manifest;
    let mut declared = vec![format!("backend:{}", manifest.id)];
    declared.extend(manifest.capabilities.iter().map(|cap| format!("quantity:{}", cap.quantity)));
    let mut evidence = vec!["atlas-backend::BackendManifest".into(), entry.source.clone()];
    if let Some(provenance) = manifest.provenance.get("source").and_then(Value::as_str) {
        evidence.push(provenance.into());
    }
    ComponentRecord {
        id: format!("backend:{}", manifest.id),
        kind: "backend".into(),
        version: "1".into(),
        implementation_language: manifest.kind.to_string(),
        source_levels: SourceLevels { declared, derived: vec![format!("capabilities={}", manifest.capabilities.len())], observed: Vec::new() },
        responsibility: "declared external capability selected through backend registry".into(),
        non_authorities: vec!["automatic capability invention".into(), "silent value substitution".into()],
        ports: BTreeMap::new(),
        operation_status: BTreeMap::new(),
        // 后端 manifest 声明的是外部能力，不是组件 operation。
        operations: Vec::new(),

        synthetic: false,
        status: match manifest.available { Some(true) => "available", Some(false) => "unavailable", None => "unknown" }.into(),
        evidence,
        limitations: vec!["manifest availability is not a runtime health check".into()],
        source: entry.source.clone(),
    }
}

/// Return the registry-owned schema families used as provider evidence.
pub fn schema_families() -> Vec<&'static str> {
    atlas_registry::family_names()
}

#[cfg(test)]
mod tests;
