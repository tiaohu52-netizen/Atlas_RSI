//! Capability graph construction and path queries.
//!
//! The graph is a measurement over existing declarations: registry entries,
//! check rules, component ports and backend manifests. It never invents a node.

use crate::Fault;
use atlas_assembly::{CapabilityEdge, CapabilityGraph, CapabilityNode, ComponentIndex};
use atlas_backend::BackendManifest;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

pub(super) fn load_backends(dir: Option<&str>) -> Result<Vec<BackendManifest>, Fault> {
    let Some(dir) = crate::backend::read_registry_dir(dir)? else {
        return Ok(Vec::new());
    };
    let registry = crate::backend::load_registry(&dir)?;
    let mut out: Vec<_> = registry.entries().iter().map(|entry| entry.manifest.clone()).collect();
    out.sort_by(|left, right| left.id.cmp(&right.id));
    Ok(out)
}

fn schema_node(schema: &str) -> String {
    format!("schema:{schema}")
}

pub(super) fn normalize_schema_id(raw: &str) -> String {
    if raw.starts_with("schema:") {
        raw.to_string()
    } else {
        schema_node(raw)
    }
}

pub(super) fn operation_schemas(catalog: &atlas_assembly::Catalog) -> BTreeMap<String, (Vec<String>, String)> {
    let mut out = BTreeMap::new();
    for operation in catalog.operations() {
        out.insert(
            operation.id.clone(),
            (
                operation
                    .inputs
                    .iter()
                    .map(|port| port.schema.clone())
                    .collect(),
                operation.output.schema.clone(),
            ),
        );
    }
    out
}

pub(super) fn build_graph(index: &ComponentIndex, backends: &[BackendManifest]) -> CapabilityGraph {
    let mut nodes: BTreeMap<String, CapabilityNode> = BTreeMap::new();
    let mut edges: BTreeSet<(String, String, String)> = BTreeSet::new();
    let entries = atlas_registry::entries().to_vec();
    for entry in &entries {
        let id = schema_node(entry.schema_id);
        nodes.insert(
            id.clone(),
            CapabilityNode {
                id,
                kind: "schema".into(),
                label: entry.schema_id.to_string(),
                family: Some(entry.family.to_string()),
            },
        );
    }
    let rules = atlas_check::rules().to_vec();
    for rule in &rules {
        let id = format!("rule:{}", rule.id);
        nodes.insert(
            id.clone(),
            CapabilityNode {
                id: id.clone(),
                kind: "rule".into(),
                label: rule.id.clone(),
                family: None,
            },
        );
        if rule.kind != atlas_check::KIND_ANY {
            if let Some(entry) = entries.iter().find(|entry| entry.kind == rule.kind) {
                edges.insert((id, schema_node(entry.schema_id), "validates".into()));
            }
        }
    }
    for component in &index.components {
        let component_id = format!("component:{}", component.id);
        nodes.insert(
            component_id.clone(),
            CapabilityNode {
                id: component_id.clone(),
                kind: "component".into(),
                label: component.id.clone(),
                family: None,
            },
        );
        for (operation_name, ports) in &component.ports {
            let operation_id = format!("operation:{}", operation_name);
            nodes.insert(
                operation_id.clone(),
                CapabilityNode {
                    id: operation_id.clone(),
                    kind: "operation".into(),
                    label: operation_name.clone(),
                    family: Some(component.id.clone()),
                },
            );
            edges.insert((component_id.clone(), operation_id.clone(), "owns".into()));
            for input in ports.iter().take(ports.len().saturating_sub(1)) {
                let input_id = schema_node(&input.schema);
                nodes.entry(input_id.clone()).or_insert(CapabilityNode {
                    id: input_id.clone(),
                    kind: "schema".into(),
                    label: input.schema.clone(),
                    family: None,
                });
                edges.insert((input_id, operation_id.clone(), "consumes".into()));
            }
            let Some(output) = ports.last() else { continue; };
            let output_id = schema_node(&output.schema);
            nodes.entry(output_id.clone()).or_insert(CapabilityNode {
                id: output_id.clone(),
                kind: "schema".into(),
                label: output.schema.clone(),
                family: None,
            });
            edges.insert((operation_id, output_id, "produces".into()));
        }
    }
    for backend in backends {
        let backend_id = format!("backend:{}", backend.id);
        nodes.insert(
            backend_id.clone(),
            CapabilityNode {
                id: backend_id.clone(),
                kind: "backend".into(),
                label: backend.id.clone(),
                family: Some(backend.kind.as_str().to_string()),
            },
        );
        for capability in &backend.capabilities {
            let quantity_id = format!("quantity:{}", capability.quantity);
            nodes.entry(quantity_id.clone()).or_insert(CapabilityNode {
                id: quantity_id.clone(),
                kind: "quantity".into(),
                label: capability.quantity.clone(),
                family: None,
            });
            edges.insert((backend_id.clone(), quantity_id, "provides".into()));
        }
    }
    let mut generated_from = BTreeMap::new();
    generated_from.insert("operations".into(), json!(index.components.iter().map(|c| c.ports.len()).sum::<usize>()));
    generated_from.insert("backends".into(), json!(backends.len()));
    generated_from.insert("components".into(), json!(index.components.len()));
    generated_from.insert("registry_kinds".into(), json!(entries.len()));
    generated_from.insert("rules".into(), json!(rules.len()));
    CapabilityGraph {
        schema: atlas_assembly::SCHEMA_CAPABILITY_GRAPH.into(),
        nodes: nodes.into_values().collect(),
        edges: edges
            .into_iter()
            .map(|(from, to, relation)| CapabilityEdge { from, to, relation })
            .collect(),
        generated_from,
    }
}

pub(super) fn routes_between(
    graph: &CapabilityGraph,
    from: &str,
    to: &str,
    max_depth: usize,
    max_routes: Option<usize>,
) -> Vec<Vec<String>> {
    let mut consumers: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for edge in &graph.edges {
        if edge.relation == "consumes" {
            consumers
                .entry(edge.from.as_str())
                .or_default()
                .push((edge.to.as_str(), edge.from.as_str()));
        }
    }
    let mut producers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for edge in &graph.edges {
        if edge.relation == "produces" {
            producers
                .entry(edge.from.as_str())
                .or_default()
                .push(edge.to.as_str());
        }
    }
    let start = from.to_string();
    let target = to.to_string();
    let mut queue = VecDeque::new();
    queue.push_back((start.clone(), Vec::<String>::new()));
    let mut visited = BTreeSet::new();
    let mut routes = Vec::new();
    while let Some((schema, path)) = queue.pop_front() {
        if path.len() >= max_depth || max_routes.is_some_and(|limit| routes.len() >= limit) {
            continue;
        }
        if !visited.insert((schema.clone(), path.len())) {
            continue;
        }
        if schema == target && !path.is_empty() {
            routes.push(path);
            continue;
        }
        if let Some(operations) = consumers.get(schema.as_str()) {
            for (operation, _) in operations {
                let operation_label = operation.trim_start_matches("operation:").to_string();
                if let Some(outputs) = producers.get(*operation) {
                    for output in outputs {
                        let mut next_path = path.clone();
                        next_path.push(operation_label.clone());
                        queue.push_back(((*output).to_string(), next_path));
                    }
                }
            }
        }
    }
    routes
}

pub(super) fn report(graph: &CapabilityGraph, out: Option<&Path>, as_json: bool) -> Result<(), Fault> {
    let value = serde_json::to_value(graph).map_err(|error| Fault::Runtime(error.to_string()))?;
    super::write_value(&value, out, as_json)
}
