//! Cell names and cache keys change at merge. Operation ids, output schemas and
//! the bindings of individual roles do not. Hash the latter bottom-up, once per
//! cell (a diamond need not be expanded into a tree).

use super::super::digest;
use crate::CapabilityPlan;
use atlas_assembly_contract::SharedPlan;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

struct Node<'a> {
    id: &'a str,
    operation: &'a str,
    schema: &'a str,
    inputs: &'a BTreeMap<String, String>,
}

#[derive(Serialize)]
enum Source<'a> {
    Input { name: &'a str, schema: &'a str },
    Cell { key: &'a str },
}

fn graph_keys<'a>(
    nodes: impl Iterator<Item = Node<'a>>,
    input_prefix: &str,
    schemas: BTreeMap<&str, &str>,
) -> Result<BTreeMap<String, String>, String> {
    let mut by_id = BTreeMap::new();
    for node in nodes {
        let id = node.id;
        if id.trim().is_empty() || by_id.insert(id, node).is_some() {
            return Err(format!("empty or duplicate cell id `{id}`"));
        }
    }
    let mut keys = BTreeMap::<String, String>::new();
    let mut visiting = BTreeSet::new();
    for start in by_id.keys().copied() {
        let mut stack = vec![(start, false)];
        while let Some((id, finish)) = stack.pop() {
            if keys.contains_key(id) {
                continue;
            }
            let node = by_id.get(id).ok_or_else(|| format!("unknown cell `{id}`"))?;
            if !finish {
                if !visiting.insert(id) {
                    return Err(format!("cell `{id}` depends on itself"));
                }
                stack.push((id, true));
                stack.extend(node.inputs.values().filter_map(|s| s.strip_prefix("cell:").map(|d| (d, false))));
                continue;
            }
            let mut bindings = BTreeMap::new();
            for (role, source) in node.inputs {
                let bound = if let Some(name) = source.strip_prefix(input_prefix) {
                    let schema = schemas.get(name).ok_or_else(|| format!("cell `{id}`: unknown input `{name}`"))?;
                    Source::Input { name, schema }
                } else if let Some(dep) = source.strip_prefix("cell:") {
                    let key = keys.get(dep).ok_or_else(|| format!("cell `{id}`: unresolved cell `{dep}`"))?;
                    Source::Cell { key }
                } else {
                    return Err(format!("cell `{id}` role `{role}` has invalid source `{source}`"));
                };
                bindings.insert(role, bound);
            }
            let key = digest(&(node.operation, node.schema, bindings))?;
            keys.insert(id.to_string(), key);
            visiting.remove(id);
        }
    }
    Ok(keys)
}

pub(super) fn route_keys(plan: &CapabilityPlan) -> Result<(String, BTreeMap<String, String>), String> {
    let [root] = plan.roots.as_slice() else {
        return Err("a route must have one producer root".into());
    };
    let id = root.strip_prefix("cell:").ok_or_else(|| format!("route root `{root}` is not a producer cell"))?;
    let keys = graph_keys(
        plan.nodes.iter().map(|n| Node {
            id: &n.id,
            operation: &n.operation,
            schema: &n.output_schema,
            inputs: &n.inputs,
        }),
        "input:",
        plan.inputs.iter().map(|i| (i.name.as_str(), i.schema.as_str())).collect(),
    )?;
    let root_key = keys.get(id).ok_or_else(|| format!("unknown route root `{root}`"))?.clone();
    Ok((root_key, keys))
}

/// Identity of a single producer route, independent of local cell ids. Named
/// inputs are identified by name and schema; their values belong to the request.
pub fn route_graph_key(plan: &CapabilityPlan) -> Result<String, String> {
    route_keys(plan).map(|(root_key, _)| root_key)
}

/// Local shared cell id → rooted graph identity, on the same terms as
/// [`route_graph_key`]. No operation is evaluated to resolve these keys.
pub fn shared_graph_keys(plan: &SharedPlan) -> Result<BTreeMap<String, String>, String> {
    graph_keys(
        plan.nodes.iter().map(|n| Node {
            id: &n.id,
            operation: &n.operation,
            schema: &n.output_schema,
            inputs: &n.inputs,
        }),
        "global:",
        plan.globals.iter().map(|(k, v)| (k.as_str(), v.schema.as_str())).collect(),
    )
}
