//! Bounded exhaustive discovery of operation combinations.
//!
//! The single-target planner answers "how do I reach this schema?". Discovery
//! answers "what new schemas become reachable if I compose any applicable
//! operations, layer by layer?". It is breadth-first, deduplicates by the set
//! of available schemas, and stops at explicit depth/state limits. Each new
//! target gets a typed plan reconstructed from the actual operation path.

#![forbid(unsafe_code)]

use crate::plan::{
    constraints_hold, kind_holds, plan_violations, CapabilityPlan, OperationSpec, PlanInput,
    PlanNode,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Discovery report contract id.
pub const SCHEMA_CAPABILITY_DISCOVERY: &str = "atlas.capability_discovery/1";

/// One applied operation transition during bounded discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiscoveryStep {
    /// Depth after applying this operation (1-based).
    pub depth: usize,
    /// Operation applied.
    pub operation: String,
    /// Newly produced schema.
    pub schema: String,
    /// Full operation path that reaches the new state.
    pub path: Vec<String>,
    /// Schemas available after the transition.
    pub available: Vec<String>,
}

/// One reachable target schema and its reconstructed plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiscoveredTarget {
    /// Produced schema.
    pub schema: String,
    /// First (minimal BFS) depth at which it appeared.
    pub depth: usize,
    /// Operation path that produced it first.
    pub path: Vec<String>,
    /// Typed plan for this target; omitted in compact/no-plan discovery.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<CapabilityPlan>,
}

/// Bounded exhaustive reachability report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityDiscovery {
    /// Schema id; must equal [`SCHEMA_CAPABILITY_DISCOVERY`].
    pub schema: String,
    /// Stable discovery id.
    pub id: String,
    /// Caller-provided seed schemas.
    pub from: Vec<String>,
    /// Maximum number of operations in a path.
    pub depth_limit: usize,
    /// Maximum number of distinct available-schema states.
    pub state_limit: usize,
    /// Maximum number of recorded transitions.
    pub transition_limit: usize,
    /// Distinct states actually explored.
    pub states_explored: usize,
    /// True when a limit stopped the search before exhaustion.
    pub truncated: bool,
    /// Every observed transition, in BFS order.
    pub combinations: Vec<DiscoveryStep>,
    /// First plan per reachable schema, in first-reached order.
    pub targets: Vec<DiscoveredTarget>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Run bounded BFS over available-schema sets.
pub fn discover(
    operations: &[OperationSpec],
    have: &[&str],
    depth_limit: usize,
    state_limit: usize,
) -> CapabilityDiscovery {
    discover_with_options(operations, have, depth_limit, state_limit, true, true)
}

/// Run bounded BFS; `include_plans=false` omits full plans, and
/// `include_combinations=false` omits the per-transition log.
pub fn discover_with_options(
    operations: &[OperationSpec],
    have: &[&str],
    depth_limit: usize,
    state_limit: usize,
    include_plans: bool,
    include_combinations: bool,
) -> CapabilityDiscovery {
    discover_with_preferences(
        operations,
        have,
        depth_limit,
        state_limit,
        include_plans,
        include_combinations,
        &[],
    )
}

/// Run bounded BFS with explicit producer preferences.
///
/// Preferred operations are ordered first inside each BFS layer, so their
/// outputs become the first recorded path/plan for a schema. Preferences only
/// reorder existing operations; they never add one.
pub fn discover_with_preferences(
    operations: &[OperationSpec],
    have: &[&str],
    depth_limit: usize,
    state_limit: usize,
    include_plans: bool,
    include_combinations: bool,
    preferred: &[&str],
) -> CapabilityDiscovery {
    let preferred_set: BTreeSet<String> =
        preferred.iter().map(|id| id.to_string()).collect();
    let mut usable: Vec<&OperationSpec> = operations
        .iter()
        .filter(|operation| operation.read_only && operation.deterministic)
        .collect();
    usable.sort_by(|left, right| {
        let left_preferred = preferred_set.contains(&left.id);
        let right_preferred = preferred_set.contains(&right.id);
        right_preferred
            .cmp(&left_preferred)
            .then_with(|| left.id.cmp(&right.id))
    });
    let seed: BTreeSet<String> = have
        .iter()
        .map(|schema| schema.to_string())
        .collect();
    let mut seen: BTreeSet<BTreeSet<String>> = BTreeSet::new();
    seen.insert(seed.clone());
    let mut queue: VecDeque<(BTreeSet<String>, Vec<String>)> = VecDeque::new();
    queue.push_back((seed, Vec::new()));
    let mut combinations = Vec::new();
    let transition_limit = state_limit.saturating_mul(8).max(1);
    let mut transitions = 0usize;
    let mut targets = Vec::new();
    let mut target_seen = BTreeSet::new();
    let mut truncated = false;
    let mut states_explored = 0usize;
    let mut constraint_skipped: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    while let Some((available, path)) = queue.pop_front() {
        states_explored += 1;
        if path.len() >= depth_limit {
            continue;
        }
        for operation in &usable {
            if operation
                .inputs
                .iter()
                .any(|port| port.required && !available.contains(&port.schema))
            {
                continue;
            }
            let bound_roles: BTreeSet<String> = operation
                .inputs
                .iter()
                .filter(|port| available.contains(&port.schema))
                .map(|port| port.role.clone())
                .collect();
            if !constraints_hold(&operation.constraints, &bound_roles) {
                let detail = operation
                    .constraints
                    .iter()
                    .filter(|constraint| {
                        !kind_holds(&constraint.kind, &constraint.ports, &bound_roles)
                    })
                    .map(|constraint| {
                        format!("{}({})", constraint.kind, constraint.ports.join(","))
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                constraint_skipped
                    .entry(operation.id.clone())
                    .or_default()
                    .insert(detail);
                continue;
            }
            if available.contains(&operation.output_schema) {
                continue;
            }
            let mut next = available.clone();
            next.insert(operation.output_schema.clone());
            if seen.len() >= state_limit {
                truncated = true;
                break;
            }
            if !seen.insert(next.clone()) {
                continue;
            }
            if transitions >= transition_limit {
                truncated = true;
                break;
            }
            transitions += 1;
            let mut next_path = path.clone();
            next_path.push(operation.id.clone());
            if include_combinations {
                combinations.push(DiscoveryStep {
                    depth: next_path.len(),
                    operation: operation.id.clone(),
                    schema: operation.output_schema.clone(),
                    path: next_path.clone(),
                    available: next.iter().cloned().collect(),
                });
            }
            if target_seen.insert(operation.output_schema.clone()) {
                let plan = if include_plans {
                    plan_for_path(operations, have, &next_path)
                } else {
                    None
                };
                if !include_plans || plan.is_some() {
                    targets.push(DiscoveredTarget {
                        schema: operation.output_schema.clone(),
                        depth: next_path.len(),
                        path: next_path.clone(),
                        plan,
                    });
                }
            }
            queue.push_back((next, next_path));
        }
        if truncated {
            break;
        }
    }

    let mut meta = Map::new();
    meta.insert(
        "ordering".into(),
        Value::from("BFS over available-schema sets; dedup by set; operations sorted by id"),
    );
    meta.insert("include_plans".into(), Value::from(include_plans));
    meta.insert("include_combinations".into(), Value::from(include_combinations));
    if !constraint_skipped.is_empty() {
        let mut skipped = Map::new();
        for (operation, reasons) in &constraint_skipped {
            skipped.insert(
                operation.clone(),
                Value::from(reasons.iter().cloned().collect::<Vec<_>>()),
            );
        }
        meta.insert("constraint_skipped".into(), Value::Object(skipped));
    }
    if !preferred.is_empty() {
        meta.insert(
            "preferred_operations".into(),
            Value::from(preferred.iter().map(|id| id.to_string()).collect::<Vec<_>>()),
        );
        let mut used: BTreeSet<String> = BTreeSet::new();
        for target in &targets {
            for operation in &target.path {
                if preferred_set.contains(operation) {
                    used.insert(operation.clone());
                }
            }
        }
        meta.insert(
            "preference_used".into(),
            Value::from(used.into_iter().collect::<Vec<_>>()),
        );
    }
    CapabilityDiscovery {
        schema: SCHEMA_CAPABILITY_DISCOVERY.into(),
        id: format!("capability-discovery-{}", sanitize(&have.join("+"))),
        from: have.iter().map(|schema| schema.to_string()).collect(),
        depth_limit,
        state_limit,
        transition_limit,
        states_explored,
        truncated,
        combinations,
        targets,
        meta,
    }
}

fn plan_for_path(
    operations: &[OperationSpec],
    have: &[&str],
    path: &[String],
) -> Option<CapabilityPlan> {
    let by_id: BTreeMap<&str, &OperationSpec> =
        operations.iter().map(|operation| (operation.id.as_str(), operation)).collect();
    let mut bindings: BTreeMap<String, String> = have
        .iter()
        .map(|schema| (schema.to_string(), format!("input:{schema}")))
        .collect();
    let inputs: BTreeSet<String> = have.iter().map(|schema| schema.to_string()).collect();
    let mut nodes = Vec::new();
    let mut counter = 0usize;    for operation_id in path {
        let operation = by_id.get(operation_id.as_str())?;
        let mut node_inputs = BTreeMap::new();
        for port in &operation.inputs {
            match bindings.get(&port.schema) {
                Some(source) => {
                    node_inputs.insert(port.role.clone(), source.clone());
                }
                None if port.required => return None,
                None => {}
            }
        }
        let bound_roles: BTreeSet<String> = node_inputs.keys().cloned().collect();
        if !constraints_hold(&operation.constraints, &bound_roles) {
            return None;
        }
        counter += 1;
        let id = format!("n{counter}");
        let signature = node_inputs
            .iter()
            .map(|(role, source)| format!("{role}={source}"))
            .collect::<Vec<_>>()
            .join("&");
        nodes.push(PlanNode {
            id: id.clone(),
            operation: operation.id.clone(),
            component: operation.component.clone(),
            inputs: node_inputs,
            output_schema: operation.output_schema.clone(),
            semantic_key: format!("discovery:{}:{}", operation.id, signature),
        });
        bindings.insert(operation.output_schema.clone(), format!("cell:{id}"));
    }
    let target = path.last().and_then(|last| by_id.get(last.as_str()))?;
    let root = bindings.get(&target.output_schema)?.clone();
    let used_inputs: BTreeSet<String> = nodes
        .iter()
        .flat_map(|node| node.inputs.values())
        .filter_map(|source| source.strip_prefix("input:").map(str::to_string))
        .collect();
    let plan = CapabilityPlan {
        schema: crate::plan::SCHEMA_CAPABILITY_PLAN.into(),
        id: format!("discovery-plan-{}", sanitize(&target.output_schema)),
        target_schema: target.output_schema.clone(),
        inputs: inputs
            .into_iter()
            .filter(|schema| used_inputs.contains(schema))
            .map(|schema| PlanInput { name: schema.clone(), schema })
            .collect(),
        nodes,
        roots: vec![root],
        complete: true,
        missing: Vec::new(),
        meta: Map::new(),
    };
    if plan_violations(&plan).is_empty() {
        Some(plan)
    } else {
        None
    }
}

fn sanitize(value: &str) -> String {
    value
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect::<String>()
        .trim_matches('_')
        .to_string()
}

#[cfg(test)]
mod tests;
