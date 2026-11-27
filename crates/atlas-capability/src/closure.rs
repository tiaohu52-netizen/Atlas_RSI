//! Capability closure: what can still be computed from the values I already have?
//!
//! The closure is a monotone fixed point over declared operation ports. It is
//! not a target-directed search (that is `discover`): every reachable schema is
//! reported together with one witness plan, and a bounded run reports what it
//! did not expand instead of pretending completeness.

use crate::plan::{constraints_hold, plan_violations, plan_with_preferences, CapabilityPlan, OperationSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Closure request contract id.
pub const SCHEMA_CLOSURE_REQUEST: &str = "atlas.capability_closure_request/1";

/// Closure result contract id.
pub const SCHEMA_CAPABILITY_CLOSURE: &str = "atlas.capability_closure/1";

fn default_max_depth() -> usize {
    8
}

fn default_max_nodes() -> usize {
    1024
}

/// A closure request: already-held schemas plus the declared operation surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityClosureRequest {
    /// Schema id; must equal [`SCHEMA_CLOSURE_REQUEST`].
    pub schema: String,
    /// Schemas already available as values.
    pub available: Vec<String>,
    /// Declared operations; every port is data, no implicit catalog lookup.
    #[serde(default)]
    pub operations: Vec<OperationSpec>,
    /// Maximum derivation depth from `available` (0 means only inputs).
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
    /// Maximum number of reachable schemas.
    #[serde(default = "default_max_nodes")]
    pub max_nodes: usize,
}

/// One reachable schema and its witness plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClosureWitness {
    /// Reachable schema.
    pub schema: String,
    /// Shortest declared derivation from the request inputs.
    pub plan: CapabilityPlan,
}

/// Capability closure result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityClosure {
    /// Schema id; must equal [`SCHEMA_CAPABILITY_CLOSURE`].
    pub schema: String,
    /// The exact request this result was computed from; the law replays it.
    pub request: CapabilityClosureRequest,
    /// Schemas present before closure.
    pub inputs: Vec<String>,
    /// Reachable schemas with witness plans, sorted by schema.
    pub reachable: Vec<ClosureWitness>,
    /// True when the closure is incomplete: at least one declared output is on the frontier.
    pub truncated: bool,
    /// Schemas on the frontier (union of the two causes below, sorted; never silently dropped).
    pub frontier: Vec<String>,
    /// Frontier entries cut by the depth/node budget. Raising the budget can expand them.
    #[serde(default)]
    pub budget_truncated: Vec<String>,
    /// Frontier entries whose witness plan cannot be completed from the request inputs:
    /// a required producer edge is missing. Raising the budget cannot fix these.
    #[serde(default)]
    pub missing_producer: Vec<String>,
    /// Operation-port evaluations performed.
    pub evaluations: usize,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Compute the closure of `request.available` over the declared operations.
pub fn capability_closure(request: &CapabilityClosureRequest) -> CapabilityClosure {
    let mut available: BTreeSet<String> = request.available.iter().cloned().collect();
    let mut depth: BTreeMap<String, usize> = available
        .iter()
        .map(|schema| (schema.clone(), 0usize))
        .collect();
    let mut reachable: BTreeMap<String, CapabilityPlan> = BTreeMap::new();
    let mut budget_frontier: BTreeSet<String> = BTreeSet::new();
    let mut missing_frontier: BTreeSet<String> = BTreeSet::new();
    let mut evaluations = 0usize;
    loop {
        let mut progress = false;
        for operation in &request.operations {
            if !operation.read_only || !operation.deterministic {
                continue;
            }
            if available.contains(&operation.output_schema) {
                continue;
            }
            evaluations += 1;
            let mut bound = BTreeSet::new();
            let mut input_depth = 0usize;
            let mut runnable = true;
            for port in &operation.inputs {
                if let Some(port_depth) = depth.get(&port.schema) {
                    bound.insert(port.role.clone());
                    input_depth = input_depth.max(*port_depth);
                } else if port.required {
                    runnable = false;
                    break;
                }
            }
            if !runnable || !constraints_hold(&operation.constraints, &bound) {
                continue;
            }
            let operation_depth = input_depth + 1;
            if operation_depth > request.max_depth || available.len() >= request.max_nodes {
                budget_frontier.insert(operation.output_schema.clone());
                continue;
            }
            let have: Vec<&str> = request.available.iter().map(String::as_str).collect();
            let plan = plan_with_preferences(
                &request.operations,
                &have,
                &operation.output_schema,
                &[],
            );
            if !plan.complete {
                missing_frontier.insert(operation.output_schema.clone());
                continue;
            }
            available.insert(operation.output_schema.clone());
            depth.insert(operation.output_schema.clone(), operation_depth);
            reachable.insert(operation.output_schema.clone(), plan);
            progress = true;
        }
        if !progress {
            break;
        }
    }
    let mut meta = Map::new();
    meta.insert("available".into(), Value::from(available.len() as u64));
    meta.insert(
        "rule".into(),
        Value::from("不动点：available_{k+1} = available_k ∪ {op.outputs | op.inputs ⊆ available_k}"),
    );
    // 两类前沿互斥：预算截断可以由「加大预算」修复，缺生产者边不能。
    let missing_frontier: BTreeSet<String> =
        missing_frontier.difference(&budget_frontier).cloned().collect();
    let frontier: BTreeSet<String> = budget_frontier.union(&missing_frontier).cloned().collect();
    CapabilityClosure {
        schema: SCHEMA_CAPABILITY_CLOSURE.into(),
        request: request.clone(),
        inputs: {
            let mut inputs: Vec<String> = request.available.iter().cloned().collect();
            inputs.sort();
            inputs.dedup();
            inputs
        },
        reachable: reachable
            .into_iter()
            .map(|(schema, plan)| ClosureWitness { schema, plan })
            .collect(),
        truncated: !frontier.is_empty(),
        frontier: frontier.into_iter().collect(),
        budget_truncated: budget_frontier.into_iter().collect(),
        missing_producer: missing_frontier.into_iter().collect(),
        evaluations,
        meta,
    }
}

/// Verify a closure by replaying its exact request and checking its witness plans.
pub fn capability_closure_violations(closure: &CapabilityClosure) -> Vec<String> {
    let mut messages = Vec::new();
    if closure.schema != SCHEMA_CAPABILITY_CLOSURE {
        messages.push(format!(
            "schema 必须是 {SCHEMA_CAPABILITY_CLOSURE}，得到 {}",
            closure.schema
        ));
    }
    if closure.request.schema != SCHEMA_CLOSURE_REQUEST {
        messages.push(format!(
            "request.schema 必须是 {SCHEMA_CLOSURE_REQUEST}，得到 {}",
            closure.request.schema
        ));
    }
    let mut sorted = closure.inputs.clone();
    sorted.sort();
    sorted.dedup();
    if sorted != closure.inputs {
        messages.push("inputs 必须有序且无重复".into());
    }
    let mut schemas: BTreeSet<&str> = BTreeSet::new();
    let mut previous: Option<&str> = None;
    for entry in &closure.reachable {
        if !schemas.insert(entry.schema.as_str()) {
            messages.push(format!("reachable 重复 `{}`", entry.schema));
        }
        if let Some(last) = previous {
            if last >= entry.schema.as_str() {
                messages.push(format!("reachable 未按 schema 排序：`{last}` 在 `{}` 之前", entry.schema));
            }
        }
        previous = Some(entry.schema.as_str());
        if closure.inputs.contains(&entry.schema) {
            messages.push(format!("`{}` 同时是输入与可达结果", entry.schema));
        }
        if !entry.plan.complete {
            messages.push(format!("`{}` 的见证计划不完整", entry.schema));
        }
        if entry.plan.target_schema != entry.schema {
            messages.push(format!(
                "`{}` 的见证计划目标为 `{}`",
                entry.schema, entry.plan.target_schema
            ));
        }
        if entry.plan.roots.is_empty() {
            messages.push(format!("`{}` 的见证计划没有 root", entry.schema));
        }
        for message in plan_violations(&entry.plan) {
            messages.push(format!("`{}` 的见证计划违规：{message}", entry.schema));
        }
        for input in &entry.plan.inputs {
            if !closure.inputs.contains(&input.schema) {
                messages.push(format!(
                    "`{}` 的见证计划输入 `{}` 不在请求输入里",
                    entry.schema, input.schema
                ));
            }
        }
    }
    for schema in &closure.frontier {
        if closure.inputs.contains(schema) {
            messages.push(format!("frontier `{schema}` 已经是输入"));
        }
        if schemas.contains(schema.as_str()) {
            messages.push(format!("frontier `{schema}` 同时是可达结果"));
        }
    }
    let mut frontier = BTreeSet::new();
    for schema in &closure.frontier {
        if !frontier.insert(schema.as_str()) {
            messages.push(format!("frontier 重复 `{schema}`"));
        }
    }
    // 前沿成因必须分列且可重组：预算截断（加大预算可修）与缺生产者边（要补声明）
    // 是两种不同的修补；丢失成因会让递归排出假任务。
    let mut classified: BTreeSet<&str> = BTreeSet::new();
    for (label, list) in [
        ("budget_truncated", &closure.budget_truncated),
        ("missing_producer", &closure.missing_producer),
    ] {
        let mut seen = BTreeSet::new();
        for schema in list {
            if !seen.insert(schema.as_str()) {
                messages.push(format!("{label} 重复 `{schema}`"));
            }
            if !closure.frontier.contains(schema) {
                messages.push(format!("{label} 的 `{schema}` 不在 frontier 里"));
            }
            if !classified.insert(schema.as_str()) {
                messages.push(format!(
                    "`{schema}` 同时被归因为 budget_truncated 与 missing_producer（成因必须唯一）"
                ));
            }
        }
    }
    let frontier_set: BTreeSet<&str> = closure.frontier.iter().map(String::as_str).collect();
    if classified != frontier_set {
        messages.push(format!(
            "frontier 必须等于 budget_truncated ∪ missing_producer：{} 条前沿只分类了 {} 条",
            frontier_set.len(),
            classified.len()
        ));
    }
    if closure.truncated != !closure.frontier.is_empty() {
        messages.push(format!(
            "truncated={} 与 frontier 数量 {} 不一致",
            closure.truncated,
            closure.frontier.len()
        ));
    }
    let replay = capability_closure(&closure.request);
    if replay.inputs != closure.inputs {
        messages.push("inputs 与请求重放不一致".into());
    }
    if replay.truncated != closure.truncated {
        messages.push(format!(
            "truncated={} 与重放 {} 不一致",
            closure.truncated, replay.truncated
        ));
    }
    if replay.frontier != closure.frontier {
        messages.push("frontier 与请求重放不一致".into());
    }
    if replay.budget_truncated != closure.budget_truncated {
        messages.push("budget_truncated 与请求重放不一致".into());
    }
    if replay.missing_producer != closure.missing_producer {
        messages.push("missing_producer 与请求重放不一致".into());
    }
    if replay.evaluations != closure.evaluations {
        messages.push(format!(
            "evaluations={} 与重放 {} 不一致",
            closure.evaluations, replay.evaluations
        ));
    }
    if replay.reachable.len() != closure.reachable.len() {
        messages.push(format!(
            "reachable 数量 {} 与重放 {} 不一致",
            closure.reachable.len(),
            replay.reachable.len()
        ));
    } else {
        for (declared, computed) in closure.reachable.iter().zip(&replay.reachable) {
            if declared != computed {
                messages.push(format!("reachable `{}` 与重放不一致", declared.schema));
            }
        }
    }
    for key in ["available", "rule"] {
        if replay.meta.get(key) != closure.meta.get(key) {
            messages.push(format!("meta.{key} 与重放不一致"));
        }
    }
    messages
}

#[cfg(test)]
mod tests;
