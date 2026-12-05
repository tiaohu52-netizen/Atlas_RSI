//! Schema-level capability planning over declared operation ports.
//!
//! `capability route` walks a single schema chain; this planner is stricter:
//! every required input port must be bound to a caller-provided schema or to
//! one producer cell. A schema is produced at most once and shared by all
//! consumers, which removes duplicate subplans before execution.
//!
//! The planner is deterministic and declaration-only. It does not execute a
//! component, read a model, or turn a missing input into a value.

#![forbid(unsafe_code)]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Capability plan contract id.
pub const SCHEMA_CAPABILITY_PLAN: &str = "atlas.capability_plan/1";

/// One required caller-provided input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanInput {
    /// Stable input name used by plan sources (`input:<name>`).
    ///
    /// Legacy plans use the schema id as the name. Named-value plans may use
    /// any distinct name (e.g. `before`/`after`) for the same schema.
    pub name: String,
    /// Required schema.
    pub schema: String,
}

/// One caller-provided value with an explicit name (T2-13 named binding).
///
/// Two values may share a schema while staying distinct: the planner binds
/// them by port role name or by an explicit port `value` declaration, and
/// refuses to guess when neither disambiguates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NamedValue {
    /// Distinct value name; becomes the plan input name.
    pub name: String,
    /// Value schema (the type).
    pub schema: String,
}

/// One operation node in the plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanNode {
    /// Stable local node id.
    pub id: String,
    /// Catalog operation id.
    pub operation: String,
    /// Owning component.
    pub component: String,
    /// Operation role -> `input:<name>` or `cell:<id>`.
    pub inputs: BTreeMap<String, String>,
    /// Output schema.
    pub output_schema: String,
    /// Content identity for the shared-plan cache.
    pub semantic_key: String,
}

/// A deterministic multi-hop plan from caller-provided schemas to one target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityPlan {
    /// Schema id; must equal [`SCHEMA_CAPABILITY_PLAN`].
    pub schema: String,
    /// Stable plan id.
    pub id: String,
    /// Wanted output schema.
    pub target_schema: String,
    /// Caller-provided inputs.
    pub inputs: Vec<PlanInput>,
    /// Operation nodes in dependency order.
    pub nodes: Vec<PlanNode>,
    /// Target source (`cell:<id>` or `input:<name>`).
    pub roots: Vec<String>,
    /// True when every required input was resolved.
    pub complete: bool,
    /// Unresolved schemas; empty only when `complete`.
    #[serde(default)]
    pub missing: Vec<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One declared operation input port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OperationPort {
    /// Port role.
    pub role: String,
    /// Required schema.
    pub schema: String,
    /// Whether the operation can run when this port is absent.
    #[serde(default = "default_required")]
    pub required: bool,
    /// Explicit named-value binding (T2-13). When set, this port consumes the
    /// caller-provided value with exactly this name; the name must be declared
    /// with a matching schema. When absent, a unique value of the schema binds
    /// directly, and multiple values bind by `role == name` or fail as ambiguous.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

fn default_required() -> bool {
    true
}

/// One declared cross-port constraint over operation input roles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OperationConstraint {
    /// One of `at_least_one`, `at_most_one`, `exactly_one`, `all_or_none`.
    pub kind: String,
    /// Port roles participating in the constraint.
    pub ports: Vec<String>,
}

/// Whether `kind` is a supported cross-port constraint.
pub fn known_constraint_kind(kind: &str) -> bool {
    atlas_assembly_contract::port_constraint_kind_known(kind)
}

/// Evaluate one constraint over the set of bound input roles.
///
/// Delegates to the single implementation in `atlas-assembly-contract` so the
/// planner, the catalog and every CLI entry share one semantics (T2-15).
pub fn kind_holds(kind: &str, ports: &[String], bound: &BTreeSet<String>) -> bool {
    atlas_assembly_contract::port_kind_holds(kind, ports, bound)
}

/// Evaluate all constraints over the set of bound input roles.
pub fn constraints_hold(constraints: &[OperationConstraint], bound: &BTreeSet<String>) -> bool {
    let mapped: Vec<atlas_assembly_contract::PortConstraint> = constraints
        .iter()
        .map(|constraint| atlas_assembly_contract::PortConstraint {
            kind: constraint.kind.clone(),
            ports: constraint.ports.clone(),
        })
        .collect();
    atlas_assembly_contract::port_constraints_hold(&mapped, bound)
}

/// One declared operation usable by the planner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperationSpec {
    /// Operation id.
    pub id: String,
    /// Owning component.
    pub component: String,
    /// Required input ports.
    pub inputs: Vec<OperationPort>,
    /// Cross-port constraints over input roles.
    #[serde(default)]
    pub constraints: Vec<OperationConstraint>,
    /// Output schema.
    pub output_schema: String,
    /// The planner only admits read-only operations.
    pub read_only: bool,
    /// The planner only admits deterministic operations.
    pub deterministic: bool,
}

struct Planner<'a> {
    by_output: BTreeMap<&'a str, Vec<&'a OperationSpec>>,
    /// Caller-provided values: name -> schema.
    have: BTreeMap<String, String>,
    /// Schema -> declared value names (sorted), for named binding.
    names_by_schema: BTreeMap<String, Vec<String>>,
    /// Producer memo: schema -> `cell:<id>` (one producer cell per schema).
    memo: BTreeMap<String, String>,
    nodes: Vec<PlanNode>,
    inputs: BTreeMap<String, String>,
    active: BTreeSet<String>,
    missing: BTreeSet<String>,
    diagnostics: BTreeMap<String, BTreeSet<String>>,
    preferred: BTreeSet<String>,
    used_preferences: BTreeSet<String>,
    counter: usize,
}

impl<'a> Planner<'a> {
    fn new(operations: &'a [OperationSpec], have: &[NamedValue], preferred: &[&str]) -> Self {
        let preferred_set: BTreeSet<String> =
            preferred.iter().map(|id| id.to_string()).collect();
        let mut by_output: BTreeMap<&str, Vec<&OperationSpec>> = BTreeMap::new();
        for operation in operations {
            if !operation.read_only || !operation.deterministic {
                continue;
            }
            by_output
                .entry(operation.output_schema.as_str())
                .or_default()
                .push(operation);
        }
        for candidates in by_output.values_mut() {
            candidates.sort_by(|left, right| {
                let left_preferred = preferred_set.contains(&left.id);
                let right_preferred = preferred_set.contains(&right.id);
                right_preferred
                    .cmp(&left_preferred)
                    .then_with(|| left.inputs.len().cmp(&right.inputs.len()))
                    .then_with(|| left.id.cmp(&right.id))
            });
        }
        let mut have_map = BTreeMap::new();
        let mut names_by_schema: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for value in have {
            if value.name.trim().is_empty() || value.schema.trim().is_empty() {
                continue;
            }
            have_map.insert(value.name.clone(), value.schema.clone());
            names_by_schema
                .entry(value.schema.clone())
                .or_default()
                .push(value.name.clone());
        }
        for names in names_by_schema.values_mut() {
            names.sort();
            names.dedup();
        }
        Self {
            by_output,
            have: have_map,
            names_by_schema,
            memo: BTreeMap::new(),
            nodes: Vec::new(),
            inputs: BTreeMap::new(),
            active: BTreeSet::new(),
            missing: BTreeSet::new(),
            diagnostics: BTreeMap::new(),
            preferred: preferred_set,
            used_preferences: BTreeSet::new(),
            counter: 0,
        }
    }

    fn note(&mut self, schema: &str, reason: String) {
        self.diagnostics
            .entry(schema.to_string())
            .or_default()
            .insert(reason);
    }

    /// Bind one caller-provided value for a port. Returns `input:<name>`.
    ///
    /// Resolution order: explicit port `value` declaration; unique value of
    /// the schema; `role == name` match among several values. Anything else
    /// is a named ambiguity, never a silent pick.
    fn resolve_input(
        &mut self,
        schema: &str,
        role: &str,
        explicit: Option<&str>,
        record_missing: bool,
    ) -> Option<String> {
        if let Some(name) = explicit {
            match self.have.get(name) {
                Some(bound_schema) if bound_schema == schema => {
                    self.inputs.insert(name.to_string(), schema.to_string());
                    return Some(format!("input:{name}"));
                }
                Some(bound_schema) => {
                    if record_missing {
                        self.note(
                            schema,
                            format!(
                                "port `{role}` declares value `{name}` with schema `{bound_schema}`, not `{schema}`"
                            ),
                        );
                        self.missing.insert(schema.to_string());
                    }
                    return None;
                }
                None => {
                    if record_missing {
                        self.note(
                            schema,
                            format!("port `{role}` declares undeclared value `{name}`"),
                        );
                        self.missing.insert(schema.to_string());
                    }
                    return None;
                }
            }
        }
        let names = self.names_by_schema.get(schema).cloned().unwrap_or_default();
        match names.len() {
            0 => None,
            1 => {
                let name = &names[0];
                self.inputs.insert(name.clone(), schema.to_string());
                Some(format!("input:{name}"))
            }
            _ => {
                if names.iter().any(|name| name == role) {
                    self.inputs.insert(role.to_string(), schema.to_string());
                    return Some(format!("input:{role}"));
                }
                if record_missing {
                    self.note(
                        schema,
                        format!(
                            "port `{role}` is ambiguous: {} named values of this schema ({}) and none matches the role; declare port value or name a value after the role",
                            names.len(),
                            names.join(", ")
                        ),
                    );
                    self.missing.insert(schema.to_string());
                }
                None
            }
        }
    }

    fn resolve(
        &mut self,
        schema: &str,
        role: &str,
        explicit: Option<&str>,
        record_missing: bool,
    ) -> Option<String> {
        // Caller-provided values first (named binding), then producer cells.
        if let Some(source) = self.resolve_input(schema, role, explicit, record_missing) {
            return Some(source);
        }
        // An explicit value declaration or a named ambiguity must not fall
        // through to a producer: the caller asked for a specific value.
        if explicit.is_some() {
            return None;
        }
        if self
            .names_by_schema
            .get(schema)
            .map(|names| names.len() > 1)
            .unwrap_or(false)
        {
            return None;
        }
        if let Some(source) = self.memo.get(schema) {
            return Some(source.clone());
        }
        if self.active.contains(schema) {
            return None;
        }
        let candidates = self.by_output.get(schema).cloned().unwrap_or_default();
        if candidates.is_empty() {
            if record_missing {
                self.missing.insert(schema.to_string());
            }
            return None;
        }
        self.active.insert(schema.to_string());
        for operation in candidates {
            let mut bindings = BTreeMap::new();
            let mut complete = true;
            for port in &operation.inputs {
                match self.resolve(
                    &port.schema,
                    &port.role,
                    port.value.as_deref(),
                    record_missing && port.required,
                ) {
                    Some(source) => {
                        bindings.insert(port.role.clone(), source);
                    }
                    None => {
                        if port.required {
                            if record_missing {
                                self.note(
                                    schema,
                                    format!(
                                        "producer `{}` missing required port `{}: {}`",
                                        operation.id, port.role, port.schema
                                    ),
                                );
                            }
                            complete = false;
                            break;
                        }
                    }
                }
            }
            if !complete {
                continue;
            }
            let bound_roles: BTreeSet<String> = bindings.keys().cloned().collect();
            if !constraints_hold(&operation.constraints, &bound_roles) {
                if record_missing {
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
                    self.note(
                        schema,
                        format!("producer `{}` blocked by constraint {}", operation.id, detail),
                    );
                }
                continue;
            }
            if self.preferred.contains(&operation.id) {
                self.used_preferences.insert(operation.id.clone());
            }
            self.counter += 1;
            let id = format!("n{}", self.counter);
            let signature = bindings
                .iter()
                .map(|(role, source)| format!("{role}={source}"))
                .collect::<Vec<_>>()
                .join("&");
            let node = PlanNode {
                id: id.clone(),
                operation: operation.id.clone(),
                component: operation.component.clone(),
                inputs: bindings,
                output_schema: schema.to_string(),
                semantic_key: format!("capability:{}:{}", operation.id, signature),
            };
            self.nodes.push(node);
            self.active.remove(schema);
            self.memo
                .insert(schema.to_string(), format!("cell:{id}"));
            return Some(format!("cell:{id}"));
        }
        self.active.remove(schema);
        if record_missing {
            self.missing.insert(schema.to_string());
        }
        None
    }
}

/// Build a deterministic plan from caller-provided schemas to `target`.
///
/// Every schema is produced at most once; a producer shared by multiple
/// consumers becomes one `cell:<id>` source. Cycles are rejected by the
/// active-schema stack, and unresolved inputs are reported in `missing`.
pub fn plan(operations: &[OperationSpec], have: &[&str], target: &str) -> CapabilityPlan {
    plan_with_preferences(operations, have, target, &[])
}

/// Build a plan with explicit producer preferences.
///
/// A named operation moves ahead of other candidates for its output schema.
/// Preferences only reorder existing candidates; they never introduce an
/// operation, and `meta.preference_used` records which ones actually ran.
pub fn plan_with_preferences(
    operations: &[OperationSpec],
    have: &[&str],
    target: &str,
    preferred: &[&str],
) -> CapabilityPlan {
    let named: Vec<NamedValue> = have
        .iter()
        .map(|schema| NamedValue {
            name: (*schema).to_string(),
            schema: (*schema).to_string(),
        })
        .collect();
    plan_named(operations, &named, target, preferred)
}

/// Build a plan from explicitly named caller-provided values (T2-13).
///
/// Two values may share one schema (`before`/`after`, model A/B). A port binds
/// a unique value of its schema directly; with several values it binds by
/// `role == name` or by its explicit `value` declaration, and otherwise the
/// candidate fails with a named ambiguity diagnostic. Legacy schema-only
/// requests keep their exact behavior because name == schema there.
pub fn plan_named(
    operations: &[OperationSpec],
    have: &[NamedValue],
    target: &str,
    preferred: &[&str],
) -> CapabilityPlan {
    let mut planner = Planner::new(operations, have, preferred);
    let root = planner.resolve(target, "", None, true);
    // A failed producer candidate may have created partial nodes. Keep only
    // nodes reachable from the chosen root so the plan has no orphan work.
    let mut reachable = BTreeSet::new();
    let mut stack: Vec<String> = root
        .iter()
        .filter_map(|source| source.strip_prefix("cell:").map(str::to_string))
        .collect();
    while let Some(id) = stack.pop() {
        if !reachable.insert(id.clone()) {
            continue;
        }
        if let Some(node) = planner.nodes.iter().find(|node| node.id == id) {
            for source in node.inputs.values() {
                if let Some(dep) = source.strip_prefix("cell:") {
                    stack.push(dep.to_string());
                }
            }
        }
    }
    planner.nodes.retain(|node| reachable.contains(&node.id));
    let used_inputs: BTreeSet<String> = planner
        .nodes
        .iter()
        .flat_map(|node| node.inputs.values())
        .filter_map(|source| source.strip_prefix("input:").map(str::to_string))
        .collect();
    let root_input = root
        .as_deref()
        .and_then(|source| source.strip_prefix("input:"));
    planner.inputs.retain(|name, _| {
        used_inputs.contains(name) || root_input == Some(name.as_str())
    });
    let mut inputs: Vec<PlanInput> = planner
        .inputs
        .iter()
        .map(|(name, schema)| PlanInput {
            name: name.clone(),
            schema: schema.clone(),
        })
        .collect();
    inputs.sort_by(|left, right| left.name.cmp(&right.name));
    let complete = root.is_some();
    let missing: Vec<String> = if complete {
        Vec::new()
    } else {
        planner.missing.into_iter().collect()
    };
    let mut meta = Map::new();
    meta.insert("selection".into(), Value::from(
        "producer order: preferred operations first, then fewer input ports, then operation id; one cell per schema; named values bind by unique schema, role match, or explicit port value",
    ));
    meta.insert("nodes".into(), Value::from(planner.nodes.len() as u64));
    if !preferred.is_empty() {
        meta.insert(
            "preferred_operations".into(),
            Value::from(preferred.iter().map(|id| id.to_string()).collect::<Vec<_>>()),
        );
        meta.insert(
            "preference_used".into(),
            Value::from(planner.used_preferences.iter().cloned().collect::<Vec<_>>()),
        );
    }
    if !complete && !planner.diagnostics.is_empty() {
        let mut diagnostics = Map::new();
        for (schema, reasons) in &planner.diagnostics {
            diagnostics.insert(
                schema.clone(),
                Value::from(reasons.iter().cloned().collect::<Vec<_>>()),
            );
        }
        meta.insert("diagnostics".into(), Value::Object(diagnostics));
    }
    CapabilityPlan {
        schema: SCHEMA_CAPABILITY_PLAN.into(),
        id: format!("capability-plan-{}", sanitize(target)),
        target_schema: target.to_string(),
        inputs,
        nodes: planner.nodes,
        roots: root.into_iter().collect(),
        complete,
        missing,
        meta,
    }
}

/// Structural validation for a capability plan.
///
/// This is the plan-level law: every source must be declared or produced by an
/// earlier node, roots must resolve, and an incomplete plan must say what is
/// missing. The runner rejects a plan that fails these checks instead of
/// silently skipping a bad edge.
pub fn plan_violations(plan: &CapabilityPlan) -> Vec<String> {
    let mut errors = Vec::new();
    if plan.schema != SCHEMA_CAPABILITY_PLAN {
        errors.push(format!(
            "schema must be {SCHEMA_CAPABILITY_PLAN}, got {}",
            plan.schema
        ));
    }
    if plan.id.trim().is_empty() || plan.target_schema.trim().is_empty() {
        errors.push("plan id / target_schema cannot be empty".into());
    }
    if plan.complete && !plan.missing.is_empty() {
        errors.push("complete plan must not list missing schemas".into());
    }
    if plan.complete && plan.roots.is_empty() {
        errors.push("plan must declare at least one root".into());
    }
    if !plan.complete && plan.missing.is_empty() {
        errors.push("incomplete plan must list at least one missing schema".into());
    }
    let mut input_names = BTreeSet::new();
    for input in &plan.inputs {
        if input.name.trim().is_empty() || input.schema.trim().is_empty() {
            errors.push("plan input name / schema cannot be empty".into());
        } else if !input_names.insert(input.name.as_str()) {
            errors.push(format!("plan input `{}` is declared twice", input.name));
        }
    }
    let mut node_ids = BTreeSet::new();
    let mut earlier = BTreeSet::new();
    for node in &plan.nodes {
        if !node_ids.insert(node.id.as_str()) {
            errors.push(format!("node id `{}` is declared twice", node.id));
        }
        if node.operation.trim().is_empty() || node.output_schema.trim().is_empty() {
            errors.push(format!("node `{}` has an empty operation/output schema", node.id));
        }
        for (role, source) in &node.inputs {
            if role.trim().is_empty() {
                errors.push(format!("node `{}` has an empty input role", node.id));
            }
            if let Some(name) = source.strip_prefix("input:") {
                if !input_names.contains(name) {
                    errors.push(format!(
                        "node `{}` input `{role}` references unknown input `{name}`",
                        node.id
                    ));
                }
            } else if let Some(id) = source.strip_prefix("cell:") {
                if !earlier.contains(id) {
                    errors.push(format!(
                        "node `{}` input `{role}` references node `{id}` that is not earlier",
                        node.id
                    ));
                }
            } else {
                errors.push(format!(
                    "node `{}` input `{role}` source `{source}` must start with input:/cell:",
                    node.id
                ));
            }
        }
        earlier.insert(node.id.as_str());
    }
    for root in &plan.roots {
        if let Some(id) = root.strip_prefix("cell:") {
            if !node_ids.contains(id) {
                errors.push(format!("root `{root}` references an unknown node"));
            }
        } else if let Some(name) = root.strip_prefix("input:") {
            if !input_names.contains(name) {
                errors.push(format!("root `{root}` references an unknown input"));
            }
        } else {
            errors.push(format!("root `{root}` must start with cell:/input:"));
        }
    }
    if plan.complete && !plan.roots.is_empty() {
        let input_schemas: BTreeMap<&str, &str> = plan
            .inputs
            .iter()
            .map(|input| (input.name.as_str(), input.schema.as_str()))
            .collect();
        let nodes: BTreeMap<&str, &PlanNode> = plan
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        let mut target_outputs = BTreeSet::new();
        for root in &plan.roots {
            if let Some(id) = root.strip_prefix("cell:") {
                if let Some(node) = nodes.get(id) {
                    target_outputs.insert(node.output_schema.as_str());
                }
            } else if let Some(name) = root.strip_prefix("input:") {
                if let Some(schema) = input_schemas.get(name) {
                    target_outputs.insert(*schema);
                }
            }
        }
        if !target_outputs.contains(plan.target_schema.as_str()) {
            errors.push(format!(
                "no root produces target_schema `{}`",
                plan.target_schema
            ));
        }
        let mut reachable = BTreeSet::new();
        let mut stack: Vec<&str> = plan
            .roots
            .iter()
            .filter_map(|root| root.strip_prefix("cell:"))
            .collect();
        while let Some(id) = stack.pop() {
            if !reachable.insert(id) {
                continue;
            }
            if let Some(node) = nodes.get(id) {
                for source in node.inputs.values() {
                    if let Some(dep) = source.strip_prefix("cell:") {
                        stack.push(dep);
                    }
                }
            }
        }
        for node in &plan.nodes {
            if !reachable.contains(node.id.as_str()) {
                errors.push(format!(
                    "node `{}` is not reachable from any root",
                    node.id
                ));
            }
        }
    }
    errors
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
