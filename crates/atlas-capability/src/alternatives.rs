//! Bounded, fair search for structurally distinct plans to requested targets.
//!
//! Each solve delegates producer selection and named-input binding to
//! [`crate::plan::plan_named`]. Alternative branches are created by adding one
//! operation from a selected DAG to that target's cumulative exclusion set.
//! `max_solves` bounds the whole request; `max_routes` bounds each target.

use crate::artifacts::ArtifactRef;
use crate::cooperation::route_graph_key;
use crate::plan::{plan_named, plan_violations, CapabilityPlan, NamedValue, OperationSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// One structurally distinct route to a target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Route {
    /// Stable identity of the rooted operation graph and named input schemas.
    pub id: String,
    /// Requested target schema; distinct target schemas remain distinct routes.
    pub target: String,
    /// Executable declaration-only plan for this route.
    pub plan: CapabilityPlan,
}

/// Classification of a target branch that did not produce a route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    /// No complete plan could be built under this branch's exclusions.
    IncompletePlan,
    /// The complete plan's root dependency graph consumed no caller-provided values.
    UngroundedRoot,
    /// The planner returned a complete plan that failed structural validation.
    InvalidPlan,
}

/// Diagnostic evidence for one attempted target branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchGap {
    /// Why the branch did not yield a new route.
    pub kind: GapKind,
    /// Additional operation exclusions active for this solve, excluding hard exclusions.
    pub additional_exclusions: Vec<String>,
    /// Unresolved schemas reported by `plan_named`.
    pub missing: Vec<String>,
    /// Planner or structural reasons, grouped by schema where available.
    pub diagnostics: BTreeMap<String, Vec<String>>,
}

/// Search state and diagnostics for one distinct requested target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetSearch {
    /// Requested target schema.
    pub target: String,
    /// `plan_named` calls spent on this target.
    pub solves: usize,
    /// Number of unique routes retained for this target.
    pub route_count: usize,
    /// Names of caller-held values already having this target schema. Such a target
    /// is reported as already held and is not presented as a new collaboration route.
    pub already_held: Vec<String>,
    /// Failed or ungrounded branch diagnostics.
    pub gaps: Vec<SearchGap>,
    /// FIFO branch exclusions left unsearched because of a route or solve budget.
    pub unsearched: Vec<Vec<String>>,
}

/// Declaration-only effort accumulated by the search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchCost {
    /// Operation declarations passed to `plan_named` across all solve calls.
    pub operation_specs_submitted: usize,
    /// Nodes in retained, structurally unique route plans.
    pub route_nodes: usize,
    /// Bound input-port edges in retained, structurally unique route plans.
    pub route_edges: usize,
}

/// Multi-target alternative search result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AlternativeSearch {
    /// Routes interleaved in fair target-search order.
    pub routes: Vec<Route>,
    /// Total `plan_named` calls across every target.
    pub solves: usize,
    /// True iff at least one target has an unsearched FIFO branch.
    pub truncated: bool,
    /// Caller-provided values, canonically ordered by name then schema.
    pub inputs: Vec<NamedValue>,
    /// Immutable caller-supplied hard exclusions, sorted and deduplicated.
    pub excluded: Vec<String>,
    /// Per-target outcomes in first-requested order.
    pub targets: Vec<TargetSearch>,
    /// Request-wide upper bound on `plan_named` calls.
    pub max_solves: usize,
    /// Per-target upper bound on unique routes.
    pub max_routes_per_target: usize,
    /// Declaration-only search effort; not model execution cost.
    pub cost: SearchCost,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Branch {
    exclusions: Vec<String>,
}

struct TargetLane {
    report: TargetSearch,
    queue: VecDeque<Branch>,
    seen_exclusions: BTreeSet<Vec<String>>,
    seen_routes: BTreeSet<String>,
}

/// Enumerate distinct target plans using fair round-robin `plan_named` solves.
///
/// `max_solves` is shared by the whole call; `max_routes` applies separately to
/// every distinct target. Hard exclusions are immutable: exploratory branches
/// add operation ids to them and never remove or replace them. A zero budget
/// means no solves/routes, not an implicit unlimited search. The caller must
/// validate exclusion ids against its complete catalog; because `ops` may already
/// be availability-filtered, exclusions absent from this slice are preserved.
/// Empty or duplicate named-input identities are errors; planner ambiguity stays
/// in per-target diagnostics.
///
/// Unavailable-operation filtering is the caller's responsibility. The root DAG
/// as a whole must consume at least one caller-provided value. A zero-input-only
/// DAG is a branch diagnostic, not a collaboration route. Even an empty queue
/// does not establish that all possible DAGs or bindings have been enumerated.
pub fn enumerate(
    ops: &[OperationSpec],
    inputs: &[NamedValue],
    targets: &[String],
    excluded: &[String],
    max_solves: usize,
    max_routes: usize,
) -> Result<AlternativeSearch, String> {
    enumerate_with_held(
        ops,
        inputs,
        &BTreeMap::new(),
        targets,
        excluded,
        max_solves,
        max_routes,
    )
}

/// 在 [`enumerate`] 基础上把 `held_inputs` 中 `schema` 等于目标 schema 的引用名
/// 一并计入 `already_held`（名字用 `held_inputs` 的键）。
///
/// 已持有目标不再作为新协作路线呈现：单个已持有输入即跳过规划；多个同 schema
/// 输入仍保留 `plan_named` 的歧义诊断。含 held 来源的目标与 inline 来源一样，
/// 受「已持有目标不得认领生产者路线」的既有法则约束。
pub fn enumerate_with_held(
    ops: &[OperationSpec],
    inputs: &[NamedValue],
    held_inputs: &BTreeMap<String, ArtifactRef>,
    targets: &[String],
    excluded: &[String],
    max_solves: usize,
    max_routes: usize,
) -> Result<AlternativeSearch, String> {
    validate_inputs(inputs)?;
    if excluded.iter().any(|id| id.trim().is_empty()) {
        return Err("hard-excluded operation ids cannot be empty".into());
    }

    // `ops` is already caller-filtered, so an exclusion may refer to a
    // registered operation omitted from this slice. Preserve it as a hard
    // exclusion instead of treating it as invalid or dropping it.
    let hard_exclusions: Vec<String> = excluded
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut target_schemas = Vec::new();
    let mut seen_targets = BTreeSet::new();
    for target in targets {
        if target.trim().is_empty() {
            return Err("target schemas cannot be empty".into());
        }
        if seen_targets.insert(target.clone()) {
            target_schemas.push(target.clone());
        }
    }

    let mut sorted_inputs = inputs.to_vec();
    sorted_inputs.sort_by(|left, right| {
        left.name
            .cmp(&right.name)
            .then_with(|| left.schema.cmp(&right.schema))
    });

    let mut lanes = Vec::with_capacity(target_schemas.len());
    for target in target_schemas {
        let mut already_held: Vec<String> = sorted_inputs
            .iter()
            .filter(|input| input.schema == target)
            .map(|input| input.name.clone())
            .chain(
                held_inputs
                    .iter()
                    .filter(|(_, artifact)| artifact.schema == target)
                    .map(|(name, _)| name.clone()),
            )
            .collect();
        already_held.sort();
        already_held.dedup();
        let mut queue = VecDeque::new();
        let mut seen_exclusions = BTreeSet::new();
        // A unique input root is known without a solve. Multiple names of the
        // target schema are held, but ambiguous: retain plan_named's diagnostic.
        if already_held.len() != 1 {
            let initial = Vec::new();
            seen_exclusions.insert(initial.clone());
            queue.push_back(Branch {
                exclusions: initial,
            });
        }
        lanes.push(TargetLane {
            report: TargetSearch {
                target,
                solves: 0,
                route_count: 0,
                already_held,
                gaps: Vec::new(),
                unsearched: Vec::new(),
            },
            queue,
            seen_exclusions,
            seen_routes: BTreeSet::new(),
        });
    }

    let mut routes = Vec::new();
    let mut solves = 0usize;
    let mut operation_specs_submitted = 0usize;
    let mut cursor = 0usize;

    while solves < max_solves && !lanes.is_empty() {
        let next_lane = (0..lanes.len())
            .map(|offset| (cursor + offset) % lanes.len())
            .find(|index| {
                lanes[*index].report.route_count < max_routes && !lanes[*index].queue.is_empty()
            });
        let Some(lane_index) = next_lane else {
            break;
        };
        cursor = (lane_index + 1) % lanes.len();
        let branch = lanes[lane_index]
            .queue
            .pop_front()
            .expect("selected lane has a branch");
        let target = lanes[lane_index].report.target.clone();
        let active_exclusions: BTreeSet<&str> = hard_exclusions
            .iter()
            .chain(branch.exclusions.iter())
            .map(String::as_str)
            .collect();
        let candidate_ops: Vec<OperationSpec> = ops
            .iter()
            .filter(|operation| !active_exclusions.contains(operation.id.as_str()))
            .cloned()
            .collect();

        operation_specs_submitted = operation_specs_submitted.saturating_add(candidate_ops.len());
        solves += 1;
        lanes[lane_index].report.solves += 1;
        let mut plan = plan_named(&candidate_ops, &sorted_inputs, &target, &[]);

        if !plan.complete {
            lanes[lane_index].report.gaps.push(SearchGap {
                kind: GapKind::IncompletePlan,
                additional_exclusions: branch.exclusions,
                missing: plan.missing,
                diagnostics: planner_diagnostics(plan.meta.get("diagnostics")),
            });
            continue;
        }

        // plan_named has already pruned every orphan left by failed candidates.
        // Expand even a duplicate or inputless DAG: a different cumulative ban
        // can expose another grounded producer upstream of the same terminal.
        let lane = &mut lanes[lane_index];
        enqueue_path_exclusions(lane, &branch.exclusions, &hard_exclusions, &plan);
        let errors = plan_violations(&plan);
        let identity = if !errors.is_empty() {
            Err((GapKind::InvalidPlan, errors))
        } else if plan.inputs.is_empty() {
            let reason = format!(
                "producer DAG {:?} consumes no caller-provided named input",
                plan.nodes
                    .iter()
                    .map(|n| n.operation.as_str())
                    .collect::<Vec<_>>()
            );
            Err((GapKind::UngroundedRoot, vec![reason]))
        } else {
            route_graph_key(&plan).map_err(|reason| (GapKind::InvalidPlan, vec![reason]))
        };
        match identity {
            Ok(id) if lane.seen_routes.insert(id.clone()) => {
                plan.id = id.clone();
                lane.report.route_count += 1;
                routes.push(Route { id, target, plan });
            }
            Ok(_) => {} // Same DAG, not an additional witness.
            Err((kind, reasons)) => lane.report.gaps.push(SearchGap {
                kind,
                additional_exclusions: branch.exclusions,
                missing: plan.missing,
                diagnostics: BTreeMap::from([(target, reasons)]),
            }),
        }
    }

    for lane in &mut lanes {
        lane.report.unsearched = lane
            .queue
            .iter()
            .map(|branch| branch.exclusions.clone())
            .collect();
    }
    let route_nodes = routes.iter().map(|route| route.plan.nodes.len()).sum();
    let route_edges = routes
        .iter()
        .flat_map(|route| &route.plan.nodes)
        .map(|node| node.inputs.len())
        .sum();
    let truncated = lanes.iter().any(|lane| !lane.report.unsearched.is_empty());

    Ok(AlternativeSearch {
        routes,
        solves,
        truncated,
        inputs: sorted_inputs,
        excluded: hard_exclusions,
        targets: lanes.into_iter().map(|lane| lane.report).collect(),
        max_solves,
        max_routes_per_target: max_routes,
        cost: SearchCost {
            operation_specs_submitted,
            route_nodes,
            route_edges,
        },
    })
}

fn validate_inputs(inputs: &[NamedValue]) -> Result<(), String> {
    let mut names = BTreeSet::new();
    for input in inputs {
        if input.name.trim().is_empty() || input.schema.trim().is_empty() {
            return Err("named inputs require non-empty names and schemas".into());
        }
        if !names.insert(input.name.as_str()) {
            return Err(format!("duplicate named input `{}`", input.name));
        }
    }
    Ok(())
}

fn planner_diagnostics(value: Option<&Value>) -> BTreeMap<String, Vec<String>> {
    let Some(Value::Object(by_schema)) = value else {
        return BTreeMap::new();
    };
    by_schema
        .iter()
        .map(|(schema, reasons)| {
            let reasons = reasons
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            (schema.clone(), reasons)
        })
        .collect()
}

fn enqueue_path_exclusions(
    lane: &mut TargetLane,
    current: &[String],
    hard: &[String],
    plan: &CapabilityPlan,
) {
    let current_set: BTreeSet<&str> = current.iter().map(String::as_str).collect();
    let hard_set: BTreeSet<&str> = hard.iter().map(String::as_str).collect();
    // Dependency order probes a different upstream computation before banning
    // its common terminal. Exclusion-set identity itself remains order-free.
    for node in &plan.nodes {
        let operation = node.operation.as_str();
        if current_set.contains(operation) || hard_set.contains(operation) {
            continue;
        }
        let mut next: Vec<String> = current.to_vec();
        next.push(operation.to_string());
        next.sort();
        next.dedup();
        if lane.seen_exclusions.insert(next.clone()) {
            lane.queue.push_back(Branch { exclusions: next });
        }
    }
}

#[cfg(test)]
mod tests;
