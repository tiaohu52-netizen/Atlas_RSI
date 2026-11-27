//! A route outcome is a projection of a particular result cell, not an
//! independent observation. Compare the graph as well as the projected value.

use super::{shared_graph_keys, CooperationReport};
use crate::{receipt_violations, PlanReceipt};
use std::collections::{BTreeMap, BTreeSet};

fn has_value(status: &str) -> bool {
    matches!(status, "ready" | "cached")
}

pub(super) fn check(
    report: &CooperationReport,
    receipt: &PlanReceipt,
    planned_cells: &BTreeSet<String>,
    errors: &mut Vec<String>,
) {
    errors.extend(receipt_violations(receipt));
    let plan = &receipt.plan;
    let result = &receipt.result;
    let expected_globals: BTreeMap<_, _> = report.search.routes.iter()
        .flat_map(|route| &route.plan.inputs)
        .filter_map(|input| report.request.inputs.get_key_value(&input.name))
        .collect();
    if plan.globals.iter().ne(expected_globals) {
        errors.push("execution globals differ from the exact named inputs used by route plans".into());
    }
    // A capability route has no second executable graph for a cache derivation.
    // Such a graph could introduce operations outside the union (including omissions).
    if !plan.derivations.is_empty() || result.steps.values().any(|s| {
        s.derivation.is_some() || s.hit_kind.as_deref() == Some("derived")
    }) {
        errors.push("execution introduced a derivation outside the route DAGs".into());
    }
    let roots: BTreeSet<_> = plan.roots.iter().collect();
    let result_roots: BTreeSet<_> = result.roots.iter().collect();
    let outcome_roots: BTreeSet<_> = report.routes.iter().filter_map(|r| r.root.as_ref()).collect();
    if roots.len() != plan.roots.len() || result_roots.len() != result.roots.len()
        || roots != result_roots || roots != outcome_roots
    {
        errors.push("execution plan, result and outcomes must identify the same distinct roots".into());
    }
    let root_schemas: BTreeMap<_, _> = plan.nodes.iter().filter(|n| roots.contains(&n.id))
        .map(|n| (n.id.clone(), n.output_schema.clone())).collect();
    if root_schemas != result.root_schemas {
        errors.push("execution result.root_schemas differs from its plan roots".into());
    }
    for node in &plan.nodes {
        if node.effect != "read" {
            errors.push(format!("execution cell `{}` is not a read operation", node.id));
        }
        let Some(step) = result.steps.get(&node.id) else { continue }; // receipt law reports this
        if step.operation != node.operation {
            errors.push(format!("execution step `{}` names a different operation than its cell", node.id));
        }
        let ready = has_value(&step.status);
        if step.status.trim().is_empty() || step.output.is_some() != ready
            || step.output.as_ref().is_some_and(|v| v.schema != node.output_schema)
        {
            errors.push(format!("execution step `{}` status, typed output and cell schema disagree", node.id));
        }
        if ready && node.inputs.values().filter_map(|s| s.strip_prefix("cell:")).any(|id| {
            !result.steps.get(id).is_some_and(|dep| has_value(&dep.status))
        }) {
            errors.push(format!("execution step `{}` claims a value from a non-ready dependency", node.id));
        }
    }
    let complete = result.roots.iter().all(|id| result.steps.get(id).is_some_and(|s| has_value(&s.status)));
    if result.complete != complete {
        errors.push("execution result.complete disagrees with root step statuses".into());
    }
    // The shared runner counts successful fresh evaluations, not attempts or
    // routes. A shared ancestor is one step; a cached step is not a fresh run.
    let fresh = result.steps.values().filter(|s| s.status == "ready").count();
    let cached = result.steps.values().filter(|s| s.status == "cached").count();
    if (result.evaluations, result.cache_hits) != (fresh, cached) {
        errors.push(format!("execution counts disagree with steps: {fresh} fresh, {cached} cached"));
    }

    let keys = match shared_graph_keys(plan) {
        Ok(keys) => keys,
        Err(e) => { errors.push(format!("execution graph: {e}")); return; }
    };
    let executed_cells: BTreeSet<_> = keys.values().cloned().collect();
    if &executed_cells != planned_cells || executed_cells.len() != plan.nodes.len() {
        errors.push("execution cells are not the merged union of the route DAGs".into());
    }
    for outcome in &report.routes {
        let Some(root) = outcome.root.as_ref() else {
            errors.push(format!("evaluated route `{}` has no execution root", outcome.route_id));
            continue;
        };
        if keys.get(root) != Some(&outcome.route_id) {
            errors.push(format!("route `{}` is not the execution DAG at root `{root}`", outcome.route_id));
        }
        if let Some(step) = result.steps.get(root) {
            if outcome.status != step.status || outcome.output != step.output {
                errors.push(format!("route `{}` differs from its root step `{root}`", outcome.route_id));
            }
        } else {
            errors.push(format!("route `{}` has no result step at root `{root}`", outcome.route_id));
        }
    }
}
