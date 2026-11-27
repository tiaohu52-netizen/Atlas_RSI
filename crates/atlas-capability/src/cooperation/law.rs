//! Offline consistency of a cooperation report. Its digest binds the supplied
//! document; its route graphs bind outcomes to cells. Neither is a live replay.

use super::{
    digest, CooperationMode, CooperationReport, SCHEMA_COOPERATION_REPORT, SCHEMA_COOPERATION_REQUEST,
};
use crate::plan_violations;
use std::collections::{BTreeMap, BTreeSet};

mod execution;
mod graph;
mod search;
pub use graph::{route_graph_key, shared_graph_keys};

/// Check the embedded request, search witnesses and (in evaluate mode) their
/// exact projections from one shared execution. Does not invoke any operation.
pub fn structural_violations(report: &CooperationReport) -> Vec<String> {
    let mut errors = Vec::new();
    if report.schema != SCHEMA_COOPERATION_REPORT {
        errors.push(format!("expected report schema {SCHEMA_COOPERATION_REPORT}"));
    }
    if report.request.schema != SCHEMA_COOPERATION_REQUEST {
        errors.push(format!("expected request schema {SCHEMA_COOPERATION_REQUEST}"));
    }
    if report.catalog_digest.trim().is_empty() {
        errors.push("missing catalog_digest".into());
    }
    let key = {
        let mut unsigned = report.clone();
        unsigned.report_digest.clear();
        digest(&unsigned)
    };
    match key {
        Ok(key) if key == report.report_digest => {}
        Ok(_) => errors.push("report_digest differs from the digest with that field cleared".into()),
        Err(e) => errors.push(format!("cannot compute report_digest: {e}")),
    }
    search::check(report, &mut errors);

    let excluded: BTreeSet<_> = report.search.excluded.iter().collect();
    let mut candidates = BTreeMap::new();
    let mut planned_cells = BTreeSet::new();
    for route in &report.search.routes {
        let plan = &route.plan;
        if candidates.insert(&route.id, &route.target).is_some() {
            errors.push(format!("duplicate route id `{}`", route.id));
        }
        if !plan.complete || plan.target_schema != route.target || plan.id != route.id {
            errors.push(format!("route `{}` does not identify a complete plan for `{}`", route.id, route.target));
        }
        errors.extend(plan_violations(plan).into_iter().map(|e| format!("route `{}`: {e}", route.id)));
        // The generic plan law admits constant producers. A cooperation route
        // must actually consume at least one caller input, not just declare it.
        let bound: BTreeSet<_> = plan.nodes.iter().flat_map(|n| n.inputs.values())
            .filter_map(|s| s.strip_prefix("input:")).collect();
        let declared: BTreeSet<_> = plan.inputs.iter().map(|i| i.name.as_str()).collect();
        if bound.is_empty() || bound != declared {
            errors.push(format!("route `{}` does not bind its declared named inputs", route.id));
        }
        for input in &plan.inputs {
            if report.request.inputs.get(&input.name).map(|v| &v.schema) != Some(&input.schema) {
                errors.push(format!("route `{}` input `{}` differs from the request declaration", route.id, input.name));
            }
        }
        for node in &plan.nodes {
            if excluded.contains(&node.operation) {
                errors.push(format!("route `{}` uses excluded operation `{}`", route.id, node.operation));
            }
        }
        match graph::route_keys(plan) {
            Ok((root_key, cells)) => {
                if root_key != route.id {
                    errors.push(format!("route id `{}` does not identify its planned DAG", route.id));
                }
                planned_cells.extend(cells.into_values());
            }
            Err(e) => errors.push(format!("route `{}`: {e}", route.id)),
        }
    }
    let outcomes: BTreeMap<_, _> = report.routes.iter().map(|r| (&r.route_id, &r.target)).collect();
    if outcomes.len() != report.routes.len() || outcomes != candidates {
        errors.push("route outcomes must map one-to-one to search (route id, target) pairs".into());
    }
    match report.request.mode {
        CooperationMode::Discover => {
            if report.execution.is_some() || report.routes.iter().any(|r| {
                r.status != "planned" || r.root.is_some() || r.output.is_some()
            }) {
                errors.push("discover may report planned routes, not execution roots or values".into());
            }
        }
        CooperationMode::Evaluate => match (&report.execution, candidates.is_empty()) {
            (Some(receipt), false) => execution::check(report, receipt, &planned_cells, &mut errors),
            (None, true) => {}
            (None, false) => errors.push("evaluate requires a receipt for its producer routes".into()),
            (Some(_), true) => errors.push("evaluate has a receipt without a producer route".into()),
        },
    }
    errors
}

#[cfg(test)]
mod tests;
