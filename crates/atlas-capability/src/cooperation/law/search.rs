//! Request bindings and accounting that can be checked without the operation catalog.

use super::super::CooperationReport;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn check(report: &CooperationReport, errors: &mut Vec<String>) {
    let request = &report.request;
    let search = &report.search;
    errors.extend(crate::cooperation::held_inputs_violations(request));
    let targets: BTreeSet<_> = request.targets.iter().collect();
    if targets.is_empty() || targets.len() != request.targets.len()
        || targets.iter().any(|t| t.trim().is_empty())
    {
        errors.push("request.targets must contain distinct, nonempty targets".into());
    }
    for (name, value) in &request.inputs {
        if name.trim().is_empty() || value.schema.trim().is_empty() {
            errors.push(format!("invalid request input name or schema for `{name}`"));
        }
    }
    // `inputs` is the ordered, typed projection of the request, not one row per schema.
    let actual = search.inputs.iter().map(|i| (&i.name, &i.schema));
    if actual.ne(request.inputs.iter().map(|(name, value)| (name, &value.schema))) {
        errors.push("search.inputs differs from the named request input schemas".into());
    }
    let omitted: BTreeSet<_> = request.omit_operations.iter().collect();
    let excluded: BTreeSet<_> = search.excluded.iter().collect();
    if omitted.len() != request.omit_operations.len() || excluded.len() != search.excluded.len()
        || excluded.iter().any(|op| op.trim().is_empty()) || !omitted.is_subset(&excluded)
    {
        errors.push("hard exclusions must be distinct, named, and include request omissions".into());
    }
    if search.max_solves != request.max_solves || search.max_routes_per_target != request.max_routes
        || search.solves > request.max_solves
    {
        errors.push("search solve/route budgets disagree with the request".into());
    }
    if search.targets.iter().map(|t| &t.target).ne(&request.targets) {
        errors.push("search.targets does not account for exactly the requested targets in order".into());
    }

    let mut counts = BTreeMap::<&str, usize>::new();
    for route in &search.routes {
        if !targets.contains(&route.target) {
            errors.push(format!("route `{}` targets unrequested schema `{}`", route.id, route.target));
        }
        *counts.entry(&route.target).or_default() += 1;
    }
    for t in &search.targets {
        let mut held: Vec<&str> = request
            .inputs
            .iter()
            .filter(|(_, value)| value.schema == t.target)
            .map(|(name, _)| name.as_str())
            .chain(
                request
                    .held_inputs
                    .iter()
                    .filter(|(_, artifact)| artifact.schema == t.target)
                    .map(|(name, _)| name.as_str()),
            )
            .collect();
        held.sort_unstable();
        held.dedup();
        if t.already_held
            .iter()
            .map(String::as_str)
            .ne(held.iter().copied())
        {
            errors.push(format!(
                "target `{}` already_held differs from the request",
                t.target
            ));
        }
        let actual_routes = counts
            .get(t.target.as_str())
            .copied()
            .map_or(t.route_count != 0, |c| c != t.route_count);
        if actual_routes
            || t.route_count > request.max_routes
            || t.solves.checked_sub(t.route_count).map_or(true, |remaining| remaining < t.gaps.len())
        {
            errors.push(format!("target `{}` route/solve counts do not account for its routes and gaps", t.target));
        }
        if !t.already_held.is_empty() && t.route_count != 0 {
            errors.push(format!("already-held target `{}` cannot claim a producer route", t.target));
        }
        if t.already_held.len() == 1 {
            if t.solves != 0 || !t.unsearched.is_empty() {
                errors.push(format!("uniquely held target `{}` cannot claim producer search", t.target));
            }
        } else if t.route_count == 0 && t.gaps.is_empty() && t.unsearched.is_empty() {
            errors.push(format!("target `{}` has neither a route, a gap nor an unsearched branch", t.target));
        }
        if !t.unsearched.is_empty() && search.solves < request.max_solves && t.route_count < request.max_routes {
            errors.push(format!("target `{}` claims an unsearched branch before either budget was reached", t.target));
        }
    }
    let total = search.targets.iter().try_fold(0usize, |n, t| n.checked_add(t.solves));
    if total != Some(search.solves) || search.truncated != search.targets.iter().any(|t| !t.unsearched.is_empty()) {
        errors.push("search.solves/truncated differs from per-target accounting".into());
    }
    let nodes = search.routes.iter().flat_map(|r| &r.plan.nodes);
    if search.cost.route_nodes != nodes.clone().count()
        || search.cost.route_edges != nodes.map(|n| n.inputs.len()).sum::<usize>()
        || (search.solves == 0 && search.cost.operation_specs_submitted != 0)
    {
        errors.push("search cost differs from its route graphs or solve count".into());
    }
}

#[cfg(test)]
mod tests;
