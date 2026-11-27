//! Discover alternative producer DAGs against the caller's live catalog and,
//! on request, evaluate their union. A route is not an independent experiment.

use crate::{
    run_shared_plan_with_worker_bridge, shared_plan::merge_shared_plans_indexed, Catalog,
    TypedValue, WorkerBridge,
};
use atlas_capability::{
    alternatives::{enumerate_with_held, Route},
    cooperation::{
        digest, held_inputs_violations, CooperationMode, CooperationReport, CooperationRequest,
        RouteOutcome, SCHEMA_COOPERATION_REPORT, SCHEMA_COOPERATION_REQUEST,
    },
    NamedValue, PlanReceipt, SCHEMA_PLAN_RECEIPT,
};
use atlas_store::Store;
use std::collections::{BTreeMap, BTreeSet};

mod ports;
mod surface;
pub use ports::{operation_specs, shared_plan_from, validate_plan_ports};

/// Search only eligible producers. Discover never invokes one; evaluate binds
/// each route to its actual root in one invocation of the shared-plan runner.
pub fn run(catalog: &Catalog, request: &CooperationRequest) -> Result<CooperationReport, String> {
    run_with_store(catalog, request, None)
}

/// Run on the caller's immutable inputs, including model references in its store.
pub fn run_with_store(
    catalog: &Catalog,
    request: &CooperationRequest,
    store: Option<&Store>,
) -> Result<CooperationReport, String> {
    run_with_store_and_bridge(catalog, request, store, None)
}

/// Run on the caller's immutable inputs, store, and optional read-only pure worker bridge.
pub fn run_with_store_and_bridge(
    catalog: &Catalog,
    request: &CooperationRequest,
    store: Option<&Store>,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<CooperationReport, String> {
    validate_request(request)?;
    let (operations, excluded) = surface::planning_surface(catalog, &request.omit_operations)?;
    let inputs: Vec<_> = request.inputs.iter().map(|(name, value)| NamedValue {
        name: name.clone(),
        schema: value.schema.clone(),
    }).collect();
    let search = enumerate_with_held(
        &operations, &inputs, &request.held_inputs, &request.targets, &excluded,
        request.max_solves, request.max_routes,
    )?;
    for route in &search.routes {
        validate_plan_ports(std::slice::from_ref(&route.plan), catalog)?;
    }
    let (routes, execution) = if request.mode == CooperationMode::Evaluate && !search.routes.is_empty() {
        let (routes, receipt) = evaluate(catalog, &request.inputs, &search.routes, store, bridge)?;
        (routes, Some(receipt))
    } else {
        let routes = search.routes.iter().map(|route| RouteOutcome {
            route_id: route.id.clone(),
            target: route.target.clone(),
            root: None,
            status: "planned".into(),
            output: None,
        }).collect();
        (routes, None)
    };
    // Bind the full live manifest (including versions) and the actual approved
    // definitions (including step bindings and version locks), not just the
    // filtered planner projection. Neither catalog snapshot goes in the report.
    let catalog_digest = digest(&(catalog.manifest(), catalog.compositions()))?;
    let mut report = CooperationReport {
        schema: SCHEMA_COOPERATION_REPORT.into(),
        request: request.clone(),
        catalog_digest,
        search,
        routes,
        execution,
        report_digest: String::new(),
    };
    report.report_digest = digest(&report)?;
    Ok(report)
}

fn evaluate(
    catalog: &Catalog,
    inputs: &BTreeMap<String, TypedValue>,
    routes: &[Route],
    store: Option<&Store>,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<(Vec<RouteOutcome>, PlanReceipt), String> {
    let plans = routes.iter().map(|route| shared_plan_from(&route.plan, inputs))
        .collect::<Result<Vec<_>, _>>()?;
    let (shared, root_index) = merge_shared_plans_indexed(&plans)?;
    // The planner gives different DAGs different plan ids, including when
    // both targets and local ids coincide. Resolve all roots before invoking
    // any operation: neither target schema nor the order of merged roots is a key.
    let mut bindings = Vec::with_capacity(routes.len());
    for (route, plan) in routes.iter().zip(plans) {
        let [local] = plan.roots.as_slice() else {
            return Err(format!("route `{}` must have exactly one producer root", route.id));
        };
        let root = root_index.get(&(plan.id, local.clone()))
            .ok_or_else(|| format!("no merged root for route `{}` cell `{local}`", route.id))?;
        bindings.push((route, root));
    }
    let result = run_shared_plan_with_worker_bridge(
        catalog,
        store,
        &shared,
        &shared.roots,
        None,
        None,
        None,
        bridge,
    )?;
    let mut outcomes = Vec::with_capacity(bindings.len());
    for (route, root) in bindings {
        let step = result.steps.get(root)
            .ok_or_else(|| format!("no result for route `{}` at merged root `{root}`", route.id))?;
        // Project the runner's status and *whole* typed value. Ready/cached is
        // an outer transport status, not a ruling on a nested scientific result.
        outcomes.push(RouteOutcome {
            route_id: route.id.clone(),
            target: route.target.clone(),
            root: Some(root.clone()),
            status: step.status.clone(),
            output: step.output.clone(),
        });
    }
    let receipt = PlanReceipt {
        schema: SCHEMA_PLAN_RECEIPT.into(),
        plan: shared,
        result,
        conditions: BTreeMap::new(),
        execution_id: None,
        upstream: Vec::new(),
    };
    Ok((outcomes, receipt))
}

/// The exact producer IDs admitted for automatic routing before a request's removals.
pub fn eligible_operations(catalog: &Catalog) -> Result<Vec<String>, String> {
    let (operations, _) = surface::planning_surface(catalog, &[])?;
    Ok(operations.into_iter().map(|operation| operation.id).collect())
}

fn validate_request(request: &CooperationRequest) -> Result<(), String> {
    if request.schema != SCHEMA_COOPERATION_REQUEST {
        return Err(format!("expected {SCHEMA_COOPERATION_REQUEST}, got {}", request.schema));
    }
    let mut targets = BTreeSet::new();
    if request.targets.is_empty()
        || request.targets.iter().any(|s| s.trim().is_empty() || !targets.insert(s))
    {
        return Err("cooperation requires distinct, nonempty targets".into());
    }
    for (name, value) in &request.inputs {
        if name.trim().is_empty() || value.schema.trim().is_empty() {
            return Err(format!("invalid input `{name}`: expected a nonempty name and schema"));
        }
    }
    let held_errors = held_inputs_violations(request);
    if !held_errors.is_empty() {
        return Err(format!("invalid held_inputs: {}", held_errors.join("; ")));
    }
    let mut omitted = BTreeSet::new();
    if request.omit_operations.iter().any(|s| s.trim().is_empty() || !omitted.insert(s)) {
        return Err("omit_operations must contain distinct, nonempty operation ids".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
