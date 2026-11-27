//! Validate the special-purpose routing projection *after* the capability owner has checked
//! the report/plan/merged-root incidence. Never call the specimen's measuring functions here.

use atlas_capability::cooperation::{structural_violations, CooperationReport, TypedValue};
use serde_json::Value;
use std::collections::BTreeMap;

use super::super::routing::{routing_factors, SCHEMA_ROUTING_FACTORS};
use super::{
    request_for, CooperativeCaseRecord, CooperativeConfig, CooperativeRouteRecord, RoutingCase,
    REROUTE_TARGET, SCHEMA_ROUTING_CASE, SCHEMA_ROUTING_REROUTE_FORECAST,
};

// This boundary is local to the controlled forecast/observation experiment, not the planner.
const EXPERT_GAP: &str = "atlas.routing_expert_gap/1";

fn scalar<'a>(
    typed: &'a TypedValue,
    subject: &str,
    schema: &str,
    quantity: &str,
) -> Result<(&'a str, f64), String> {
    let v = &typed.value;
    if typed.schema != schema
        || v["schema"].as_str() != Some(schema)
        || v["subject"].as_str() != Some(subject)
        || v["quantity"].as_str() != Some(quantity)
        || v["unit"].as_str() != Some("scalar")
        || v["rank"].as_u64() != Some(0)
        || !matches!(v["axes"].as_array(), Some(a) if a.is_empty())
        || !matches!(v["shape"].as_array(), Some(s) if s.is_empty())
        // This experiment declares no coordinates beyond the physical subject.
        || v.get("context").is_some_and(|c| !matches!(c.as_object(), Some(m) if m.is_empty()))
    {
        return Err(format!(
            "wrong forecast identity/shape: expected {subject} / {schema} / {quantity} / scalar"
        ));
    }
    let estimator = v["estimator"]
        .as_str()
        .filter(|name| !name.trim().is_empty())
        .ok_or("missing forecast estimator")?;
    let number = v["value"]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("forecast is not one finite scalar")?;
    Ok((estimator, number))
}

pub(super) fn project(
    id: &str,
    case: &RoutingCase,
    config: &CooperativeConfig,
    report: &CooperationReport,
) -> Result<CooperativeCaseRecord, String> {
    // Exact equality, including the raw payload, versions, tolerance, budgets and omissions.
    // Deserializing only the known fields would silently admit a second label/observation port.
    let expected = request_for(case, config)?;
    // Value equality alone does not distinguish +0.0 and -0.0. The physical condition
    // identity binds the serialized f64s, so the receipt globals must do so as well.
    let inputs_digest = super::digest(&expected.inputs)?;
    if report.request != expected || super::digest(&report.request.inputs)? != inputs_digest {
        return Err(
            "cooperation request differs from this case's exact public input/target projection"
                .into(),
        );
    }
    let errors = structural_violations(report);
    if !errors.is_empty() {
        return Err(format!("invalid cooperation report: {}", errors.join("; ")));
    }
    // The common law already checked acyclicity, root reachability, typed sources, uniqueness,
    // route_id = rooted graph key, and equality of each projected outcome and exact result cell.
    for route in &report.search.routes {
        if route.target != SCHEMA_ROUTING_REROUTE_FORECAST
            || !matches!(route.plan.inputs.as_slice(), [i] if i.name == "case" && i.schema == SCHEMA_ROUTING_CASE)
            || route.plan.nodes.iter().any(|n| {
                n.inputs.is_empty()
                    || !matches!(
                        n.output_schema.as_str(),
                        SCHEMA_ROUTING_FACTORS | EXPERT_GAP | SCHEMA_ROUTING_REROUTE_FORECAST
                    )
            })
        {
            return Err(format!("route `{}` leaves the public routing forecast surface (observations, ungrounded sources or other intermediates are not forecast inputs)", route.id));
        }
    }
    let subject = case.condition_digest()?;
    let mut routes = Vec::new();
    let execution_receipt_digest = if let Some(receipt) = &report.execution {
        if super::digest(&receipt.plan.globals)? != inputs_digest
            || receipt.result.source_session.is_some()
            || receipt
                .result
                .input_sources
                .iter()
                .any(|(k, v)| k != "case" || v != "explicit")
        {
            return Err("receipt must use only this case's literal public global, not a session, derivation or alternate source".into());
        }
        let mut factors: Option<Value> = None;
        let mut forecasts = BTreeMap::new();
        for (cell, step) in &receipt.result.steps {
            let Some(value) = &step.output else {
                continue;
            };
            match value.schema.as_str() {
                SCHEMA_ROUTING_FACTORS => {
                    if factors.is_none() {
                        factors = Some(
                            serde_json::to_value(routing_factors(case)?)
                                .map_err(|e| e.to_string())?,
                        );
                    }
                    if factors.as_ref() != Some(&value.value) {
                        return Err(format!(
                            "cell `{cell}` factors differ from this public case"
                        ));
                    }
                }
                EXPERT_GAP => {
                    scalar(value, &subject, EXPERT_GAP, "expert_weight_gap")
                        .map_err(|e| format!("cell `{cell}`: {e}"))?;
                }
                SCHEMA_ROUTING_REROUTE_FORECAST => {
                    let parsed = scalar(
                        value,
                        &subject,
                        SCHEMA_ROUTING_REROUTE_FORECAST,
                        REROUTE_TARGET,
                    )
                    .map_err(|e| format!("cell `{cell}`: {e}"))?;
                    forecasts.insert(cell.as_str(), parsed);
                }
                _ => return Err(format!("cell `{cell}` published a non-forecast schema")),
            }
        }
        for outcome in &report.routes {
            let root = outcome
                .root
                .as_ref()
                .ok_or("evaluated route has no receipt root")?;
            let step = receipt
                .result
                .steps
                .get(root)
                .ok_or_else(|| format!("no result step for root `{root}`"))?;
            let (estimator, prediction, gap) = if step.output.is_some() {
                let &(estimator, number) = forecasts.get(root.as_str()).ok_or_else(|| {
                    format!(
                        "route `{}` root `{root}` has no identity-matched forecast",
                        outcome.route_id
                    )
                })?;
                (Some(estimator.into()), Some(number), None)
            } else {
                (
                    None,
                    None,
                    Some(step.reason.clone().unwrap_or_else(|| {
                        format!("root `{root}`: {} without a value", step.status)
                    })),
                )
            };
            routes.push(CooperativeRouteRecord {
                route_id: outcome.route_id.clone(),
                operation: step.operation.clone(),
                root: root.clone(),
                status: step.status.clone(),
                estimator,
                prediction,
                gap,
            });
        }
        Some(atlas_capability::receipt_digest(receipt).map_err(|e| e.reason().to_string())?)
    } else {
        None
    };
    let menu_gap = if routes.is_empty() {
        Some("no producer route within this catalog and search budget".into())
    } else if routes.iter().all(|r| r.prediction.is_none()) {
        Some("no evaluated reroute forecast; see per-root gaps".into())
    } else {
        None
    };
    Ok(CooperativeCaseRecord { scope: "synthetic controlled routing forecast; structurally bound to supplied receipt, not an independent attestation of execution".into(), case_id: id.into(), subject, catalog_digest: report.catalog_digest.clone(),
        cooperation_report_digest: report.report_digest.clone(), execution_receipt_digest, routes, menu_gap, selections: vec![] })
}
