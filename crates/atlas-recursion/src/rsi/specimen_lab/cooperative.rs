//! Controlled experiment on *one* routing target, not a restriction on specimen_lab or the
//! general capability planner. Only an evaluated root for this public case can make a forecast.
//! Structural replay binds an archived value to its receipt; it does not authenticate execution.
//! The catalog-owning entry point can additionally re-execute the embedded requests.

use std::collections::{BTreeMap, BTreeSet};

use atlas_capability::cooperation::{
    CooperationMode, CooperationReport, CooperationRequest, TypedValue, SCHEMA_COOPERATION_REQUEST,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::routing::{RoutingCase, REROUTE_TARGET, SCHEMA_ROUTING_CASE};
use super::surface::{Answer, Hypothesis, Question};
use super::{digest, LabRequest, Specimen};

mod projection;
mod record;
pub(super) use record::link_selections;
pub use record::{CooperativeCaseRecord, CooperativeRouteRecord, CooperativeSelectionRecord};

/// The domain output socket, not an observation or a source of reference answers.
pub const SCHEMA_ROUTING_REROUTE_FORECAST: &str = "atlas.routing_reroute_forecast/1";

/// A preregistered zero-history preference. Only a *produced* value can benefit from it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CooperativePrior {
    /// Prior kind tag; validated to `prefer_root_then_seeded_routes`.
    pub kind: String,
    /// Preferred root operation, not a payable credit, a numeric constant, or a fallback.
    pub operation: String,
    /// Freeze tie order by (seed, structural route ID), never by the numbers on this case.
    pub seed: String,
}

/// Same search limits, edge omissions and prior for all cases. No label or arbitrary global port.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CooperativeConfig {
    /// Solve budget forwarded to every projected cooperation request.
    pub max_solves: usize,
    /// Route budget forwarded to every projected cooperation request.
    pub max_routes: usize,
    /// Catalog operations excluded from every request; entries unique and non-empty.
    #[serde(default)]
    pub omit_operations: Vec<String>,
    /// Preregistered tie preference shared by all cases.
    pub prior: CooperativePrior,
}

/// One routing case's archived cooperation report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CaseCooperation {
    /// Lab case identifier the report belongs to.
    pub case_id: String,
    /// The archived catalog report for this case.
    pub report: CooperationReport,
}

/// One complete report per routing case, including honest empty searches and blocked roots.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CooperativePanel {
    /// Search limits and prior shared by every case.
    pub config: CooperativeConfig,
    /// One report per routing case; exactly one entry for each case id.
    pub cases: Vec<CaseCooperation>,
}

impl CooperativeConfig {
    fn validate(&self) -> Result<(), String> {
        if self.prior.kind != "prefer_root_then_seeded_routes"
            || self.prior.operation.trim().is_empty()
            || self.prior.seed.trim().is_empty()
        {
            return Err("cooperation prior needs kind=prefer_root_then_seeded_routes, an operation and a seed".into());
        }
        let mut seen = BTreeSet::new();
        if self
            .omit_operations
            .iter()
            .any(|op| op.trim().is_empty() || !seen.insert(op))
        {
            return Err("empty or duplicate cooperation omit_operations entry".into());
        }
        Ok(())
    }
}

/// Project one independent evaluation request from the public parameters only. Does not call
/// the factors operation, any forward, or a selector. The typed envelope owns the case schema.
pub fn request_for(
    case: &RoutingCase,
    config: &CooperativeConfig,
) -> Result<CooperationRequest, String> {
    config.validate()?;
    case.validate()?;
    let input = TypedValue {
        schema: SCHEMA_ROUTING_CASE.into(),
        value: serde_json::to_value(case).map_err(|e| e.to_string())?,
    };
    Ok(CooperationRequest {
        schema: SCHEMA_COOPERATION_REQUEST.into(),
        mode: CooperationMode::Evaluate,
        inputs: BTreeMap::from([("case".into(), input)]),
        targets: vec![SCHEMA_ROUTING_REROUTE_FORECAST.into()],
        max_solves: config.max_solves,
        max_routes: config.max_routes,
        omit_operations: config.omit_operations.clone(),
        held_inputs: BTreeMap::new(),
    })
}

/// Check the allocation before giving even the first request to the live catalog. Preserve lab
/// order, but do not pass the case label, split, cohort, arena, theories or transfer to the closure.
fn routing_cases(request: &LabRequest) -> Result<Vec<(&str, &RoutingCase)>, String> {
    let mut ids = BTreeSet::new();
    let mut subjects = BTreeSet::new();
    let mut cases = Vec::new();
    for sample in &request.cases {
        if sample.case_id.trim().is_empty() || !ids.insert(&sample.case_id) {
            return Err(format!("empty or duplicate case id `{}`", sample.case_id));
        }
        if let Specimen::Routing(case) = &sample.specimen {
            case.validate()?;
            if !subjects.insert(case.condition_digest()?) {
                return Err(format!(
                    "repeated physical routing condition: {}",
                    sample.case_id
                ));
            }
            cases.push((sample.case_id.as_str(), case));
        }
    }
    if cases.is_empty() {
        return Err("this cooperative panel requires at least one routing specimen".into());
    }
    if request
        .theories
        .as_ref()
        .is_some_and(|lib| lib.definitions.iter().any(|d| d.target == REROUTE_TARGET))
    {
        return Err("cooperative reroute hypotheses must come from executed routes, not unreceipted lab theories".into());
    }
    Ok(cases)
}

/// Generate an entire panel in memory. The CLI supplies its already assembled catalog; the
/// recursion crate has neither a second evaluator nor a dependency on the assembly layer.
pub fn discover_panel<F>(
    request: &LabRequest,
    config: &CooperativeConfig,
    mut evaluate: F,
) -> Result<CooperativePanel, String>
where
    F: FnMut(&CooperationRequest) -> Result<CooperationReport, String>,
{
    if request.cooperation.is_some() {
        return Err("request already contains a cooperation panel".into());
    }
    config.validate()?;
    let cases = routing_cases(request)?
        .into_iter()
        .map(|(case_id, case)| {
            let projected = request_for(case, config)?;
            let report = evaluate(&projected).map_err(|e| format!("{case_id}: {e}"))?;
            Ok(CaseCooperation {
                case_id: case_id.into(),
                report,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let panel = CooperativePanel {
        config: config.clone(),
        cases,
    };
    validate_panel(request, &panel)?;
    Ok(panel)
}

/// Attach a complete report archive atomically; never silently replace an existing panel.
pub fn attach_cooperations(
    request: &mut LabRequest,
    panel: CooperativePanel,
) -> Result<(), String> {
    if request.cooperation.is_some() {
        return Err("request already contains a cooperation panel".into());
    }
    validate_panel(request, &panel)?;
    request.cooperation = Some(panel);
    Ok(())
}

/// Offline structure and case-identity check. Call this *before* replaying imported requests
/// against a live catalog. A self-consistent archive is not proof of a particular invocation.
pub fn validate_panel(request: &LabRequest, panel: &CooperativePanel) -> Result<(), String> {
    prepare(request, panel).map(|_| ())
}

pub(super) struct Prepared {
    pub(super) question: Question,
    pub(super) record: CooperativeCaseRecord,
}

/// Freeze every public menu before the specimen lab runs even its first forward.
pub(super) fn prepare(
    request: &LabRequest,
    panel: &CooperativePanel,
) -> Result<BTreeMap<String, Prepared>, String> {
    panel.config.validate()?;
    let cases = routing_cases(request)?;
    let reports: BTreeMap<_, _> = panel
        .cases
        .iter()
        .map(|c| (c.case_id.as_str(), &c.report))
        .collect();
    if reports.len() != panel.cases.len() || reports.len() != cases.len() {
        return Err("cooperation requires exactly one independent report for every routing case (no repeats or extra cases)".into());
    }
    let mut prepared = BTreeMap::new();
    let mut catalog = None;
    let mut planned_ids = None;
    let mut estimators = BTreeMap::new();
    for (id, case) in cases {
        let report = *reports
            .get(id)
            .ok_or_else(|| format!("missing routing cooperation report for `{id}`"))?;
        if catalog
            .replace(&report.catalog_digest)
            .is_some_and(|prior| prior != &report.catalog_digest)
        {
            return Err(format!(
                "{id}: cooperative panel mixes catalog identities across samples"
            ));
        }
        let record = projection::project(id, case, &panel.config, report)
            .map_err(|e| format!("{id}: {e}"))?;
        // Search sees the same named schemas, limits, exclusions and catalog each time; it
        // must not offer a different planned menu after looking at a sample's data. Runtime
        // gaps CAN differ: those roots are still in the menu but have no eligible value.
        let ids: BTreeSet<_> = record.routes.iter().map(|r| r.route_id.clone()).collect();
        if planned_ids.as_ref().is_some_and(|prior| prior != &ids) {
            return Err(format!(
                "{id}: declaration-only route menu differs across samples"
            ));
        }
        planned_ids.get_or_insert(ids);
        for route in &record.routes {
            if let Some(estimator) = &route.estimator {
                if estimators
                    .insert(route.route_id.clone(), estimator.clone())
                    .is_some_and(|old| &old != estimator)
                {
                    return Err(format!(
                        "{id}: route `{}` changes estimator across cases",
                        route.route_id
                    ));
                }
            }
        }
        let question = question_for(&panel.config.prior, &record.routes)?;
        prepared.insert(id.to_owned(), Prepared { question, record });
    }
    Ok(prepared)
}

fn question_for(
    prior: &CooperativePrior,
    routes: &[CooperativeRouteRecord],
) -> Result<Question, String> {
    let mut ranked = BTreeMap::new();
    for route in routes {
        if let Some(value) = route.prediction {
            let key = (
                route.operation != prior.operation,
                digest(&(&prior.seed, &route.route_id))?,
            );
            if ranked
                .insert(
                    key,
                    Hypothesis {
                        theory: route.route_id.clone(),
                        prediction: Answer::Value(value),
                    },
                )
                .is_some()
            {
                return Err("ambiguous structural route tie-break".into());
            }
        }
    }
    Ok(Question {
        target: REROUTE_TARGET.into(),
        hypotheses: ranked.into_values().collect(),
    })
}

#[cfg(test)]
mod tests;
