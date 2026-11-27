//! Shared measurement sessions: one model extraction, many consumers.
//!
//! A [`MeasurementSession`] binds a model execution identity (model spec,
//! input digest, capture digest, device, dtype) to immutable [`MeasurementArtifact`]
//! records. A [`MeasurementPlan`] is a read-only consumer DAG: every step either
//! consumes a session artifact, a previous step result, or an inline value.
//!
//! The contract does not execute a model and does not compute a value. It only
//! describes and validates the boundary that lets one extraction be shared by
//! many components without a second forward pass.

#![forbid(unsafe_code)]

use crate::ModelBinding;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Measurement session contract id.
pub const SCHEMA_MEASUREMENT_SESSION: &str = "atlas.measurement_session/1";
/// Measurement artifact contract id.
pub const SCHEMA_MEASUREMENT_ARTIFACT: &str = "atlas.measurement_artifact/1";
/// Measurement consumer plan contract id.
pub const SCHEMA_MEASUREMENT_PLAN: &str = "atlas.measurement_plan/1";
/// Measurement run result contract id.
pub const SCHEMA_MEASUREMENT_RUN: &str = "atlas.measurement_run/1";
/// Measurement routing result contract id.
pub const SCHEMA_MEASUREMENT_ROUTE: &str = "atlas.measurement_route/1";
/// Explicit fan-in record for same-schema consumer results.
pub const SCHEMA_MEASUREMENT_ENSEMBLE: &str = "atlas.measurement_ensemble/1";
/// Ensemble policies. `record` keeps every member; `select` names one member.
pub const ENSEMBLE_POLICIES: [&str; 2] = ["record", "select"];

/// Artifact statuses. `observed` is the only status that carries a digest.
pub const ARTIFACT_STATUSES: [&str; 3] = ["observed", "missing", "error"];
/// Session statuses.
pub const SESSION_STATUSES: [&str; 3] = ["ready", "partial", "error"];
/// Plan step effects that may run without asking the model again.
pub const READ_EFFECT: &str = "read";

fn default_effect() -> String {
    READ_EFFECT.into()
}

fn default_kind() -> String {
    "forward".into()
}

/// One immutable L1 artifact captured from a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementArtifact {
    /// Stable artifact id, normally the declared tap id.
    pub id: String,
    /// Declared tap id that produced this artifact.
    pub tap: String,
    /// One of [`ARTIFACT_STATUSES`].
    pub status: String,
    /// Observed dtype, when available.
    #[serde(default)]
    pub dtype: String,
    /// Observed shape, when available.
    #[serde(default)]
    pub shape: Vec<u64>,
    /// Content digest of the retained payload, when one was retained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Local payload path, when the executor retained tensor bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_path: Option<String>,
    /// Device-side or Rust-folded summary. Values stay JSON because shape facts
    /// and scalar statistics share this slot.
    #[serde(default)]
    pub summary: BTreeMap<String, Value>,
    /// Open executor metadata (`phase`, applied interventions, ...).
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,
}

/// One model extraction shared by every consumer in the session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementSession {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_SESSION`].
    pub schema: String,
    /// Stable session id.
    pub id: String,
    /// Creation timestamp (ISO-8601 or an opaque stable timestamp).
    pub created_at: String,
    /// Bound model identity.
    pub model: ModelBinding,
    /// Full model spec used for this extraction.
    pub spec: String,
    /// Adapter that loaded the model.
    #[serde(default)]
    pub adapter: String,
    /// Token ids sent to the model.
    pub input_ids: Vec<i64>,
    /// Digest of `input_ids` and any declared input framing.
    pub input_digest: String,
    /// Digest of the capture declaration.
    pub capture_digest: String,
    /// Execution device.
    #[serde(default)]
    pub device: String,
    /// Execution dtype.
    #[serde(default)]
    pub dtype: String,
    /// Optional seed used by the extraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// Number of model executions performed for this session.
    pub forwards: u64,
    /// `forward` or `generate`.
    #[serde(default = "default_kind")]
    pub kind: String,
    /// One of [`SESSION_STATUSES`].
    pub status: String,
    /// Immutable captured artifacts.
    #[serde(default)]
    pub artifacts: Vec<MeasurementArtifact>,
    /// Open session metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One consumer step in a read-only measurement plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementStep {
    /// Stable local step id.
    pub id: String,
    /// Catalog operation invoked by this step.
    pub operation: String,
    /// Operation role -> `artifact:<id>[#/<pointer>]`, `cell:<id>`, or `inline:<json>`.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// Expected output schema, checked against the operation result.
    pub output_schema: String,
    /// Caller-supplied identity; empty disables consumer caching.
    #[serde(default)]
    pub semantic_key: String,
    /// `read` is the only auto-executable effect.
    #[serde(default = "default_effect")]
    pub effect: String,
}

/// A consumer DAG over one measurement session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementPlan {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_PLAN`].
    pub schema: String,
    /// Stable plan id.
    pub id: String,
    /// Session id this plan consumes.
    pub session: String,
    /// Consumer steps.
    pub steps: Vec<MeasurementStep>,
    /// Requested terminal step ids.
    #[serde(default)]
    pub roots: Vec<String>,
}

/// One outcome of a consumer step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementStepResult {
    /// `ready`, or the operation's explicit non-ready status.
    pub status: String,
    /// Catalog operation that produced this result.
    #[serde(default)]
    pub operation: String,
    /// Expected output schema.
    pub output_schema: String,
    /// Output value, present only for `ready`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
    /// Human-readable reason for a non-ready result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Result of running a measurement plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementRun {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_RUN`].
    pub schema: String,
    /// Session id.
    pub session: String,
    /// Plan id.
    pub plan: String,
    /// Forwards recorded by the session. Consumer execution does not add any.
    pub forwards: u64,
    /// True when every requested root is ready.
    pub complete: bool,
    /// Per-step status and value.
    pub steps: BTreeMap<String, MeasurementStepResult>,
}

/// One satisfiable input of a routed operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementRouteInput {
    /// Operation input role.
    pub role: String,
    /// Required schema.
    pub schema: String,
    /// True when this session can materialize a value for it.
    pub satisfied: bool,
    /// Whether the operation requires this port (T2-15: optional ports do not
    /// count toward `missing`, matching capability plan semantics).
    #[serde(default = "default_port_required")]
    pub required: bool,
}

fn default_port_required() -> bool {
    true
}

/// One routed operation candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementRouteCandidate {
    /// Catalog operation id.
    pub operation: String,
    /// Owning component.
    pub component: String,
    /// Per-input satisfiability.
    pub inputs: Vec<MeasurementRouteInput>,
    /// Number of unsatisfied **required** inputs (T2-15).
    pub missing: usize,
    /// Named cross-port constraint that blocks this candidate even when every
    /// satisfiable port is bound; `None` when constraints hold (T2-15).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_by_constraint: Option<String>,
}

/// Candidate operations for one wanted output schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementRoute {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_ROUTE`].
    pub schema: String,
    /// Session id.
    pub session: String,
    /// Wanted output schema.
    pub want: String,
    /// Candidates, sorted by missing inputs then operation id.
    pub candidates: Vec<MeasurementRouteCandidate>,
}

/// One consumer result included in an explicit fan-in record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnsembleMember {
    /// Step id in the source measurement run.
    pub step: String,
    /// Catalog operation that produced it.
    pub operation: String,
    /// Operation status (`ready` or an explicit non-ready status).
    pub status: String,
    /// Output schema.
    pub output_schema: String,
    /// Output value, present only for ready members.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

/// Explicit record of multiple same-schema consumer results.
///
/// No hidden weighting or averaging: `record` keeps every member, `select`
/// names exactly one step. Any aggregate must be a separate declared operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementEnsemble {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_ENSEMBLE`].
    pub schema: String,
    /// Stable ensemble id.
    pub id: String,
    /// Session id.
    pub session: String,
    /// Source measurement plan id.
    pub plan: String,
    /// Common output schema of all members.
    pub output_schema: String,
    /// `record` or `select`.
    pub policy: String,
    /// Selected step id, only for `select`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    /// Selected value, only for `select`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// Every member, including non-ready ones.
    pub members: Vec<EnsembleMember>,
    /// True when every member is ready.
    pub complete: bool,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Structural validation for an explicit ensemble record.
pub fn ensemble_violations(ensemble: &MeasurementEnsemble) -> Vec<String> {
    let mut errors = Vec::new();
    if ensemble.schema != SCHEMA_MEASUREMENT_ENSEMBLE {
        errors.push(format!(
            "schema must be {SCHEMA_MEASUREMENT_ENSEMBLE}, got {}",
            ensemble.schema
        ));
    }
    if ensemble.id.trim().is_empty()
        || ensemble.session.trim().is_empty()
        || ensemble.plan.trim().is_empty()
        || ensemble.output_schema.trim().is_empty()
    {
        errors.push("ensemble id / session / plan / output_schema cannot be empty".into());
    }
    if !ENSEMBLE_POLICIES.contains(&ensemble.policy.as_str()) {
        errors.push(format!(
            "ensemble policy `{}` is not one of {:?}",
            ensemble.policy, ENSEMBLE_POLICIES
        ));
    }
    if ensemble.members.is_empty() {
        errors.push("ensemble needs at least one member".into());
    }
    let mut steps = BTreeSet::new();
    for member in &ensemble.members {
        if !steps.insert(member.step.as_str()) {
            errors.push(format!("ensemble member `{}` is declared twice", member.step));
        }
        if member.output_schema != ensemble.output_schema {
            errors.push(format!(
                "member `{}` output schema `{}` differs from ensemble `{}`",
                member.step, member.output_schema, ensemble.output_schema
            ));
        }
        if member.status == "ready" && member.value.is_none() {
            errors.push(format!("ready member `{}` lacks a value", member.step));
        }
        if member.status != "ready" && member.value.is_some() {
            errors.push(format!(
                "non-ready member `{}` must not carry a value",
                member.step
            ));
        }
    }
    match ensemble.policy.as_str() {
        "record" => {
            if ensemble.selected.is_some() || ensemble.value.is_some() {
                errors.push("record policy must not select or carry an ensemble value".into());
            }
        }
        "select" => {
            let Some(selected) = ensemble.selected.as_deref() else {
                errors.push("select policy needs `selected`".into());
                return errors;
            };
            let Some(member) = ensemble.members.iter().find(|item| item.step == selected) else {
                errors.push(format!("selected step `{selected}` is not a member"));
                return errors;
            };
            if member.status != "ready" || member.value.is_none() {
                errors.push(format!("selected step `{selected}` is not ready"));
            }
            if ensemble.value != member.value {
                errors.push("ensemble value must equal the selected member value".into());
            }
        }
        _ => {}
    }
    errors
}

/// One parsed input source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeasurementSource<'a> {
    /// `artifact:<id>` or `artifact:<id>#/<json-pointer>`.
    Artifact {
        /// Artifact id.
        id: &'a str,
        /// Optional JSON pointer into the artifact object.
        pointer: Option<&'a str>,
    },
    /// `cell:<step-id>`.
    Cell(&'a str),
    /// `inline:<json>`.
    Inline(&'a str),
}

/// Parse one plan input source. Empty ids/pointers and unknown prefixes are errors.
pub fn parse_source(raw: &str) -> Result<MeasurementSource<'_>, String> {
    if let Some(rest) = raw.strip_prefix("artifact:") {
        if rest.is_empty() {
            return Err("artifact source has an empty id".into());
        }
        let (id, pointer) = match rest.split_once('#') {
            Some((id, pointer)) => {
                if pointer.is_empty() || !pointer.starts_with('/') {
                    return Err(format!(
                        "artifact `{id}` pointer must start with `/` and be nonempty"
                    ));
                }
                (id, Some(pointer))
            }
            None => (rest, None),
        };
        if id.is_empty() {
            return Err("artifact source has an empty id".into());
        }
        return Ok(MeasurementSource::Artifact { id, pointer });
    }
    if let Some(id) = raw.strip_prefix("cell:") {
        if id.is_empty() {
            return Err("cell source has an empty id".into());
        }
        return Ok(MeasurementSource::Cell(id));
    }
    if let Some(body) = raw.strip_prefix("inline:") {
        if body.is_empty() {
            return Err("inline source has an empty body".into());
        }
        return Ok(MeasurementSource::Inline(body));
    }
    Err(format!(
        "source `{raw}` must start with artifact:, cell:, or inline:"
    ))
}

/// Structural validation for one artifact.
pub fn artifact_violations(artifact: &MeasurementArtifact) -> Vec<String> {
    let mut errors = Vec::new();
    if artifact.id.trim().is_empty() || artifact.tap.trim().is_empty() {
        errors.push("artifact id / tap cannot be empty".into());
    }
    if !ARTIFACT_STATUSES.contains(&artifact.status.as_str()) {
        errors.push(format!(
            "artifact `{}` status `{}` is not one of {:?}",
            artifact.id, artifact.status, ARTIFACT_STATUSES
        ));
    }
    if artifact.status == "observed"
        && artifact.digest.as_deref().map(str::trim).unwrap_or("").is_empty()
        && artifact.payload_path.as_deref().map(str::trim).unwrap_or("").is_empty()
    {
        let summary_only = artifact
            .meta
            .get("payload")
            .and_then(|payload| payload.get("mode"))
            .and_then(Value::as_str)
            == Some("summary");
        if !summary_only {
            errors.push(format!(
                "observed artifact `{}` needs a digest or payload_path (summary mode may omit both)",
                artifact.id
            ));
        }
    }
    for key in artifact.summary.keys() {
        if key.trim().is_empty() {
            errors.push(format!("artifact `{}` has an empty summary key", artifact.id));
        }
    }
    errors
}

/// Structural validation for one session.
pub fn session_violations(session: &MeasurementSession) -> Vec<String> {
    let mut errors = Vec::new();
    if session.schema != SCHEMA_MEASUREMENT_SESSION {
        errors.push(format!(
            "schema must be {SCHEMA_MEASUREMENT_SESSION}, got {}",
            session.schema
        ));
    }
    if session.id.trim().is_empty()
        || session.created_at.trim().is_empty()
        || session.spec.trim().is_empty()
        || session.model.model.trim().is_empty()
    {
        errors.push("session id / created_at / spec / model.model cannot be empty".into());
    }
    if session.input_digest.trim().is_empty() || session.capture_digest.trim().is_empty() {
        errors.push("input_digest / capture_digest cannot be empty".into());
    }
    if !SESSION_STATUSES.contains(&session.status.as_str()) {
        errors.push(format!(
            "session status `{}` is not one of {:?}",
            session.status, SESSION_STATUSES
        ));
    }
    if session.kind == "forward" && session.forwards > 1 {
        errors.push(format!(
            "forward session `{}` records {} forwards; one extraction means at most one",
            session.id, session.forwards
        ));
    }
    if session.status == "ready" && session.forwards == 0 {
        errors.push(format!(
            "ready session `{}` records zero forwards",
            session.id
        ));
    }
    let mut ids = BTreeSet::new();
    for artifact in &session.artifacts {
        if !ids.insert(artifact.id.as_str()) {
            errors.push(format!("artifact id `{}` is declared twice", artifact.id));
        }
        errors.extend(artifact_violations(artifact));
    }
    errors
}

/// Structural validation for a plan, optionally checked against its session.
pub fn plan_violations(plan: &MeasurementPlan, session: Option<&MeasurementSession>) -> Vec<String> {
    let mut errors = Vec::new();
    if plan.schema != SCHEMA_MEASUREMENT_PLAN {
        errors.push(format!(
            "schema must be {SCHEMA_MEASUREMENT_PLAN}, got {}",
            plan.schema
        ));
    }
    if plan.id.trim().is_empty() || plan.session.trim().is_empty() {
        errors.push("plan id / session cannot be empty".into());
    }
    if let Some(session) = session {
        if plan.session != session.id {
            errors.push(format!(
                "plan session `{}` does not match session `{}`",
                plan.session, session.id
            ));
        }
        let session_errors = session_violations(session);
        errors.extend(session_errors);
    }
    let artifact_ids: BTreeSet<&str> = session
        .map(|value| value.artifacts.iter().map(|a| a.id.as_str()).collect())
        .unwrap_or_default();
    let step_ids: BTreeSet<&str> = plan.steps.iter().map(|step| step.id.as_str()).collect();
    if step_ids.len() != plan.steps.len() {
        errors.push("plan step ids are not unique".into());
    }
    let mut roots_seen = BTreeSet::new();
    for root in &plan.roots {
        if root.trim().is_empty() {
            errors.push("plan roots cannot contain an empty id".into());
        } else if !roots_seen.insert(root.as_str()) {
            errors.push(format!("plan root `{root}` is declared twice"));
        }
    }
    for step in &plan.steps {
        if step.id.trim().is_empty() || step.operation.trim().is_empty() {
            errors.push("step id / operation cannot be empty".into());
        }
        if step.effect != READ_EFFECT {
            errors.push(format!(
                "step `{}` has effect `{}`; measurement plans only auto-execute read steps",
                step.id, step.effect
            ));
        }
        if step.output_schema.trim().is_empty() {
            errors.push(format!("step `{}` has an empty output_schema", step.id));
        }
        for (role, source) in &step.inputs {
            if role.trim().is_empty() {
                errors.push(format!("step `{}` has an empty input role", step.id));
            }
            match parse_source(source) {
                Err(error) => errors.push(format!("step `{}` {error}", step.id)),
                Ok(MeasurementSource::Artifact { id, .. }) => {
                    if session.is_some() && !artifact_ids.contains(id) {
                        errors.push(format!(
                            "step `{}` references unknown artifact `{id}`",
                            step.id
                        ));
                    }
                }
                Ok(MeasurementSource::Cell(id)) => {
                    if !step_ids.contains(id) {
                        errors.push(format!(
                            "step `{}` references unknown step `{id}`",
                            step.id
                        ));
                    }
                }
                Ok(MeasurementSource::Inline(_)) => {}
            }
        }
    }
    if let Some(root) = plan.roots.iter().find(|root| !step_ids.contains(root.as_str())) {
        errors.push(format!("root `{root}` is not a step id"));
    }
    for step in &plan.steps {
        for source in step.inputs.values() {
            if let Ok(MeasurementSource::Cell(id)) = parse_source(source) {
                if id == step.id {
                    errors.push(format!("step `{}` depends on itself", step.id));
                }
            }
        }
    }
    errors.extend(cycle_violations(plan));
    errors
}

fn cycle_violations(plan: &MeasurementPlan) -> Vec<String> {
    fn visit<'a>(
        id: &'a str,
        steps: &BTreeMap<&'a str, &'a MeasurementStep>,
        done: &mut BTreeSet<&'a str>,
        temp: &mut BTreeSet<&'a str>,
        errors: &mut Vec<String>,
    ) {
        if done.contains(id) {
            return;
        }
        if !temp.insert(id) {
            errors.push(format!("cycle at step `{id}`"));
            return;
        }
        if let Some(step) = steps.get(id) {
            for source in step.inputs.values() {
                if let Ok(MeasurementSource::Cell(dep)) = parse_source(source) {
                    if steps.contains_key(dep) {
                        visit(dep, steps, done, temp, errors);
                    }
                }
            }
        }
        temp.remove(id);
        done.insert(id);
    }

    let steps: BTreeMap<&str, &MeasurementStep> = plan
        .steps
        .iter()
        .map(|step| (step.id.as_str(), step))
        .collect();
    let mut done = BTreeSet::new();
    let mut temp = BTreeSet::new();
    let mut errors = Vec::new();
    for step in &plan.steps {
        visit(step.id.as_str(), &steps, &mut done, &mut temp, &mut errors);
    }
    errors
}

#[cfg(test)]
mod tests;
