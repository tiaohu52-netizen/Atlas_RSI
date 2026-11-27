//! Explicit validation: malformed evidence is rejected; unknown science stays undetermined.

use crate::{EventKind, ProcessBatch, SCHEMA_PROCESS_BATCH, SCHEMA_PROCESS_EVENT, SCHEMA_PROCESS_RUN};
use std::collections::{BTreeMap, BTreeSet};

/// A machine-readable validation issue with its unlock condition.
///
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ValidationIssue {
    /// JSON-like location.
    pub path: String,
    /// Stable reason category.
    pub code: String,
    /// What is wrong, in measured terms.
    pub message: String,
    /// What evidence would unlock the check.
    pub unlock: String,
}

/// Self-consistency report. It never says whether a scientific claim is true.
///
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ValidationReport {
    /// Every detected issue; empty means internally well-formed.
    pub issues: Vec<ValidationIssue>,
}

/// Schema id of [`ValidationReport`], the output port of `process.validate`.
pub const SCHEMA_PROCESS_VALIDATION: &str = "atlas.process_validation/1";

impl ValidationReport {
    /// Whether the artifact is internally well-formed.
    pub fn is_ok(&self) -> bool {
        self.issues.is_empty()
    }
}

/// Check identity, order, history, frames, units, finiteness, coverage and gaps.
///
/// issue code 由 tests.rs 的断言钉死；
pub(crate) fn validate_batch(batch: &ProcessBatch) -> ValidationReport {
    let mut issues = Vec::new();
    if batch.schema != SCHEMA_PROCESS_BATCH {
        issue(&mut issues, "/schema", "schema", format!("expected {SCHEMA_PROCESS_BATCH}"), "use the version declared by atlas-process");
    }
    let run = &batch.run;
    if run.schema != SCHEMA_PROCESS_RUN {
        issue(&mut issues, "/run/schema", "schema", format!("expected {SCHEMA_PROCESS_RUN}"), "use the matching process run contract");
    }
    for (path, value) in [
        ("/run/id", run.id.as_str()),
        ("/run/realization/model", run.realization.model.as_str()),
        ("/run/realization/revision", run.realization.revision.as_str()),
        ("/run/context/task", run.context.task.as_str()),
        ("/run/context/condition", run.context.condition.as_str()),
        ("/run/context/estimator", run.context.estimator.as_str()),
        ("/run/context/scope", run.context.scope.as_str()),
        ("/run/coverage/window", run.coverage.window.as_str()),
        ("/run/provenance/recorder", run.provenance.recorder.as_str()),
        ("/run/provenance/command", run.provenance.command.as_str()),
        ("/run/provenance/evidence_digest", run.provenance.evidence_digest.as_str()),
    ] {
        if value.trim().is_empty() {
            issue(&mut issues, path, "empty_identity", "identity is empty", "provide the measured identity or an explicit missing reason");
        }
    }
    // 空条目不是区域， 也不是缺口原因。
    let mut observed = BTreeSet::new();
    for (index, region) in run.coverage.observed_regions.iter().enumerate() {
        if region.trim().is_empty() {
            issue(&mut issues, &format!("/run/coverage/observed_regions/{index}"), "empty_region", "observed region name is empty", "name the measured region or drop the entry");
        } else if !observed.insert(region.trim()) {
            issue(&mut issues, &format!("/run/coverage/observed_regions/{index}"), "duplicate_region", format!("region `{region}` is declared twice"), "declare each measured region once");
        }
    }
    let mut unobserved = BTreeSet::new();
    for (index, region) in run.coverage.unobserved_regions.iter().enumerate() {
        if region.trim().is_empty() {
            issue(&mut issues, &format!("/run/coverage/unobserved_regions/{index}"), "empty_region", "unobserved region name is empty", "name the unmeasured region or drop the entry");
        } else if !unobserved.insert(region.trim()) {
            issue(&mut issues, &format!("/run/coverage/unobserved_regions/{index}"), "duplicate_region", format!("region `{region}` is declared twice"), "declare each unmeasured region once");
        }
    }
    for region in observed.intersection(&unobserved) {
        issue(&mut issues, "/run/coverage", "region_overlap", format!("region `{region}` is both observed and unobserved"), "a region is either measured or not; remove it from one list");
    }
    for (index, entry) in run.coverage.missing.iter().enumerate() {
        if entry.trim().is_empty() {
            issue(&mut issues, &format!("/run/coverage/missing/{index}"), "empty_missing_reason", "missing-coverage entry is blank", "name the unobserved interval or record, or drop the entry");
        }
    }
    // "支持"不能同时挂一个缺失理由； 同一操作也不能有两种结论。
    let mut operations = BTreeSet::new();
    for (index, capability) in run.capabilities.iter().enumerate() {
        let at = format!("/run/capabilities/{index}");
        if capability.operation.trim().is_empty() {
            issue(&mut issues, &format!("{at}/operation"), "empty_capability", "capability operation is empty", "name the declared operation");
        } else if !operations.insert(capability.operation.trim()) {
            issue(&mut issues, &format!("{at}/operation"), "duplicate_capability", format!("operation `{}` is declared twice", capability.operation), "declare each operation once with a single verdict");
        }
        match (capability.supported, capability.missing_reason.as_deref()) {
            (false, None) => issue(&mut issues, &format!("{at}/missing_reason"), "capability_missing_reason", "unsupported operation has no stated reason", "declare why the external executor cannot perform it"),
            (true, Some(reason)) if reason.trim().is_empty() => issue(&mut issues, &format!("{at}/missing_reason"), "capability_missing_reason", "supported operation carries a blank missing reason", "drop the reason or declare the operation unsupported"),
            (true, Some(_)) => issue(&mut issues, &format!("{at}/missing_reason"), "capability_contradiction", "supported operation also declares a missing reason", "a supported operation has nothing missing; mark it unsupported or drop the reason"),
            _ => {}
        }
    }
    let ids: BTreeMap<&str, &crate::ProcessEvent> = batch.events.iter().map(|event| (event.id.as_str(), event)).collect();
    if ids.len() != batch.events.len() {
        issue(&mut issues, "/events", "duplicate_id", "event ids are not unique", "assign a stable unique id within the run");
    }
    let mut seen = BTreeSet::new();
    let mut last_sequence = None;
    for (index, event) in batch.events.iter().enumerate() {
        let at = format!("/events/{index}");
        if event.schema != SCHEMA_PROCESS_EVENT {
            issue(&mut issues, &format!("{at}/schema"), "schema", format!("expected {SCHEMA_PROCESS_EVENT}"), "use the matching process event contract");
        }
        if event.id.trim().is_empty() || event.target.trim().is_empty() {
            issue(&mut issues, &at, "empty_identity", "event id/target is empty", "ground the event to an execution record and target");
        }
        if last_sequence.is_some_and(|previous| event.sequence <= previous) {
            issue(&mut issues, &format!("{at}/sequence"), "event_order", "sequence is not strictly increasing", "preserve the external execution order; do not infer order from causal labels");
        }
        last_sequence = Some(event.sequence);
        for predecessor in &event.predecessors {
            if !seen.contains(predecessor.as_str()) && event.meta.get("history_complete") != Some(&serde_json::Value::Bool(false)) {
                issue(&mut issues, &format!("{at}/predecessors"), "unresolved_history", format!("predecessor `{predecessor}` is not an earlier event"), "provide the predecessor earlier in the log or mark the history incomplete");
            }
        }
        if matches!(event.kind, EventKind::Intervention) && !event.intervention.as_deref().is_some_and(|name| !name.is_empty()) {
            issue(&mut issues, &format!("{at}/intervention"), "missing_intervention", "an intervention event has no intervention identity", "name the externally executed intervention and its evidence");
        }
        let mut quantities = BTreeSet::new();
        for (value_index, observation) in event.observations.iter().enumerate() {
            let value_at = format!("{at}/observations/{value_index}");
            if observation.quantity.trim().is_empty() || observation.unit.trim().is_empty() {
                issue(&mut issues, &value_at, "empty_observation", "quantity/unit is empty", "declare the observation identity");
            } else if !quantities.insert(observation.quantity.trim()) {
                issue(&mut issues, &format!("{value_at}/quantity"), "duplicate_observation", format!("quantity `{}` appears twice in one event", observation.quantity), "declare each measured quantity once per event; duplicates make pairing ambiguous");
            }
            let finite = match &observation.value {
                crate::ValuePayload::Scalar(value) => value.is_finite(),
                crate::ValuePayload::Vector(values) => values.iter().all(|value| value.is_finite()),
                crate::ValuePayload::Structured(_) => true,
            };
            if !finite {
                issue(&mut issues, &format!("{value_at}/value"), "nonfinite", "scalar/vector observation is not finite", "preserve an explicit missing/error record instead of NaN or infinity");
            }
            if observation.uncertainty.is_some_and(|value| !value.is_finite() || value < 0.0) {
                issue(&mut issues, &format!("{value_at}/uncertainty"), "invalid_uncertainty", "uncertainty must be finite and nonnegative", "provide the measured bound or omit it as unknown");
            }
        }
        seen.insert(event.id.as_str());
    }
    ValidationReport { issues }
}

fn issue(issues: &mut Vec<ValidationIssue>, path: &str, code: &'static str, message: impl Into<String>, unlock: &str) {
    issues.push(ValidationIssue { path: path.to_string(), code: code.to_string(), message: message.into(), unlock: unlock.to_string() });
}
