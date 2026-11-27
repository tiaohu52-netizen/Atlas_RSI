//! Response comparison: shared-history forks and fresh-context persistence.
//!

use crate::{EventKind, ProcessBatch, ProcessEvent, ValidationIssue, ValueObservation, ValuePayload};
use serde_json::Value;
use std::collections::BTreeSet;

/// Result of comparing an external intervention fork with its baseline.
///
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ForkComparison {
    /// The shared event preceding the external intervention.
    pub fork_event: String,
    /// Counterfactual minus baseline for matched observations.
    pub differences: Vec<ValueObservation>,
    /// Every compared difference declared an uncertainty bound.
    ///
    /// `false` ⇒ 至少一条差值没有声明不确定度：结论只能是 `Undetermined`，
    /// 不能把点估计非零读成「测到响应」。
    pub bound_declared: bool,
    /// Response status, not an automatic mechanism label.
    pub outcome: ForkOutcome,
    /// Evidence or comparability failures with unlock conditions.
    pub issues: Vec<ValidationIssue>,
}

/// Schema id of [`ForkComparison`], the output port of `process.compare_fork`.
pub const SCHEMA_PROCESS_FORK_COMPARISON: &str = "atlas.process_fork_comparison/1";

/// Counterfactual response states.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ForkOutcome {
    /// All differences lie within their declared uncertainty bounds.
    NoMeasuredDifference,
    /// At least one matched observation changed beyond its declared bound.
    /// If any compared difference lacks a bound, the outcome is `Undetermined` instead.
    MeasuredResponse,
    /// No common subtractable observation supports a response statement.
    Undetermined,
    /// Invalid evidence or an illegal comparison.
    Error,
}

/// Compare an explicitly recorded baseline/fork pair.
///
/// Both logs must contain the same shared event. Prior events must be equal.
/// The counterfactual log must contain an intervention immediately after it.
/// If the baseline log has no post-fork observations, the shared observation
/// itself is compared with the first post-intervention observation; that form
/// requires `counterfactual.run.meta.fork_of == baseline.run.id`.
///
pub fn compare_histories(baseline: &ProcessBatch, counterfactual: &ProcessBatch, fork_event: &str) -> ForkComparison {
    let mut issues = Vec::new();
    collect_common_issues(baseline, counterfactual, &mut issues);
    if baseline.run.realization != counterfactual.run.realization {
        issues.push(problem("/run/realization", "realization_mismatch", "a process fork must preserve the realization", "use matched realizations or a separately validated transport"));
    }
    let base_index = baseline.events.iter().position(|event| event.id == fork_event);
    let fork_index = counterfactual.events.iter().position(|event| event.id == fork_event);
    match (base_index, fork_index) {
        (Some(a), Some(b)) if baseline.events[a] != counterfactual.events[b] => {
            issues.push(problem("/events", "unmatched_fork", "shared fork observations differ", "record the same pre-intervention observation or mark the comparison undetermined"));
        }
        (None, _) | (_, None) => issues.push(problem("/fork", "missing_fork", "shared fork is missing", "bind a shared pre-intervention event in both logs")),
        _ => {}
    }
    let (Some(base_index), Some(fork_index)) = (base_index, fork_index) else {
        return ForkComparison { fork_event: fork_event.into(), differences: vec![], bound_declared: true, outcome: ForkOutcome::Error, issues };
    };
    if baseline.run.coverage.observed_regions != counterfactual.run.coverage.observed_regions {
        issues.push(problem("/run/coverage", "scope_mismatch", "observed regions differ", "use a common observation region"));
    }
    for prior in baseline.events.iter().take(base_index) {
        if counterfactual.events.iter().find(|event| event.id == prior.id) != Some(prior) {
            issues.push(problem("/events", "history_not_preserved", format!("prior event `{}` differs", prior.id), "replay the shared history or preserve the missing-history status"));
        }
    }
    if counterfactual.run.provenance.evidence_digest == baseline.run.provenance.evidence_digest {
        issues.push(problem("/counterfactual/run/provenance/evidence_digest", "duplicate_evidence", "baseline and fork have the same evidence digest", "bind distinct raw execution receipts"));
    }
    let Some(intervention_index) = counterfactual.events.iter().skip(fork_index + 1).position(|event| event.kind == EventKind::Intervention).map(|index| index + fork_index + 1) else {
        issues.push(problem("/fork", "unverified_intervention", "no intervention follows the shared event", "record an externally executed intervention with evidence"));
        return ForkComparison { fork_event: fork_event.into(), differences: vec![], bound_declared: true, outcome: ForkOutcome::Error, issues };
    };
    if counterfactual.events[intervention_index].intervention.is_none() {
        issues.push(problem("/fork/intervention", "unverified_intervention", "intervention identity is missing", "bind the executed intervention and its receipt"));
    }
    let baseline_only = base_index + 1 == baseline.events.len();
    if baseline_only && counterfactual.run.meta.get("fork_of").and_then(Value::as_str) != Some(baseline.run.id.as_str()) {
        issues.push(problem("/counterfactual/run/meta/fork_of", "unverified_history", "baseline-only fork does not bind its baseline run", "record the exact baseline run id in fork_of"));
    }
    let mut differences = Vec::new();
    if baseline_only {
        if let Some(after) = counterfactual.events.iter().skip(intervention_index + 1).find(|event| event.kind != EventKind::Intervention) {
            compare_events(after, &baseline.events[base_index], &mut differences, &mut issues);
        } else {
            issues.push(problem("/events", "missing_counterfactual_observation", "no observation follows the intervention", "record the post-intervention process observation"));
        }
    } else {
        for base in baseline.events.iter().skip(base_index + 1) {
            if let Some(after) = counterfactual.events.iter().skip(intervention_index + 1).find(|event| event.id == base.id && event.kind != EventKind::Intervention) {
                compare_events(after, base, &mut differences, &mut issues);
            } else {
                issues.push(problem("/events", "missing_counterfactual_event", format!("no paired observation for `{}`", base.id), "record the paired observation or preserve the coverage gap"));
            }
        }
    }
    let bound_declared = bounds_declared(&differences);
    let outcome = if !issues.is_empty() {
        ForkOutcome::Error
    } else if differences.is_empty() {
        ForkOutcome::Undetermined
    } else if !bound_declared {
        // 没有不确定度界就不能判断「超出噪声」；点估计非零不是可裁决的响应。
        ForkOutcome::Undetermined
    } else if differences.iter().any(is_nonzero) {
        ForkOutcome::MeasuredResponse
    } else {
        ForkOutcome::NoMeasuredDifference
    };
    ForkComparison { fork_event: fork_event.into(), differences, bound_declared, outcome, issues }
}

/// Persistent-response comparison between two immutable realization revisions.
///
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PersistentComparison {
    /// After minus before for fresh observations.
    pub differences: Vec<ValueObservation>,
    /// Every compared difference declared an uncertainty bound.
    ///
    /// `false` ⇒ 至少一条差值没有声明不确定度：结论只能是 `Undetermined`，
    /// 不能把点估计非零读成「测到变化」。
    pub bound_declared: bool,
    /// Function response; it does not identify a learning cause.
    pub outcome: PersistentOutcome,
    /// Evidence failures.
    pub issues: Vec<ValidationIssue>,
}

/// Schema id of [`PersistentComparison`], the output port of
/// `process.compare_persistent`.
pub const SCHEMA_PROCESS_PERSISTENT_COMPARISON: &str = "atlas.process_persistent_comparison/1";

/// Fresh-context realization response states.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PersistentOutcome {
    /// No fresh-context difference beyond the declared uncertainty bound.
    NoMeasuredPersistentChange,
    /// A fresh-context function response was measured beyond its declared bound.
    /// If any compared difference lacks a bound, the outcome is `Undetermined` instead.
    MeasuredPersistentChange,
    /// No common observation supports a response statement.
    Undetermined,
    /// Invalid or incomparable evidence.
    Error,
}

/// Compare matched fresh probes of two realization revisions.
///
/// A temporary masked realization is a valid input, but its result is a
/// realization response, not proof of training-induced persistent cognition.
///
pub fn compare_persistent_change(before: &ProcessBatch, after: &ProcessBatch, fresh_event_ids: &[&str]) -> PersistentComparison {
    let mut issues = Vec::new();
    collect_common_issues(before, after, &mut issues);
    if before.run.realization == after.run.realization {
        issues.push(problem("/run/realization", "same_realization", "before and after have the same immutable realization", "bind two revisions; a repeat baseline is not a before/after comparison"));
    }
    if before.run.coverage.observed_regions != after.run.coverage.observed_regions {
        issues.push(problem("/run/coverage", "scope_mismatch", "fresh probes have different observed regions", "declare a common observed region"));
    }
    for (side, batch) in [("before", before), ("after", after)] {
        if batch.run.meta.get("state_reset") != Some(&Value::Bool(true)) {
            issues.push(problem(&format!("/{side}/run/meta/state_reset"), "state_reset_unverified", "fresh run does not prove state reset", "record a new process with reset state"));
        }
    }
    let ids: BTreeSet<&str> = fresh_event_ids.iter().copied().collect();
    if ids.is_empty() || ids.len() != fresh_event_ids.len() {
        issues.push(problem("/fresh_event_ids", "invalid_scope", "fresh probes must be nonempty and unique", "explicitly declare fresh contexts"));
    }
    let mut differences = Vec::new();
    for id in ids {
        let pair = (before.events.iter().find(|event| event.id == id), after.events.iter().find(|event| event.id == id));
        match pair {
            (Some(base), Some(new)) if base.meta.get("fresh_context") == Some(&Value::Bool(true)) && new.meta.get("fresh_context") == Some(&Value::Bool(true)) => compare_events(new, base, &mut differences, &mut issues),
            (Some(_), Some(_)) => issues.push(problem("/events/meta/fresh_context", "not_fresh", format!("`{id}` is not fresh in both runs"), "reset state and declare fresh_context=true")),
            _ => issues.push(problem("/events", "missing_fresh_probe", format!("`{id}` is missing"), "record matched fresh probes")),
        }
    }
    let bound_declared = bounds_declared(&differences);
    let outcome = if !issues.is_empty() {
        PersistentOutcome::Error
    } else if differences.is_empty() {
        PersistentOutcome::Undetermined
    } else if !bound_declared {
        // 同 fork 比较：缺不确定度界时不能声称测到持久变化。
        PersistentOutcome::Undetermined
    } else if differences.iter().any(is_nonzero) {
        PersistentOutcome::MeasuredPersistentChange
    } else {
        PersistentOutcome::NoMeasuredPersistentChange
    };
    PersistentComparison { differences, bound_declared, outcome, issues }
}

/// Validate both sides and prefix every issue path with its side.
///
fn collect_common_issues(left: &ProcessBatch, right: &ProcessBatch, issues: &mut Vec<ValidationIssue>) {
    for (side, batch) in [("left", left), ("right", right)] {
        issues.extend(batch.validate().issues.into_iter().map(|mut issue| {
            issue.path = format!("/{side}{}", issue.path);
            issue
        }));
    }
}

/// Pair two events by target/frame and subtract matched quantities.
///
fn compare_events(left: &ProcessEvent, right: &ProcessEvent, differences: &mut Vec<ValueObservation>, issues: &mut Vec<ValidationIssue>) {
    if left.target != right.target || left.frame != right.frame {
        issues.push(problem("/events", "frame_or_target_mismatch", "paired observations have different targets or frames", "align the observation target/frame or supply a validated transport; never compare by quantity name alone"));
        return;
    }
    for observation in &right.observations {
        if let Some(other) = left.observations.iter().find(|candidate| candidate.quantity == observation.quantity) {
            match subtract_observations(other, observation) {
                Ok(difference) => differences.push(difference),
                Err(mut found) => issues.append(&mut found),
            }
        } else {
            issues.push(problem("/observations", "missing_counterfactual_observation", format!("missing `{}`", observation.quantity), "record the same quantity or preserve the gap"));
        }
    }
}

/// Subtract one matched observation; incomparable pairs are errors, not zeros.
///
fn subtract_observations(left: &ValueObservation, right: &ValueObservation) -> Result<ValueObservation, Vec<ValidationIssue>> {
    if left.quantity != right.quantity || left.unit != right.unit {
        return Err(vec![problem("/observations", "incomparable", "quantity or unit differs", "add an explicit legal transform; do not silently subtract")]);
    }
    let value = match (&left.value, &right.value) {
        (ValuePayload::Scalar(a), ValuePayload::Scalar(b)) => ValuePayload::Scalar(a - b),
        (ValuePayload::Vector(a), ValuePayload::Vector(b)) if a.len() == b.len() => ValuePayload::Vector(a.iter().zip(b).map(|(x, y)| x - y).collect()),
        (ValuePayload::Vector(_), ValuePayload::Vector(_)) => return Err(vec![problem("/observations/value", "shape_mismatch", "vector lengths differ", "align axes or supply a tensor transform")]),
        _ => return Err(vec![problem("/observations/value", "not_subtractable", "structured or mixed payloads cannot be subtracted", "declare a common observation functional")]),
    };
    // 两个界相加是**最坏情况**的组合（不假设误差独立、也不假设它是标准差）；
    // 任一侧没声明界，差的界就是未知——写 0 会把「不知道噪声底」变成「精确相等」。
    let uncertainty = match (left.uncertainty, right.uncertainty) {
        (Some(a), Some(b)) => Some(a + b),
        _ => None,
    };
    Ok(ValueObservation { quantity: format!("delta.{}", left.quantity), unit: left.unit.clone(), value, uncertainty })
}

/// 每条差值都声明了不确定度界。空差值集视为「没有需要声明的界」。
///
fn bounds_declared(differences: &[ValueObservation]) -> bool {
    differences.iter().all(|item| item.uncertainty.is_some())
}

/// 点估计是否越过其声明的不确定度界。
///
/// 调用方只在 `bound_declared == true` 时才会走到这里；缺界的一律先落到
/// `Undetermined`，**不把缺失折成 0**。
///
fn is_nonzero(observation: &ValueObservation) -> bool {
    let Some(tolerance) = observation.uncertainty else {
        return false;
    };
    match &observation.value {
        ValuePayload::Scalar(value) => value.abs() > tolerance,
        ValuePayload::Vector(values) => values.iter().any(|value| value.abs() > tolerance),
        ValuePayload::Structured(_) => false,
    }
}

/// Build one issue with its unlock condition.
///
fn problem(path: &str, code: &'static str, message: impl Into<String>, unlock: &str) -> ValidationIssue {
    ValidationIssue { path: path.into(), code: code.into(), message: message.into(), unlock: unlock.into() }
}
