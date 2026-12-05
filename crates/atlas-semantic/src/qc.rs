//! Quality-control arithmetic for the semantic projection.
//!
//! These functions only derive and compare declared evidence. They never invent
//! a mass, support count, residual, or pass/fail state: a missing input stays
//! missing (`None` / an explicit repair), and a threshold that was not declared
//! means "not judged", not "passed".

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use crate::{
    Diagnostic, FamilyEvidence, Repair, SemanticEvaluationInput, SemanticMissing,
    SemanticObservation, SemanticStatus,
};

mod dimensions;
use dimensions::*;
pub(crate) use dimensions::{candidate_mass, coverage_sufficiency, normalized_entropy};

/// 七个质量维度；每个维度独立给出状态，互不替代。
pub(crate) fn diagnostics(
    observation: &SemanticObservation,
    input: &SemanticEvaluationInput,
    mean_contrast: &BTreeMap<String, f64>,
    coverage: f64,
    entropy: f64,
    sufficient_coverage: Option<bool>,
) -> Vec<Diagnostic> {
    vec![
        expected_behavior(observation, input),
        replay_deviation(observation, input),
        counterfactual_effect(observation, input),
        structure_share(
            observation,
            input,
            mean_contrast,
            coverage,
            entropy,
            sufficient_coverage,
        ),
        realization_confidence(observation, input),
        training_change(observation, input),
        realization_direction(observation, input),
    ]
}

fn family_coverage(family: &FamilyEvidence) -> Option<f64> {
    if family.member_ids.is_empty() {
        return None;
    }
    let members: BTreeSet<_> = family.member_ids.iter().collect();
    let observed: BTreeSet<_> = family.observed_ids.iter().collect();
    if members.len() != family.member_ids.len()
        || observed.len() != family.observed_ids.len()
        || !observed.is_subset(&members)
    {
        return None;
    }
    Some(observed.len() as f64 / members.len() as f64)
}

/// 聚合状态：Error > NeedsBackend > Partial > 全 Missing > Ok。
pub(crate) fn diagnostics_status(diagnostics: &[Diagnostic]) -> SemanticStatus {
    if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.status == SemanticStatus::Error)
    {
        SemanticStatus::Error
    } else if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.status == SemanticStatus::NeedsBackend)
    {
        SemanticStatus::NeedsBackend
    } else if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.status == SemanticStatus::Partial)
    {
        SemanticStatus::Partial
    } else if diagnostics
        .iter()
        .all(|diagnostic| diagnostic.status == SemanticStatus::Missing)
    {
        SemanticStatus::Missing
    } else {
        SemanticStatus::Ok
    }
}

fn score(observation: &SemanticObservation, name: &str) -> Option<f64> {
    observation
        .candidates
        .iter()
        .find(|candidate| candidate.name == name)
        .map(|candidate| candidate.score)
}

/// 方向已由输入闸限定为 `higher` / `lower`；这里不再为其它字符串发明语义。
pub(crate) fn directed_score(value: f64, direction: &str) -> f64 {
    if direction == "lower" {
        -value
    } else {
        value
    }
}

fn missing_diag(
    key: &str,
    status: SemanticStatus,
    code: impl Into<String>,
    path: impl Into<String>,
    unlock: impl Into<String>,
) -> Diagnostic {
    Diagnostic {
        key: key.to_string(),
        status,
        value: None,
        data: Map::new(),
        missing: vec![missing(code, path, unlock)],
    }
}

fn missing(
    code: impl Into<String>,
    path: impl Into<String>,
    unlock: impl Into<String>,
) -> SemanticMissing {
    SemanticMissing {
        code: code.into(),
        path: path.into(),
        unlock: unlock.into(),
    }
}

fn diag(key: &str, value: Option<f64>, data: Value) -> Diagnostic {
    Diagnostic {
        key: key.to_string(),
        status: SemanticStatus::Ok,
        value,
        data: data.as_object().cloned().unwrap_or_default(),
        missing: Vec::new(),
    }
}

pub(crate) fn repair(
    code: impl Into<String>,
    path: impl Into<String>,
    unlock: impl Into<String>,
) -> Repair {
    Repair {
        code: code.into(),
        path: path.into(),
        unlock: unlock.into(),
    }
}
