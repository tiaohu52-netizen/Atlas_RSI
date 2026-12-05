//! Function candidates derived from unit responses.
//!
//! A candidate is a *response profile*, not a semantic label. This module never
//! infers a function name from activations and never upgrades similarity into
//! "the same function"; intervention evidence is carried as declared refs and
//! every excluded unit stays in `unexplained`.

use std::collections::{BTreeMap, BTreeSet};

use atlas_core::OpenName;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::UnitResult;

/// Function candidate aggregation request.
pub const SCHEMA_FUNCTION_CANDIDATES_REQUEST: &str = "atlas.function_candidates_request/1";
/// One response-profile candidate.
pub const SCHEMA_FUNCTION_CANDIDATE: &str = "atlas.function_candidate/1";
/// Result of a candidate aggregation.
pub const SCHEMA_FUNCTION_CANDIDATES_RESULT: &str = "atlas.function_candidates_result/1";

/// A reference to external intervention evidence for one unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InterventionEvidence {
    /// Unit this evidence belongs to.
    pub unit_id: String,
    /// Opaque evidence locator (for example a `compare_fork` artifact id).
    pub reference: String,
    /// Optional measured effect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<f64>,
    /// Optional declared direction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
}

/// How to group unit responses. The method is an open declaration; unknown
/// methods are explicit errors, not backend gaps and not silently approximated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FunctionGrouping {
    /// `response_direction` / `input_domain` / `region_overlap`.
    pub by: String,
    /// Minimum number of usable units in a group.
    pub min_units: u32,
}

/// The response relationship defining a candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResponseProfile {
    /// Units sharing this profile.
    pub unit_ids: Vec<String>,
    /// Common response sign, when all units agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_response_direction: Option<String>,
    /// Shared input domain, when all units agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_domain_coverage: Option<String>,
    /// Declared intervention evidence refs.
    #[serde(default)]
    pub intervention_evidence: Vec<String>,
}

/// A response-profile candidate. `label` is a human annotation, never identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FunctionCandidate {
    /// Schema id.
    pub schema: String,
    /// Candidate id.
    pub id: String,
    /// Open candidate kind.
    pub kind: OpenName,
    /// Response profile.
    pub response_profile: ResponseProfile,
    /// Known failure domain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_domain: Option<String>,
    /// Observations not explained by the candidate.
    #[serde(default)]
    pub unexplained: Vec<String>,
    /// `open` / `narrowed` / `contradicted`.
    pub status: String,
    /// Optional human label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// Request to aggregate unit responses into candidates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FunctionCandidatesRequest {
    /// Schema id.
    pub schema: String,
    /// Already measured unit results.
    pub unit_results: Vec<UnitResult>,
    /// Declared intervention evidence.
    #[serde(default)]
    pub intervention_evidence: Vec<InterventionEvidence>,
    /// Grouping declaration.
    pub grouping: FunctionGrouping,
}

/// Result of candidate aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FunctionCandidatesResult {
    /// Schema id.
    pub schema: String,
    /// `ok` / `partial` / `undetermined` / `error`.
    pub status: String,
    /// Candidates under the declared grouping.
    #[serde(default)]
    pub candidates: Vec<FunctionCandidate>,
    /// Units excluded from the aggregation and why.
    #[serde(default)]
    pub unexplained: Vec<String>,
    /// Why the result is not ok.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

fn direction(value: f64) -> &'static str {
    if value > 0.0 {
        "positive"
    } else if value < 0.0 {
        "negative"
    } else {
        "zero"
    }
}

fn usable(results: &[UnitResult]) -> Vec<&UnitResult> {
    results
        .iter()
        .filter(|result| result.status == "ok" && result.response.is_some())
        .collect()
}

fn excluded(results: &[UnitResult]) -> Vec<String> {
    results
        .iter()
        .filter(|result| result.status != "ok" || result.response.is_none())
        .map(|result| {
            format!(
                "unit `{}` 未参与：status={} response={}",
                result.unit_id,
                result.status,
                if result.response.is_some() { "present" } else { "missing" }
            )
        })
        .collect()
}

fn shared_direction(group: &[&UnitResult]) -> Option<String> {
    let mut directions = Vec::with_capacity(group.len());
    for result in group {
        let response = result.response.as_ref()?;
        directions.push(direction(response.value));
    }
    let first = *directions.first()?;
    if directions.iter().all(|value| *value == first) {
        Some(first.to_string())
    } else {
        None
    }
}

fn shared_domain(group: &[&UnitResult]) -> Option<String> {
    let mut domains = group
        .iter()
        .map(|result| result.identity.condition.clone());
    let first = domains.next()?;
    if domains.all(|value| value == first) {
        first
    } else {
        None
    }
}

fn group_by_direction<'a>(
    results: &[&'a UnitResult],
) -> Option<Vec<(String, Vec<&'a UnitResult>)>> {
    let mut groups: BTreeMap<String, Vec<&UnitResult>> = BTreeMap::new();
    for result in results {
        let response = result.response.as_ref()?;
        let sign = direction(response.value);
        groups.entry(sign.to_string()).or_default().push(result);
    }
    Some(groups.into_iter().collect())
}

fn group_by_domain<'a>(results: &[&'a UnitResult]) -> Vec<(String, Vec<&'a UnitResult>)> {
    let mut groups: BTreeMap<String, Vec<&UnitResult>> = BTreeMap::new();
    for result in results {
        let domain = result
            .identity
            .condition
            .clone()
            .unwrap_or_else(|| "unknown".to_string());
        groups.entry(domain).or_default().push(result);
    }
    groups.into_iter().collect()
}

fn group_by_region<'a>(results: &[&'a UnitResult]) -> Vec<(String, Vec<&'a UnitResult>)> {
    let mut parent: Vec<usize> = (0..results.len()).collect();
    fn find(parent: &mut [usize], index: usize) -> usize {
        if parent[index] != index {
            parent[index] = find(parent, parent[index]);
        }
        parent[index]
    }
    for left in 0..results.len() {
        for right in (left + 1)..results.len() {
            if results[left]
                .region
                .iter()
                .any(|entity| results[right].region.contains(entity))
            {
                let a = find(&mut parent, left);
                let b = find(&mut parent, right);
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<&UnitResult>> = BTreeMap::new();
    for (index, result) in results.iter().enumerate() {
        let root = find(&mut parent, index);
        groups.entry(root).or_default().push(result);
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(index, (_, group))| (format!("component{index}"), group))
        .collect()
}

fn selected_evidence(
    request: &FunctionCandidatesRequest,
    group: &[&UnitResult],
) -> Vec<String> {
    let ids: BTreeSet<&str> = group.iter().map(|result| result.unit_id.as_str()).collect();
    let mut refs = BTreeSet::new();
    for evidence in &request.intervention_evidence {
        if ids.contains(evidence.unit_id.as_str()) {
            refs.insert(evidence.reference.clone());
        }
    }
    refs.into_iter().collect()
}

fn build_candidate(
    request: &FunctionCandidatesRequest,
    index: usize,
    key: &str,
    group: &[&UnitResult],
) -> FunctionCandidate {
    let mut provenance = Map::new();
    provenance.insert("grouping".into(), Value::String(request.grouping.by.clone()));
    provenance.insert(
        "group_key".into(),
        Value::String(key.to_string()),
    );
    provenance.insert(
        "min_units".into(),
        Value::Number(serde_json::Number::from(request.grouping.min_units)),
    );
    FunctionCandidate {
        schema: SCHEMA_FUNCTION_CANDIDATE.into(),
        id: format!("fc.{}.{}", request.grouping.by, index),
        kind: OpenName::new("response_profile"),
        response_profile: ResponseProfile {
            unit_ids: group
                .iter()
                .map(|result| result.unit_id.clone())
                .collect(),
            shared_response_direction: shared_direction(group),
            input_domain_coverage: shared_domain(group),
            intervention_evidence: selected_evidence(request, group),
        },
        failure_domain: None,
        unexplained: Vec::new(),
        status: "open".into(),
        label: None,
        provenance,
    }
}

/// Aggregate unit results under an explicit grouping. A candidate is never
/// reported as `locally_closed`; only the obligation ledger can express closure.
pub fn function_candidates(request: &FunctionCandidatesRequest) -> FunctionCandidatesResult {
    let mut provenance = Map::new();
    provenance.insert(
        "grouping".into(),
        Value::String(request.grouping.by.clone()),
    );
    provenance.insert(
        "min_units".into(),
        Value::Number(serde_json::Number::from(request.grouping.min_units)),
    );
    let mut result = FunctionCandidatesResult {
        schema: SCHEMA_FUNCTION_CANDIDATES_RESULT.into(),
        status: "undetermined".into(),
        candidates: Vec::new(),
        unexplained: Vec::new(),
        reason: None,
        provenance,
    };
    if request.schema != SCHEMA_FUNCTION_CANDIDATES_REQUEST {
        result.status = "error".into();
        result.reason = Some(format!(
            "schema 必须是 {SCHEMA_FUNCTION_CANDIDATES_REQUEST}，实际是 {}",
            request.schema
        ));
        return result;
    }
    if request.grouping.min_units == 0 {
        result.status = "error".into();
        result.reason = Some("grouping.min_units 必须 >= 1".into());
        return result;
    }
    let mut seen = BTreeSet::new();
    for unit_result in &request.unit_results {
        if !seen.insert(unit_result.unit_id.as_str()) {
            result.status = "error".into();
            result.reason = Some(format!("重复的 unit_result：`{}`", unit_result.unit_id));
            return result;
        }
    }
    let usable = usable(&request.unit_results);
    let excluded = excluded(&request.unit_results);
    result.unexplained = excluded.clone();
    if usable.is_empty() {
        result.status = "undetermined".into();
        result.reason = Some("没有 ok 且带 response 的 unit_result".into());
        return result;
    }
    let groups: Vec<(String, Vec<&UnitResult>)> = match request.grouping.by.as_str() {
        "response_direction" => match group_by_direction(&usable) {
            Some(groups) => groups,
            None => {
                result.status = "undetermined".into();
                result.reason =
                    Some("response_direction 分组缺 response 读数；不能把未测响应当成 0".into());
                return result;
            }
        },
        "input_domain" => group_by_domain(&usable),
        "region_overlap" => group_by_region(&usable),
        other => {
            result.status = "error".into();
            result.reason = Some(format!(
                "unsupported_grouping `{other}`；只支持 response_direction / input_domain / region_overlap；这是目标语义缺口，不是后端缺失"
            ));
            return result;
        }
    };
    let mut candidates = Vec::new();
    for (key, group) in groups {
        if group.len() < request.grouping.min_units as usize {
            continue;
        }
        candidates.push(build_candidate(
            request,
            candidates.len(),
            &key,
            &group,
        ));
    }
    let candidates_empty = candidates.is_empty();
    result.candidates = candidates;
    if candidates_empty {
        result.status = "partial".into();
        result.reason = Some(format!(
            "没有分组达到 grouping.min_units={}",
            request.grouping.min_units
        ));
    } else if !excluded.is_empty() {
        result.status = "partial".into();
        result.reason = Some("部分 unit_result 未参与；已列入 unexplained".into());
    } else {
        result.status = "ok".into();
    }
    result
}
