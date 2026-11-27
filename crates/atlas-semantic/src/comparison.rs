//! Optional consumption of the existing `atlas.comparison/1` implementation.
//!
//! Shared candidate labels do not establish shared identity. The adapter encodes
//! the full pathway, vocabulary, projection, estimator, and variable references
//! before delegating numeric arithmetic to `atlas_compute::verdict`.

use std::collections::BTreeMap;

use atlas_compute::compare::{Comparison, ComparisonOperand, ComparisonProvenance, RelationRef};
use atlas_compute::ValueIdentity;
use atlas_core::{Scope, Unit};
use serde_json::{Map, Value};

use crate::{Repair, SemanticCandidate, SemanticObservation};

/// Convert one candidate into the existing comparison operand contract.
///
/// `witnesses` must resolve reference ids to retained global identities. In
/// particular, a candidate or model name alone is not a comparison witness.
pub fn candidate_operand(
    observation: &SemanticObservation,
    candidate: &SemanticCandidate,
    artifact: impl Into<String>,
    output: impl Into<String>,
    witnesses: BTreeMap<String, String>,
) -> Result<ComparisonOperand, Vec<Repair>> {
    let mut violations = Vec::new();
    if !observation
        .candidates
        .iter()
        .any(|item| item.name == candidate.name)
    {
        violations.push(repair(
            "unknown_candidate",
            "candidate",
            "candidate must belong to the observation",
        ));
    }
    let artifact = artifact.into();
    let output = output.into();
    if artifact.trim().is_empty() || output.trim().is_empty() {
        violations.push(repair(
            "comparison_reference",
            "artifact/output",
            "supply retained artifact and output references",
        ));
    }
    for (name, witness) in &witnesses {
        if witness.trim().is_empty() {
            violations.push(repair(
                "comparison_witness",
                format!("witnesses.{name}"),
                "witness must be a retained global identity",
            ));
        }
    }
    if !violations.is_empty() {
        return Err(violations);
    }
    // 对齐缺失时不能在身份里写空串：那会把「没有共享语义 id」伪装成同一个变量。
    let Some(semantic_id) = observation
        .alignment
        .get(&candidate.name)
        .filter(|id| !id.trim().is_empty())
    else {
        return Err(vec![repair(
            "candidate_alignment",
            format!("alignment.{}", candidate.name),
            "map the candidate to an explicit shared-vocabulary semantic id before comparing",
        )]);
    };
    let pathway = canonical_pathway(observation);
    let mut identity = ValueIdentity::bare(Unit::from_name(&observation.unit));
    identity.quantity = Some("human_semantic_candidate_score".to_string());
    identity.pathway = pathway;
    identity.scope = Scope::NotApplicable;
    identity.estimator = format!(
        "{};projection={};vocabulary={}",
        observation.estimator, observation.provenance.projection, observation.provenance.vocabulary,
    );
    identity.model = Some(observation.provenance.model.clone());
    identity.corpus = Some(observation.provenance.context.clone());
    identity.condition = Some(format!(
        "target={};intermediate={}:{}",
        observation.target_kind, observation.intermediate_level, observation.intermediate_id,
    ));
    identity.variable = Some(format!(
        "{};semantic_id={}",
        canonical_variable(observation),
        semantic_id
    ));
    // All references retained in the open observation are explicit. This adapter
    // does not invent a missing `task`/`frame` or resolve a name by guessing.
    if let Some(task) = observation.meta.get("task").and_then(Value::as_str) {
        identity.task = Some(task.to_string());
    }
    if let Some(frame) = observation.meta.get("frame").and_then(Value::as_str) {
        identity.frame = Some(frame.to_string());
    }
    Ok(ComparisonOperand {
        artifact,
        output,
        identity,
        witnesses,
        // No observation context is carried for a human label score; the
        // declared identity alone decides, and nothing here claims to be an
        // upstream measurement witness.
        context_origin: atlas_compute::ContextOrigin::Unknown,
        measurement_context: None,
        value: Some(candidate.score),
    })
}

/// Delegate to the existing comparison engine; `equal_within_tolerance` is the
/// only currently recomputable relation. Other relations stay undetermined.
pub fn compare_candidates(
    id: impl Into<String>,
    attempted_operation: impl Into<String>,
    relation: RelationRef,
    left: ComparisonOperand,
    right: ComparisonOperand,
) -> Comparison {
    let mut meta = Map::new();
    meta.insert(
        "semantic_boundary".to_string(),
        Value::String(
            "human label comparison only; not hidden-state identity or consciousness".to_string(),
        ),
    );
    meta.insert("derivation".to_string(), Value::String("semantic.compare_candidates".to_string()));
    meta.insert("claim_boundary".to_string(), Value::String("candidate-score-only".to_string()));
    let mut comparison = Comparison::new(
        id.into(),
        attempted_operation.into(),
        left,
        right,
        relation,
        atlas_compute::compare::TransportCandidateStatus::NotRequired,
        atlas_compute::compare::TransportValidationStatus::NotApplicable,
        ComparisonProvenance {
            produced_by: "atlas-semantic::compare_candidates".to_string(),
            argv: vec!["atlas-semantic::compare_candidates".to_string(), relation.relation.clone()],
            generated_at_unix: None,
            meta,
        },
    );
    comparison
        .meta
        .insert("not_causal".to_string(), Value::Bool(true));
    comparison
}

/// Validate comparison witnesses through the existing comparison contract.
pub fn comparison_witness_violations(comparison: &Comparison) -> Vec<Repair> {
    comparison
        .violations()
        .into_iter()
        .map(|message| repair("comparison_contract", "comparison", message))
        .collect()
}

/// 确定性通路编码：按键排序拼接，不依赖序列化失败时的任何兜底。
fn canonical_pathway(observation: &SemanticObservation) -> String {
    canonical_map(&observation.pathway)
}

/// 确定性输入编码；与 pathway 同一口径。
fn canonical_variable(observation: &SemanticObservation) -> String {
    canonical_map(&observation.variable)
}

fn canonical_map(map: &BTreeMap<String, String>) -> String {
    map.iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(";")
}

fn repair(code: impl Into<String>, path: impl Into<String>, unlock: impl Into<String>) -> Repair {
    Repair {
        code: code.into(),
        path: path.into(),
        unlock: unlock.into(),
    }
}
