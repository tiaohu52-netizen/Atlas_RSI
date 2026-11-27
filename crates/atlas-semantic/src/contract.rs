//! Open observation contracts. Scores describe shared human labels, not hidden states.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::SCHEMA_SEMANTIC_RUN;

/// External source identity for a deterministic fixture or a real replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticProvenance {
    /// Backend implementation identity.
    pub recorder: String,
    /// Backend artifact identity, not an inferred model identity.
    pub model: String,
    /// External prompt or corpus identity.
    pub context: String,
    /// Frozen projection rule identity and version.
    pub projection: String,
    /// Materialization or replay identity.
    pub execution_id: String,
    /// Human vocabulary identity and version.
    pub vocabulary: String,
    /// Original external event/step reference; no Rust ordering is inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_ref: Option<String>,
    /// Additional open provenance.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Identity facets required before comparing external evidence with an observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticIdentity {
    /// Exact JSON encoding of the observation pathway selector.
    pub pathway: String,
    /// Exact JSON encoding of the observation variable selector.
    pub variable: String,
    /// Backend artifact identity the signal was measured from.
    pub model: String,
    /// External prompt or corpus identity the signal was measured under.
    pub context: String,
    /// Score unit.
    pub unit: String,
    /// Score estimator.
    pub estimator: String,
    /// Shared human vocabulary version.
    pub vocabulary: String,
    /// Intermediate signal level.
    pub intermediate_level: String,
    /// Intermediate signal id.
    pub intermediate_id: String,
}

/// A candidate in an explicitly versioned human vocabulary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticCandidate {
    /// External candidate name, retained verbatim.
    pub name: String,
    /// Finite semantic-candidate score; may be negative.
    pub score: f64,
    /// Optional disjoint full-vocabulary probability mass in [0, 1].
    /// This is not derived from the score and is not a softmax invented by Rust.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability_mass: Option<f64>,
    /// Individual source measurements may intentionally overlap across candidates.
    #[serde(default)]
    pub support_refs: Vec<String>,
    /// Open candidate metadata, never a closed ontology of cognition.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// A directional relation declared within the shared candidate vocabulary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CandidateContrast {
    /// Open contrast kind.
    pub kind: String,
    /// Existing candidate on the left.
    pub left: String,
    /// Existing candidate on the right.
    pub right: String,
    /// Optional externally assigned common meaning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_meaning: Option<String>,
    /// Open vocabulary facets.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Candidate scores aligned to one intermediate signal, input and support rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticObservation {
    /// External execution event / measurement id.
    pub id: String,
    /// Full or partial external path selector.
    pub pathway: BTreeMap<String, String>,
    /// Subject/input coordinate.
    pub variable: BTreeMap<String, String>,
    /// Explicit L0/L1/L2/L3 coordinate for the intermediate signal.
    pub intermediate_level: String,
    /// Intermediate signal source within the declared pathway.
    pub intermediate_id: String,
    /// External support sample count.
    pub support_n: u64,
    /// Common unit for candidate scores.
    pub unit: String,
    /// External score estimator identity.
    pub estimator: String,
    /// Common ranking convention for candidate scores (`higher` or `lower`).
    pub direction: String,
    /// Mass semantics. P0 arithmetic recognizes `exclusive_full_vocabulary`.
    pub mass_kind: String,
    /// The measurement basis for support and uncertainty.
    pub basis: String,
    /// Source measurement identities, if retained by the backend.
    #[serde(default)]
    pub sample_refs: Vec<String>,
    /// Must be `shared_human_label` for this P0.
    pub target_kind: String,
    /// Explicit cross-candidate identity mapping; names alone are not alignment.
    #[serde(default)]
    pub alignment: BTreeMap<String, String>,
    /// Candidates observed under the same support rule.
    pub candidates: Vec<SemanticCandidate>,
    /// Directional contrasts declared under that rule.
    #[serde(default)]
    pub contrasts: Vec<CandidateContrast>,
    /// External measurement provenance.
    pub provenance: SemanticProvenance,
    /// Open observation metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl SemanticObservation {
    /// The identity that replay, counterfactual and baseline evidence must echo.
    ///
    /// `execution_id` is deliberately not an identity facet: a replay or
    /// counterfactual is another execution by definition. `model` and `context`
    /// are: the same labels measured on another model or prompt are a different
    /// quantity, not another observation of this one.
    pub fn identity(&self) -> SemanticIdentity {
        SemanticIdentity {
            pathway: canonical_map(&self.pathway),
            variable: canonical_map(&self.variable),
            model: self.provenance.model.clone(),
            context: self.provenance.context.clone(),
            unit: self.unit.clone(),
            estimator: self.estimator.clone(),
            vocabulary: self.provenance.vocabulary.clone(),
            intermediate_level: self.intermediate_level.clone(),
            intermediate_id: self.intermediate_id.clone(),
        }
    }
}

/// 确定性编码：BTreeMap 已按键排序，直接拼 `k=v;k=v`。
///
/// 不用 `serde_json::to_string` + 兜底 `"{}"`：兜底会把两个不同的选择器
/// 悄悄折成同一个身份字符串。
fn canonical_map(map: &BTreeMap<String, String>) -> String {
    map.iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join(";")
}

/// Input observations, deliberately independent from process execution authority.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SemanticRun {
    /// Contract version.
    pub schema: String,
    /// External run id.
    pub run_id: String,
    /// Projection declaration, not an Atlas registry entry.
    pub projection: SemanticProvenance,
    /// Deterministic observation order.
    pub observations: Vec<SemanticObservation>,
    /// Open run metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl SemanticRun {
    /// Construct a run using the current prototype contract version.
    pub fn new(
        run_id: impl Into<String>,
        projection: SemanticProvenance,
        observations: Vec<SemanticObservation>,
    ) -> Self {
        Self {
            schema: SCHEMA_SEMANTIC_RUN.to_string(),
            run_id: run_id.into(),
            projection,
            observations,
            meta: Map::new(),
        }
    }
}