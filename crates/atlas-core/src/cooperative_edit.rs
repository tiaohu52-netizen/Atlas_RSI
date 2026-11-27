//! Caller-declared data, writable coordinates and acceptance limits for one resident study.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod report;
pub use report::*;

/// Schema of a cooperative edit study accepted by the resident model.
pub const SCHEMA_COOPERATIVE_EDIT_STUDY: &str = "atlas.cooperative_edit_study/1";

/// Bound to a session revision and token boundary by the live request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CooperativeStudy {
    /// Must be `atlas.cooperative_edit_study/1`.
    pub schema: String,
    /// Study identity chosen by the researcher.
    pub id: String,
    /// Origin of the data and experimental conditions.
    pub source: String,
    /// Writable rectangles. All other parameter coordinates are protected.
    pub regions: Vec<EditRegion>,
    /// Fixed fit, validation and optional independent audit observations.
    pub cases: Vec<EditCase>,
    /// Candidate program and factorization controls.
    pub search: EditSearch,
    /// Acceptance criteria in the units of the declared loss.
    pub policy: EditPolicy,
    /// Maximum resources this study may consume.
    pub budget: EditBudget,
    /// Identities of the source artifacts when a reference calculation produced the study.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references: Option<StudyReferences>,
    /// Identity of a multi-round lineage sharing a retained original reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<String>,
    /// Original resident revision for that lineage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_revision: Option<u64>,
}

/// A half-open rectangular slice of an explicitly named weight matrix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditRegion {
    /// Candidate program may refer to this region by ID.
    pub id: String,
    /// Exact named parameter in the resident model.
    pub parameter: String,
    /// Half-open output-row interval.
    pub rows: [usize; 2],
    /// Half-open input-feature interval.
    pub cols: [usize; 2],
}

/// How observations enter fitting and selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CaseSplit {
    /// Build a direction or a protection subspace.
    Fit,
    /// Measure and select candidate programs.
    Validation,
    /// Evaluate the fixed selection on independent observations.
    Audit,
}

/// Behavioral role of a declared trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CaseRole {
    /// Improve the target behavior.
    Goal,
    /// Constrain regressions against the same model before the edit.
    Retain,
}

/// A trajectory observation anchored at an explicit position in a tokenized sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditCase {
    /// Stable observation identity.
    pub id: String,
    /// Partition declared before fitting.
    pub split: CaseSplit,
    /// Goal or protection observation.
    pub role: CaseRole,
    /// Local population whose regression is bounded.
    pub group: String,
    /// Source text in model token coordinates.
    pub input_ids: Vec<u64>,
    /// Inclusive zero-based index of the final token in the conditioning prefix.
    pub position: usize,
    /// Alternative accepted token continuations from this position.
    pub accepted: Vec<Vec<u64>>,
    /// Optional reference distribution aligned to accepted continuations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_weights: Option<Vec<f64>>,
    /// Weight in the declared population.
    pub weight: f64,
}

/// Candidate controls supplied by the caller.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditSearch {
    /// Candidate scale factors applied to the measured directions.
    pub scales: Vec<f64>,
    /// Maximum number of distinct regions in a joint candidate.
    pub max_order: usize,
    /// Maximum update rank per region.
    pub rank: usize,
    /// Relative singular-value cutoff for the protected row span.
    pub relative_cutoff: f64,
    /// Optional compatible read-only Atlas operation that proposes the protected direction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction_operation: Option<String>,
}

/// Declared selection and preservation bands.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditPolicy {
    /// Minimum target improvement.
    pub min_gain: f64,
    /// Largest permitted global regression.
    pub max_global_regression: f64,
    /// Largest permitted regression in any measured group.
    pub max_group_regression: f64,
    /// Largest permitted regression on a retention case.
    pub max_case_regression: f64,
    /// Caller-declared numerical tolerance.
    pub numeric_tolerance: f64,
}

/// Model application and editable-coordinate budgets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditBudget {
    /// Maximum forward calls.
    pub max_forwards: usize,
    /// Maximum backward calls.
    pub max_backwards: usize,
    /// Maximum number of writable weight elements.
    pub max_elements: usize,
    /// Maximum candidate count.
    pub max_candidates: usize,
}

/// Content and coordinate identities of the reference model and corpus.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StudyReferences {
    /// Exact model spec against which the study was materialized.
    pub model: String,
    /// Digest of the base weights.
    pub base_model_digest: String,
    /// Tokenizer identity defining token coordinates.
    pub tokenizer_id: String,
    /// Identity of the source corpus.
    pub corpus_id: String,
    /// Corpus fingerprint from the source references.
    pub corpus_fingerprint: String,
    /// Digest of the actual token stream.
    pub stream_sha256: String,
    /// Digest of the ideal model reference.
    pub ideal_digest: String,
    /// Digest of the ideal trajectory reference.
    pub ideal_traj_digest: String,
}
