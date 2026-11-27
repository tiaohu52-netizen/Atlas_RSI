//! Transport contract for a measured resident study. Scientific operation receipts
//! keep their own versioned schemas inside the study report.

use super::{CooperativeStudy, EditRegion};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Source of the typed output of a persistent live cooperate step.
pub const SCHEMA_COOPERATIVE_EDIT_REPORT: &str = "atlas.cooperative_edit_report/1";

/// Outcome of measuring candidate programs at a fixed resident boundary.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CooperativeReport {
    /// Report schema identifier.
    pub schema: String,
    /// Study identity.
    pub study_id: String,
    /// Final eligibility after the requested validation and audit.
    pub status: StudyStatus,
    /// Selected candidate after all required gates.
    pub selected: Option<String>,
    /// Adoptable content digest at this exact session boundary.
    pub proposal: Option<String>,
    /// SHA-256 of the measured report before the proposal and report digest were attached.
    pub report_digest: String,
    /// Original declared study as measured.
    pub study: CooperativeStudy,
    /// All local validation measurements and the selection decision.
    pub validation: DecisionPanel,
    /// Independent audit of the previously fixed candidate.
    pub audit: Option<DecisionPanel>,
    /// Decision relative to the starting revision in a multi-round study.
    pub original_validation: Option<DecisionPanel>,
    /// Selection among candidates passing both current and original retention bands.
    pub intersection_selection: Option<DecisionPanel>,
    /// Named programs actually measured on this resident model.
    pub candidates: BTreeMap<String, MeasuredProgram>,
    /// Work actually performed by the model.
    pub counters: StudyCounters,
    /// Bound source model and resident session.
    pub provenance: StudyProvenance,
    /// Operator inputs for validation and audit.
    pub measurements: BTreeMap<String, Value>,
    /// Region-keyed measurement and direction receipts.
    pub directions: BTreeMap<String, Value>,
    /// Real per-panel model observations.
    pub observations: BTreeMap<String, Value>,
}

/// Eligibility for an explicitly requested write.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum StudyStatus {
    /// All required gates passed.
    Eligible,
    /// The study has no adoptable program.
    Rejected,
}

/// Public decision and case-aligned evidence from the scientific operator.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DecisionPanel {
    /// Schema identifier of the scientific decision.
    pub schema: String,
    /// Candidate chosen by this panel, if any.
    pub selected: Option<String>,
    /// One measured row per candidate.
    pub candidates: Vec<DecisionRow>,
}

/// Measured validation or audit row; loss quantities are in nats.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DecisionRow {
    /// Candidate identifier.
    pub id: String,
    /// All declared gates passed on this panel.
    pub eligible: bool,
    /// Goal loss improvement.
    pub gain: f64,
    /// Change in weighted population loss.
    pub global_regression: f64,
    /// Largest group loss regression.
    pub worst_group_regression: f64,
    /// Largest individual retention-case regression.
    pub worst_retention: f64,
    /// Recorded violations of the declared policy.
    pub reasons: Vec<String>,
}

/// Region addresses and measured, storage-precision program.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MeasuredProgram {
    /// Region IDs used together.
    pub regions: Vec<String>,
    /// Scale applied to the direction.
    pub scale: f64,
    /// Exact digests of the participating parameter rectangles.
    pub edits: Vec<RegionReceipt>,
}

/// One measured weighted update of the declared region.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RegionReceipt {
    /// Named address within the study.
    #[serde(flatten)]
    pub region: EditRegion,
    /// Operation applied during the trial.
    pub op: String,
    /// Real pre-write digest.
    pub before_digest: String,
    /// Real post-write digest.
    pub after_digest: String,
    /// Actual parameter storage dtype.
    pub dtype: String,
    /// Number of edited elements.
    pub numel: u64,
}

/// Counts measured by the executing model backend.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StudyCounters {
    /// Actual model forwards.
    pub forwards: usize,
    /// Actual backward calls.
    pub backwards: usize,
    /// Actual candidates evaluated on validation.
    pub candidates: usize,
    /// Number of elements in the declared regions.
    pub editable_elements: usize,
    /// Shared-prefix evaluations reused by the backend.
    pub shared_prefixes: usize,
}

/// Parent model and exact generation boundary from which the measurements came.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StudyProvenance {
    /// Resident model spec.
    pub model: String,
    /// Original adapted weights digest when available.
    pub base_model_digest: Option<String>,
    /// Resident session ID.
    pub session: String,
    /// Parent weights revision.
    pub revision: u64,
    /// Number of tokens generated before the trial.
    pub position: u64,
    /// Digest of the generation prefix at measurement.
    pub generation_prefix: String,
    /// Digest of the complete study.
    pub study_digest: String,
    /// Caller-declared origin of the experimental data.
    pub source: String,
}
