//! Direct weight editing against the original model's loop-exit trajectory.
use atlas_core::cooperative_patch::CooperativePatch;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Schema id of the weight-edit report.
pub const REPORT: &str = "atlas.loop_weight_edit/1";
/// Schema id of the visit-level footprint report.
pub const FOOTPRINT: &str = "atlas.loop_footprint/1";

#[derive(Serialize, Deserialize, JsonSchema)]
/// Response of one transformer layer at one visit of the loop trajectory.
pub struct VisitResponse {
    /// Layer index the response was measured at, counted from the model input.
    pub layer: usize,
    /// Visit index within the trajectory; zero is the first pass.
    pub visit: usize,
    /// Number of token positions the visit scored.
    pub positions: usize,
    /// Positions whose activation changed.
    pub changed_positions: usize,
    /// Relative L2 difference of the layer output against the state the trace starts from.
    pub relative_l2: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Visit-level trace of a direct weight edit, from the original model through its seed to the measured child.
pub struct Footprint {
    /// Schema id this footprint is written under; equals FOOTPRINT.
    pub schema: String,
    /// Model identity the edit was applied to.
    pub model: String,
    /// Digest of the original unedited model.
    pub root_digest: String,
    /// Digest of the seed state the edit was derived from.
    pub seed_digest: String,
    /// Digest of the edited child state the trace ends at.
    pub child_digest: String,
    /// Evaluation contexts the trace covers, one row per context.
    pub contexts: Vec<Value>,
    /// Seed side of the comparison, as measured.
    pub seed: Value,
    /// Child side of the comparison, as measured.
    pub child: Value,
    /// Decision taken from the seed-to-child measurements.
    pub decision: Value,
    /// Visit responses between the seed state and the child.
    pub seed_to_child: Vec<VisitResponse>,
    /// Visit responses between the original model and the child.
    pub root_to_child: Vec<VisitResponse>,
    /// Decoder forward passes charged to this trace.
    pub forwards: usize,
    /// Output-head calls charged to this trace.
    pub output_head_calls: usize,
    /// Tokens emitted while measuring the trace.
    pub emitted_tokens: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// One evaluation context of the weight-edit study.
pub struct Context {
    /// Context identity, unique within the study.
    pub id: String,
    /// Split the context belongs to; the screen and validation splits stay disjoint.
    pub split: String,
    /// Grouping key that keeps related contexts on the same side of a split.
    pub group: String,
    /// Digest of the document the context was cut from.
    pub document_sha256: String,
    /// Character offset of the context inside its document.
    pub character_offset: usize,
    /// Context text that is fed to the model.
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Declared input length in tokens; absent when the caller leaves it to the tokenizer.
    pub input_tokens: Option<usize>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Multi-round campaign description carried alongside the study.
pub struct Campaign {
    /// Cumulative patch against the original unedited teacher.
    pub initial_patch: CooperativePatch,
    /// Digest of the model the campaign started from.
    pub initial_model_digest: String,
    /// Largest number of parameter regions one round may edit.
    pub max_regions: usize,
    /// Fraction of the initial drift the design is allowed to consume.
    pub design_drift_fraction: f64,
    /// Dual coordinate sweeps granted to each joint solve.
    pub dual_sweeps: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    /// Source identities already used, kept so evaluation sources stay disjoint.
    pub history: Vec<SourceIdentity>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    /// Whether a round may re-derive its calibration from measured drift.
    pub adaptive_calibration: bool,
    /// Frozen original-relative direction from an earlier experiment, kept separate from the incumbent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recalibrate: Option<FrozenDirection>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Frozen original-relative direction kept from an earlier experiment.
pub struct FrozenDirection {
    /// Cumulative patch that realises the frozen direction.
    pub patch: CooperativePatch,
    /// Digest of the model the direction was frozen against.
    pub model_digest: String,
    /// Replay one physically measured scale while checking its rounded, root-relative state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_scale: Option<MeasuredScale>,
    /// Refit relative coefficients across depths, with previously measured limiting cases first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limiting_contexts: Vec<String>,
    /// At a measured failing state, locate fresh blocks using the gradient of final-exit drift.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub repair_gradients: bool,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// A physically measured scale together with the state it was measured at.
pub struct MeasuredScale {
    /// Scale fraction applied to the frozen direction.
    pub fraction: f64,
    /// Digest of the state the scale was measured at.
    pub state_digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Identity of an evaluation source, kept stable across rounds.
pub struct SourceIdentity {
    /// Source identity, unique within the study.
    pub id: String,
    /// Digest of the source document.
    pub document_sha256: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Declared search budget and evaluation inputs of one weight-edit study.
pub struct Study {
    /// Model identity the study edits.
    pub model: String,
    /// Device the study runs on.
    pub device: String,
    /// Evaluation contexts, each tagged with its split and group.
    pub contexts: Vec<Context>,
    /// Input length in tokens applied to every context.
    pub input_tokens: usize,
    /// Number of candidate regions that survive the screen.
    pub shortlist: usize,
    /// Upper bound on executed edit rounds.
    pub rounds: usize,
    /// Rank of the low-rank edit basis.
    pub rank: usize,
    /// Radius of the edit ball, relative to the region norm.
    pub relative_radius: f64,
    /// Largest number of coefficients one round may change.
    pub max_elements: usize,
    /// Largest final-exit drift a round may leave behind.
    pub max_final_drift: f64,
    /// Smallest loop-exit gap reduction a round must deliver.
    pub min_gap_reduction: f64,
    /// Chunk size used when fingerprinting a model file.
    pub fingerprint_chunk_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Campaign carried with the study; absent when the study runs a single pass.
    pub campaign: Option<Campaign>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Measured weight-edit report for one study, with its rounds, audit and final patch.
pub struct Report {
    /// Schema id this report is written under; equals REPORT.
    pub schema: String,
    /// Model identity the report applies to.
    pub model: String,
    /// Declared frame the edit was expressed in.
    pub frame: Value,
    /// Digest of the state the first round compared against.
    pub reference: String,
    /// Digest of the unedited base model.
    pub base_digest: String,
    /// Digest of the model as it stands after the last round.
    pub final_model_digest: String,
    /// Per-context measurements.
    pub contexts: Vec<Value>,
    /// Validation taken before any edit, used as the comparison floor.
    pub initial_validation: Value,
    /// Screen that shortlisted the regions to edit.
    pub screen: Value,
    /// One row per executed round.
    pub rounds: Vec<Value>,
    /// Audit of the final state; absent when no audit was requested.
    pub audit: Option<Value>,
    /// Outcome word for the study.
    pub status: String,
    /// Cumulative patch actually applied; absent when the study applied none.
    pub patch: Option<CooperativePatch>,
    /// Patch that undoes the cumulative edit; absent when no patch was applied.
    pub inverse_patch: Option<CooperativePatch>,
    /// Decoder forward passes charged to the study.
    pub forwards: usize,
    /// Backward passes charged to the study.
    pub backwards: usize,
    /// Output-head calls charged to the study.
    pub output_head_calls: usize,
    /// Tokens emitted while measuring the study.
    pub emitted_tokens: usize,
    /// Whether the whole study ran on a single model instance.
    pub one_model_instance: bool,
    /// Revision counter of the final state.
    pub final_revision: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Campaign result as measured; absent when the study ran without a campaign.
    pub campaign: Option<Value>,
}
