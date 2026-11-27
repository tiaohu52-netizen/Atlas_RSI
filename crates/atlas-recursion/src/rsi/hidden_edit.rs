//! Direct weight editing against the original model's loop-exit trajectory.
use atlas_core::cooperative_patch::CooperativePatch;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const REPORT: &str = "atlas.loop_weight_edit/1";
pub const FOOTPRINT: &str = "atlas.loop_footprint/1";

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct VisitResponse {
    pub layer: usize,
    pub visit: usize,
    pub positions: usize,
    pub changed_positions: usize,
    pub relative_l2: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Footprint {
    pub schema: String,
    pub model: String,
    pub root_digest: String,
    pub seed_digest: String,
    pub child_digest: String,
    pub contexts: Vec<Value>,
    pub seed: Value,
    pub child: Value,
    pub decision: Value,
    pub seed_to_child: Vec<VisitResponse>,
    pub root_to_child: Vec<VisitResponse>,
    pub forwards: usize,
    pub output_head_calls: usize,
    pub emitted_tokens: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub id: String,
    pub split: String,
    pub group: String,
    pub document_sha256: String,
    pub character_offset: usize,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<usize>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Campaign {
    /// Cumulative patch against the original unedited teacher.
    pub initial_patch: CooperativePatch,
    pub initial_model_digest: String,
    pub max_regions: usize,
    pub design_drift_fraction: f64,
    pub dual_sweeps: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<SourceIdentity>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub adaptive_calibration: bool,
    /// Frozen original-relative direction from an earlier experiment, kept separate from the incumbent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recalibrate: Option<FrozenDirection>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrozenDirection {
    pub patch: CooperativePatch,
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
pub struct MeasuredScale {
    pub fraction: f64,
    pub state_digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceIdentity {
    pub id: String,
    pub document_sha256: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Study {
    pub model: String,
    pub device: String,
    pub contexts: Vec<Context>,
    pub input_tokens: usize,
    pub shortlist: usize,
    pub rounds: usize,
    pub rank: usize,
    pub relative_radius: f64,
    pub max_elements: usize,
    pub max_final_drift: f64,
    pub min_gap_reduction: f64,
    pub fingerprint_chunk_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign: Option<Campaign>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Report {
    pub schema: String,
    pub model: String,
    pub frame: Value,
    pub reference: String,
    pub base_digest: String,
    pub final_model_digest: String,
    pub contexts: Vec<Value>,
    pub initial_validation: Value,
    pub screen: Value,
    pub rounds: Vec<Value>,
    pub audit: Option<Value>,
    pub status: String,
    pub patch: Option<CooperativePatch>,
    pub inverse_patch: Option<CooperativePatch>,
    pub forwards: usize,
    pub backwards: usize,
    pub output_head_calls: usize,
    pub emitted_tokens: usize,
    pub one_model_instance: bool,
    pub final_revision: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign: Option<Value>,
}
