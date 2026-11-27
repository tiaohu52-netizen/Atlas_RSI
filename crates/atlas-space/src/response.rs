//! Open L1 response observations across parameter, activation, architecture, and future spaces.

mod contrast;
mod evidence;
mod validate;

pub use contrast::*;
pub use evidence::*;

use atlas_core::open_enum;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Schema id for a response batch.
pub const SCHEMA_RESPONSE: &str = "atlas.response/1";

open_enum! {
    /// Execution state of a declared baseline or measurement.
    pub enum ResponseStatus {
        /// All required values and references are present.
        Ready => "ready",
        /// Some measured values are present and the remaining gap is explicit.
        Partial => "partial",
        /// The referenced object or value was not provided.
        Missing => "missing",
        /// The definition is present but no capable backend has executed it.
        NeedsBackend => "needs_backend",
        /// The available evidence does not identify a unique result.
        Undetermined => "undetermined",
        /// Execution failed with an explicit reason.
        Error => "error",
    }
}

/// Model identity for a response batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseModel {
    /// Real architecture name, kept open.
    pub architecture: String,
    /// Immutable model revision when available.
    pub revision: String,
    /// Model source or local snapshot.
    pub source: String,
    /// Revision or weight digest.
    pub digest: String,
    /// Additional model facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Task functional used to observe the function realization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseTask {
    /// Objective or observable being measured.
    pub objective: String,
    /// Exact scored positions or intervention anchor.
    pub anchor: String,
    /// Aggregation rule across texts and positions.
    pub reduction: String,
    /// Output probe used for function-level measurements.
    pub output_probe: String,
    /// Measured quantity names.
    pub metrics: Vec<String>,
    /// Unit shared by NLL and KL observations.
    pub unit: String,
    /// Additional task facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Execution and numerical conditions for a response batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseCondition {
    /// Model parameter dtype.
    pub dtype: String,
    /// Actual execution device.
    pub device: String,
    /// Direction and experiment seed.
    pub seed: u64,
    /// Dtype used for log-probabilities and reductions.
    pub log_prob_dtype: String,
    /// Exact scope of repeated-forward uncertainty.
    pub repeat_noise_scope: String,
    /// Policy for negative KL values caused by numerical effects.
    pub negative_kl_policy: String,
    /// Additional condition facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One row that actually entered an observation.
///
/// Same source caliber as the worker's `caliber.extra.samples_per_pathway`:
/// the row index plus a digest of the exact token ids. A digest is a one-sided
/// declaration, not a proof of the corpus identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseSample {
    /// Zero-based row index inside the declared corpus.
    pub index: u64,
    /// Digest of the token ids that entered this reading, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_sha256: Option<String>,
    /// Digest of the actual input, targets, position mask and segment data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_sha256: Option<String>,
}

/// Observation facets of one reading.
///
/// These fields have no source in `atlas.response/1` unless the producer writes
/// them: `samples` / `eval_pos` / `invocation` / `phase` / `cache_position` are
/// written by the worker's measure or generate path, `dtype` / `device` mirror
/// the executor facets the bundle records (`source_dtype`, `device`).
///
/// Every field is optional on purpose. **Absent is not "the same"**: a missing
/// facet reaches `atlas.compute compare` as `null`, where it can only stop a
/// conclusion (`undetermined`), never support one. Nothing here is defaulted,
/// because a default would turn "not provided" into "provided and equal".
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseObservation {
    /// Algorithm used to compute each sample's batch digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_identity: Option<String>,
    /// Rows that actually entered the reading.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<ResponseSample>>,
    /// Output positions that were scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_pos: Option<Vec<u64>>,
    /// Call index for a repeated invocation at the same position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invocation: Option<u64>,
    /// Generation phase this reading belongs to (`prefill` / `decode`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// KV-cache position of this reading, when a cache was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_position: Option<u64>,
    /// Numerical dtype the reading was produced in (worker `source_dtype`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// Execution device the reading was produced on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

impl ResponseObservation {
    /// Whether any facet was recorded at all.
    ///
    /// An empty block records nothing, so it must not be counted as a
    /// declaration: `{}` and "no block" mean the same thing here (unknown).
    pub fn has_facets(&self) -> bool {
        self.batch_identity.is_some()
            || self.samples.is_some()
            || self.eval_pos.is_some()
            || self.invocation.is_some()
            || self.phase.is_some()
            || self.cache_position.is_some()
            || self.dtype.is_some()
            || self.device.is_some()
    }
}

/// A typed space on which an intervention can act.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseSpace {
    /// Unique space id.
    pub id: String,
    /// Open space kind such as activation, parameter, or architecture.
    pub kind: String,
    /// Grounded module, tensor, graph, or future target.
    pub target: String,
    /// Coordinate frame identity.
    pub frame: String,
    /// Ordered transforms applied to the native target.
    #[serde(default)]
    pub transforms: Vec<String>,
    /// Optional target digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Additional space facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// A direction or other reusable intervention definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseDirection {
    /// Unique direction id.
    pub id: String,
    /// Space in which this direction is defined.
    pub space: String,
    /// Open direction kind; unknown kinds remain valid.
    pub kind: String,
    /// Complete mathematical definition.
    pub definition: String,
    /// Data split on which the definition was constructed.
    pub definition_split: String,
    /// Coordinate frame identity.
    pub frame: String,
    /// Ordered construction transforms.
    #[serde(default)]
    pub transforms: Vec<String>,
    /// Direction payload digest.
    pub digest: String,
    /// Construction seed.
    pub seed: u64,
    /// Norm in the applied dtype when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm: Option<f64>,
    /// Dot product with the task direction when defined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dot_with_task: Option<f64>,
    /// Additional direction facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Corpus identity attached to one baseline split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseCorpus {
    /// Corpus or prompt source.
    pub source: String,
    /// Corpus content digest.
    pub digest: String,
    /// Number of equally weighted texts.
    pub rows: u64,
    /// Digest of the exact token ids.
    pub token_ids_digest: String,
    /// Scored causal positions.
    #[serde(default)]
    pub positions: Vec<u64>,
    /// Scored target token ids.
    #[serde(default)]
    pub target_token_ids: Vec<u64>,
    /// Additional corpus facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Per-text baseline and repeated-forward values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseBaselineText {
    /// Zero-based text index.
    pub index: usize,
    /// First baseline NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Repeated baseline NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_nll: Option<f64>,
    /// Absolute repeated NLL difference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll_abs_noise: Option<f64>,
    /// KL from first to repeated baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_base_to_repeat: Option<f64>,
    /// KL from repeated to first baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_repeat_to_base: Option<f64>,
}

/// Repeated baseline evidence and its limited uncertainty scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseRepeat {
    /// Repeated mean NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Mean absolute repeated NLL difference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll_abs_noise: Option<f64>,
    /// Mean KL from first to repeated baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_base_to_repeat: Option<f64>,
    /// Mean KL from repeated to first baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_repeat_to_base: Option<f64>,
    /// Per-text repeated values.
    #[serde(default)]
    pub per_text: Vec<ResponseBaselineText>,
}

/// Baseline reference for one corpus split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseBaseline {
    /// Unique baseline id.
    pub id: String,
    /// Split name, kept open.
    pub split: String,
    /// Exact measured corpus.
    pub corpus: ResponseCorpus,
    /// Baseline execution state.
    pub status: ResponseStatus,
    /// Gap or failure reason for non-ready states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Mean baseline NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Repeated-forward evidence; absent is not zero uncertainty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat: Option<ResponseRepeat>,
    /// Additional baseline facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Measured L1 values; derived deltas are deliberately absent.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseValues {
    /// Mean intervention NLL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Mean NLL of the referenced baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_nll: Option<f64>,
    /// KL from baseline to intervention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_base_to_intervention: Option<f64>,
    /// KL from intervention to baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_intervention_to_base: Option<f64>,
    /// L2 norm of the log-probability change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_logprob_l2: Option<f64>,
}

impl ResponseValues {
    fn any(&self) -> bool {
        self.nll.is_some()
            || self.baseline_nll.is_some()
            || self.kl_base_to_intervention.is_some()
            || self.kl_intervention_to_base.is_some()
            || self.delta_logprob_l2.is_some()
    }

    fn complete(&self) -> bool {
        self.nll.is_some()
            && self.baseline_nll.is_some()
            && self.kl_base_to_intervention.is_some()
            && self.kl_intervention_to_base.is_some()
            && self.delta_logprob_l2.is_some()
    }
}

/// Per-text L1 values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseTextValues {
    /// Zero-based text index.
    pub index: usize,
    /// Values for this text.
    #[serde(flatten)]
    pub values: ResponseValues,
}

/// Imported L2 estimate, kept distinct from L1 measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LinearizedEstimate {
    /// Predicted NLL change.
    pub value: f64,
    /// Formula used to produce the estimate.
    pub formula: String,
    /// Grounded source of the estimate.
    pub source: String,
}

/// Numerical diagnostics that must not be hidden by clamping.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseNumericalDiagnostics {
    /// Text indices with negative forward KL.
    #[serde(default)]
    pub negative_forward_kl_texts: Vec<usize>,
    /// Text indices with negative reverse KL.
    #[serde(default)]
    pub negative_reverse_kl_texts: Vec<usize>,
    /// Whether a backend reported non-finite values.
    #[serde(default)]
    pub nonfinite: bool,
}

/// One intervention response observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseMeasurement {
    /// Unique measurement id.
    pub id: String,
    /// Referenced baseline id.
    pub baseline: String,
    /// Measured split.
    pub split: String,
    /// Intervened space id.
    pub space: String,
    /// Optional direction id for non-directional interventions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    /// Optional relative amplitude.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// Optional step sign.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign: Option<i8>,
    /// Execution state.
    pub status: ResponseStatus,
    /// Gap or failure reason for non-ready states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// L1 values for this measurement.
    #[serde(flatten)]
    pub values: ResponseValues,
    /// Optional L2 linearized estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linearized: Option<LinearizedEstimate>,
    /// Per-text L1 values.
    #[serde(default)]
    pub per_text: Vec<ResponseTextValues>,
    /// Numerical diagnostics.
    #[serde(default)]
    pub numerical_diagnostics: ResponseNumericalDiagnostics,
    /// Open intervention parameters and additional facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Reproducibility evidence for a response batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseProvenance {
    /// Measurement entry point.
    pub script: String,
    /// Measurement source digest when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_digest: Option<String>,
    /// Complete executable and argument vector.
    #[serde(default)]
    pub argv: Vec<String>,
    /// Creation timestamp.
    pub created_at: String,
    /// Raw event stream digest when events exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events_digest: Option<String>,
    /// Direction payload digest when directions exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directions_digest: Option<String>,
    /// Total measured forward count, including baselines and gradients.
    pub forward_count: u64,
    /// Exact restoration result for executed parameter interventions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_restored: Option<bool>,
    /// Additional provenance facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// A complete open batch of function-realization responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseBatch {
    /// Schema id.
    #[serde(default = "default_schema")]
    pub schema: String,
    /// Unique batch id.
    pub id: String,
    /// Model realization identity.
    pub model: ResponseModel,
    /// Task functional.
    pub task: ResponseTask,
    /// Execution and numerical condition.
    pub condition: ResponseCondition,
    /// Intervenable spaces.
    #[serde(default)]
    pub spaces: Vec<ResponseSpace>,
    /// Reusable direction definitions.
    #[serde(default)]
    pub directions: Vec<ResponseDirection>,
    /// Baseline references.
    #[serde(default)]
    pub baselines: Vec<ResponseBaseline>,
    /// Response measurements or unexecuted declarations.
    #[serde(default)]
    pub measurements: Vec<ResponseMeasurement>,
    /// Observation facets shared by every reading of this batch.
    ///
    /// Optional and absent by default: a batch that does not record where its
    /// numbers came from must not look like one that recorded "the same
    /// conditions as the other side". Downstream consumers keep every missing
    /// facet as `null` (see [`ResponseObservation`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<ResponseObservation>,
    /// Reproducibility evidence.
    pub provenance: ResponseProvenance,
    /// Additional batch facts.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn default_schema() -> String {
    SCHEMA_RESPONSE.to_string()
}

/// Response JSON parsing error.
#[derive(Debug, thiserror::Error)]
pub enum ResponseError {
    /// Invalid response JSON.
    #[error("response artifact is not a valid contract: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests;
