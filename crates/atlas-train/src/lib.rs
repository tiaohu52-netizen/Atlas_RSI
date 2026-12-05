//! Atlas-native training measurements, inference, metrics, and replay receipts.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use serde::Serialize;

mod benchmark;
mod chapter;
mod control;
mod direction_map;
mod inference;
mod metrics;
mod nll;
mod ranking;
mod observation;
mod receipt;
mod sample_size;
pub mod schema;
mod types;

pub use control::{
    TrainPlan, TrainingAudit, TrainingAuditCheck, TrainingBaseline, TrainingBaselineRequest,
    TrainingEvaluation, TrainingExperiment, TrainingExperimentRequest, TrainingGate, TrainingHead,
    TrainingPromotion, TrainingRejection, TrainingRunReceipt, TrainingRunRequest, TrainingStatus, SCHEMA_TRAIN_PLAN,
    SCHEMA_TRAINING_EVALUATION, SCHEMA_TRAINING_GATE, SCHEMA_TRAINING_HEAD,
    SCHEMA_TRAINING_PROMOTION, SCHEMA_TRAINING_RUN_RECEIPT, SCHEMA_TRAINING_RUN_REQUEST,
    SCHEMA_TRAINING_STATUS, SCHEMA_TRAINING_EXPERIMENT_REQUEST, SCHEMA_TRAINING_EXPERIMENT,
    SCHEMA_TRAINING_BASELINE_REQUEST, SCHEMA_TRAINING_BASELINE, SCHEMA_TRAINING_REJECTION,
    SCHEMA_TRAINING_AUDIT_CHECK, SCHEMA_TRAINING_AUDIT,
};
pub use benchmark::{evaluate_benchmark, BenchmarkRequest, BenchmarkResult};
pub use chapter::{
    evaluate_chapter_effects, ChapterDelta, ChapterEffectsRequest, ChapterEffectsResult,
    EffectEstimator,
};
pub use direction_map::{
    evaluate_direction_map, DirectionAlignment, DirectionEstimator, DirectionGroup,
    DirectionMapRequest, DirectionMapResult, GroupDirection, MatrixInput, PairwiseCosine,
    RawMatrixDtype,
};
pub use inference::{
    evaluate_paired_inference, PairedInferenceEstimator, PairedInferenceRequest,
    PairedInferenceResult,
};
pub use metrics::{evaluate_measurements, MeasurementsRequest, MeasurementsResult};
pub use nll::{evaluate_nll, NllCase, NllCaseResult, NllRequest, NllResult};
pub use ranking::{rank_directions, DirectionRank, DirectionRankInput, RankDirectionsRequest, RankDirectionsResult};
pub use sample_size::{
    evaluate_paired_sample_size, Alternative, PairedSampleSizeRequest, PairedSampleSizeResult,
    SampleSizeEstimator,
};
pub use types::{
    ConfidenceInterval, EvidenceRef, MeasuredInput, MetricReading, ObservationGap,
    PairedObservation, TrainState,
};
pub use receipt::TrainReceipt;
pub(crate) use types::aggregate_status;

/// Validation-NLL request schema id.
pub const SCHEMA_TRAIN_NLL_REQUEST: &str = "atlas.train_nll_request/1";
/// Validation-NLL result schema id.
pub const SCHEMA_TRAIN_NLL: &str = "atlas.train_nll/1";
/// Direction-ranking request schema id.
pub const SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST: &str = "atlas.train_rank_directions_request/1";
/// Direction-ranking result schema id.
pub const SCHEMA_TRAIN_RANK_DIRECTIONS: &str = "atlas.train_rank_directions/1";
/// Benchmark request schema id.
pub const SCHEMA_TRAIN_BENCHMARK_REQUEST: &str = "atlas.train_benchmark_request/1";
/// Benchmark result schema id.
pub const SCHEMA_TRAIN_BENCHMARK: &str = "atlas.train_benchmark/1";
/// Paired sample-size request schema id.
pub const SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST: &str = "atlas.train_paired_sample_size_request/1";
/// Paired sample-size result schema id.
pub const SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE: &str = "atlas.train_paired_sample_size/1";
/// Chapter-effects request schema id.
pub const SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST: &str = "atlas.train_chapter_effects_request/1";
/// Chapter-effects result schema id.
pub const SCHEMA_TRAIN_CHAPTER_EFFECTS: &str = "atlas.train_chapter_effects/1";
/// Paired-inference request schema id.
pub const SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST: &str = "atlas.train_paired_inference_request/1";
/// Paired-inference result schema id.
pub const SCHEMA_TRAIN_PAIRED_INFERENCE: &str = "atlas.train_paired_inference/1";
/// Derived-measurements request schema id.
pub const SCHEMA_TRAIN_MEASUREMENTS_REQUEST: &str = "atlas.train_measurements_request/1";
/// Derived-measurements result schema id.
pub const SCHEMA_TRAIN_MEASUREMENTS: &str = "atlas.train_measurements/1";
/// Direction-map request schema id.
pub const SCHEMA_TRAIN_DIRECTION_MAP_REQUEST: &str = "atlas.train_direction_map_request/1";
/// Direction-map result schema id.
pub const SCHEMA_TRAIN_DIRECTION_MAP: &str = "atlas.train_direction_map/1";
/// Replay receipt schema id.
pub const SCHEMA_TRAIN_RECEIPT: &str = "atlas.train_receipt/1";
/// Evidence reference schema id.
pub const SCHEMA_TRAIN_EVIDENCE_REF: &str = "atlas.train_evidence_ref/1";
/// Training measurement state schema id.
pub const SCHEMA_TRAIN_STATE: &str = "atlas.train_state/1";
/// Metric reading schema id.
pub const SCHEMA_TRAIN_METRIC_READING: &str = "atlas.train_metric_reading/1";
/// Component status schema id.
pub const SCHEMA_TRAIN_STATUS: &str = "atlas.train_status/1";

/// Public component status.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainStatus {
    /// Status schema id.
    pub schema: String,
    /// Component id.
    pub component: String,
    /// Implementation identity.
    pub implementation: String,
    /// Public component operations.
    pub operations: Vec<String>,
    /// Formula ids used by the component.
    pub formulas: Vec<String>,
    /// Supported result states.
    pub states: Vec<TrainState>,
}

/// Error returned by the JSON execution API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrainError {
    /// The request or operation name is invalid.
    InvalidInput(String),
    /// A required request is missing.
    Missing(String),
    /// The request does not determine a result.
    Undetermined(String),
    /// An external authority or backend is required.
    NeedsBackend(String),
    /// The operation is not registered.
    UnknownOperation(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "invalid_input: {message}"),
            Self::Missing(message) => write!(formatter, "missing: {message}"),
            Self::Undetermined(message) => write!(formatter, "undetermined: {message}"),
            Self::NeedsBackend(message) => write!(formatter, "needs_backend: {message}"),
            Self::UnknownOperation(message) => write!(formatter, "unknown_operation: {message}"),
        }
    }
}

impl std::error::Error for TrainError {}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluateEnvelope {
    operation: String,
    request: serde_json::Value,
}

/// Execute one measurement operation from a JSON request.
pub fn execute(operation: &str, request: serde_json::Value) -> Result<serde_json::Value, TrainError> {
    match operation {
        "status" => Ok(serde_json::to_value(status()).expect("train status serializes")),
        "plan" | "paired_sample_size" | "train.paired_sample_size" => {
            let request = serde_json::from_value::<PairedSampleSizeRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_paired_sample_size(&request))
                .expect("paired sample-size result serializes"))
        }
        "nll" | "train.nll" => {
            let request = serde_json::from_value::<NllRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_nll(&request))
                .expect("validation NLL result serializes"))
        }
        "rank_directions" | "train.rank_directions" => {
            let request = serde_json::from_value::<RankDirectionsRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(rank_directions(&request))
                .expect("direction-ranking result serializes"))
        }
        "benchmark" | "train.benchmark" => {
            let request = serde_json::from_value::<BenchmarkRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_benchmark(&request))
                .expect("benchmark result serializes"))
        }
        "chapter_effects" | "train.chapter_effects" => {
            let request = serde_json::from_value::<ChapterEffectsRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_chapter_effects(&request))
                .expect("chapter-effects result serializes"))
        }
        "paired_inference" | "train.paired_inference" => {
            let request = serde_json::from_value::<PairedInferenceRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_paired_inference(&request))
                .expect("paired-inference result serializes"))
        }
        "measurements" | "train.measurements" => {
            let request = serde_json::from_value::<MeasurementsRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_measurements(&request))
                .expect("measurements result serializes"))
        }
        "direction_map" | "train.direction_map" => {
            let request = serde_json::from_value::<DirectionMapRequest>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            Ok(serde_json::to_value(evaluate_direction_map(&request))
                .expect("direction-map result serializes"))
        }
        "evaluate" => {
            let envelope = serde_json::from_value::<EvaluateEnvelope>(request)
                .map_err(|error| TrainError::InvalidInput(error.to_string()))?;
            execute(&envelope.operation, envelope.request)
        }
        "promote" => Err(TrainError::NeedsBackend(
            "training promotion is caller-owned and is not a measurement operation".into(),
        )),
        other => Err(TrainError::UnknownOperation(other.into())),
    }
}

fn status() -> TrainStatus {
    TrainStatus {
        schema: SCHEMA_TRAIN_STATUS.into(),
        component: "train".into(),
        implementation: "atlas-train/1".into(),
        operations: vec![
            "train.paired_sample_size".into(),
            "train.benchmark".into(),
            "train.rank_directions".into(),
            "train.nll".into(),
            "train.chapter_effects".into(),
            "train.paired_inference".into(),
            "train.measurements".into(),
            "train.direction_map".into(),
        ],
        formulas: vec![
            "train_weighted_mean".into(),
            "train_positions".into(),
            "train_share".into(),
            "train_paired_sample_size".into(),
            "train_sd_pair_from_sd_chapter".into(),
            "train_mean".into(),
            "train_variance_from_centered_ss".into(),
            "scalar_sqrt".into(),
            "train_effect_size".into(),
            "train_nll_delta".into(),
            "train_nll_relative_delta".into(),
            "train_throughput".into(),
            "train_seconds_per_window".into(),
            "slice_cos".into(),
            "slice_norm_ratio".into(),
            "train_mean_direction".into(),
            "train_mean_direction_matrix".into(),
        ],
        states: vec![
            TrainState::Ready,
            TrainState::Missing,
            TrainState::Undetermined,
            TrainState::NeedsBackend,
        ],
    }
}

/// Port bindings: derived quantity name -> formula-library row id.
///
/// Declares which registered formula produces each reading. No arithmetic lives
/// here: every value comes from the `atlas_compute` public executor slice
/// (`eval_finite_scalar` / `eval_vector`), so this table records the delegation
/// fact and is never a second implementation.
pub fn formula_bindings() -> serde_json::Value {
    serde_json::json!({
        "formula_bindings": {
            "positions": "train_positions",
            "throughput_positions_per_second": "train_throughput",
            "seconds_per_window": "train_seconds_per_window",
            "active_fraction": "train_share",
            "backward_share": "train_share",
            "kl_share": "train_share",
            "update_share": "train_share",
            "weighted_mean_nll": "train_weighted_mean",
            "chapter_mean_delta": "train_mean",
            "paired_mean_delta": "train_mean",
            "chapter_variance_delta": "train_variance_from_centered_ss",
            "chapter_sd_delta": "scalar_sqrt",
            "chapter_effect_size": "train_effect_size",
            "nll_delta": "train_nll_delta",
            "nll_relative_delta": "train_nll_relative_delta",
            "gradient_cosine": "slice_cos",
            "gradient_norm_ratio": "slice_norm_ratio",
            "sd_pair": "train_sd_pair_from_sd_chapter",
            "paired_sample_size": "train_paired_sample_size",
            "mean_human_wrong_direction": "train_mean_direction_matrix",
            "group_direction": "train_mean_direction",
            "pairwise_direction_cosine": "slice_cos"
        }
    })
}

#[cfg(test)]
mod tests;
