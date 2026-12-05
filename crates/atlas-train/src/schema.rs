//! Schema registration for atlas-train contracts.

use schemars::schema_for;
use serde_json::Value;

use crate::benchmark::{BenchmarkRequest, BenchmarkResult};
use crate::chapter::{ChapterEffectsRequest, ChapterEffectsResult};
use crate::control::{TrainPlan, TrainingAudit, TrainingAuditCheck, TrainingBaseline, TrainingBaselineRequest, TrainingEvaluation, TrainingExperiment, TrainingExperimentRequest, TrainingGate, TrainingHead, TrainingPromotion, TrainingRejection, TrainingRunReceipt, TrainingRunRequest, TrainingStatus};
use crate::direction_map::{DirectionMapRequest, DirectionMapResult};
use crate::inference::{PairedInferenceRequest, PairedInferenceResult};
use crate::metrics::{MeasurementsRequest, MeasurementsResult};
use crate::nll::{NllCase, NllCaseResult, NllRequest, NllResult};
use crate::ranking::{DirectionRank, DirectionRankInput, RankDirectionsRequest, RankDirectionsResult};
use crate::sample_size::{PairedSampleSizeRequest, PairedSampleSizeResult};
use crate::types::{EvidenceRef, MetricReading, TrainState};
use crate::{TrainReceipt, TrainStatus, SCHEMA_TRAIN_BENCHMARK, SCHEMA_TRAIN_BENCHMARK_REQUEST, SCHEMA_TRAIN_NLL, SCHEMA_TRAIN_NLL_REQUEST, SCHEMA_TRAIN_RANK_DIRECTIONS, SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST, SCHEMA_TRAIN_CHAPTER_EFFECTS,
    SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST, SCHEMA_TRAIN_DIRECTION_MAP,
    SCHEMA_TRAIN_DIRECTION_MAP_REQUEST, SCHEMA_TRAIN_EVIDENCE_REF, SCHEMA_TRAIN_MEASUREMENTS,
    SCHEMA_TRAIN_MEASUREMENTS_REQUEST, SCHEMA_TRAIN_PAIRED_INFERENCE,
    SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST, SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE,
    SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST, SCHEMA_TRAIN_RECEIPT, SCHEMA_TRAIN_STATUS,
    SCHEMA_TRAIN_STATE, SCHEMA_TRAIN_METRIC_READING, SCHEMA_TRAIN_PLAN, SCHEMA_TRAINING_HEAD,
    SCHEMA_TRAINING_PROMOTION, SCHEMA_TRAINING_RUN_RECEIPT, SCHEMA_TRAINING_RUN_REQUEST,
    SCHEMA_TRAINING_STATUS, SCHEMA_TRAINING_EVALUATION, SCHEMA_TRAINING_GATE,
    SCHEMA_TRAINING_EXPERIMENT_REQUEST, SCHEMA_TRAINING_EXPERIMENT, SCHEMA_TRAINING_BASELINE_REQUEST,
    SCHEMA_TRAINING_BASELINE, SCHEMA_TRAINING_REJECTION, SCHEMA_TRAINING_AUDIT_CHECK, SCHEMA_TRAINING_AUDIT};

/// Registered atlas-train artifact kinds.
pub const SCHEMA_KINDS: [&str; 40] = [
    "train_nll_request",
    "train_nll",
    "train_nll_case",
    "train_nll_case_result",
    "train_rank_directions_request",
    "train_rank_directions",
    "train_direction_rank",
    "train_direction_rank_input",
    "train_benchmark_request",
    "train_benchmark",
    "train_paired_sample_size_request",
    "train_paired_sample_size",
    "train_chapter_effects_request",
    "train_chapter_effects",
    "train_paired_inference_request",
    "train_paired_inference",
    "train_measurements_request",
    "train_measurements",
    "train_direction_map_request",
    "train_direction_map",
    "train_receipt",
    "train_evidence_ref",
    "train_state",
    "train_metric_reading",
    "train_status",
    "train_plan",
    "training_run_request",
    "training_run_receipt",
    "training_head",
    "training_promotion",
    "training_status",
    "training_evaluation",
    "training_gate",
    "training_experiment_request",
    "training_experiment",
    "training_baseline_request",
    "training_baseline",
    "training_rejection",
    "training_audit_check",
    "training_audit",
];

/// Kind to schema id mapping.
pub const SCHEMA_IDS: [(&str, &str); 40] = [
    ("train_nll_request", SCHEMA_TRAIN_NLL_REQUEST),
    ("train_nll", SCHEMA_TRAIN_NLL),
    ("train_nll_case", "atlas.train_nll_case/1"),
    ("train_nll_case_result", "atlas.train_nll_case_result/1"),
    ("train_rank_directions_request", SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST),
    ("train_rank_directions", SCHEMA_TRAIN_RANK_DIRECTIONS),
    ("train_direction_rank", "atlas.train_direction_rank/1"),
    ("train_direction_rank_input", "atlas.train_direction_rank_input/1"),
    ("train_benchmark_request", SCHEMA_TRAIN_BENCHMARK_REQUEST),
    ("train_benchmark", SCHEMA_TRAIN_BENCHMARK),
    ("train_paired_sample_size_request", SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST),
    ("train_paired_sample_size", SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE),
    ("train_chapter_effects_request", SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST),
    ("train_chapter_effects", SCHEMA_TRAIN_CHAPTER_EFFECTS),
    ("train_paired_inference_request", SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST),
    ("train_paired_inference", SCHEMA_TRAIN_PAIRED_INFERENCE),
    ("train_measurements_request", SCHEMA_TRAIN_MEASUREMENTS_REQUEST),
    ("train_measurements", SCHEMA_TRAIN_MEASUREMENTS),
    ("train_direction_map_request", SCHEMA_TRAIN_DIRECTION_MAP_REQUEST),
    ("train_direction_map", SCHEMA_TRAIN_DIRECTION_MAP),
    ("train_receipt", SCHEMA_TRAIN_RECEIPT),
    ("train_evidence_ref", SCHEMA_TRAIN_EVIDENCE_REF),
    ("train_state", SCHEMA_TRAIN_STATE),
    ("train_metric_reading", SCHEMA_TRAIN_METRIC_READING),
    ("train_status", SCHEMA_TRAIN_STATUS),
    ("train_plan", SCHEMA_TRAIN_PLAN),
    ("training_run_request", SCHEMA_TRAINING_RUN_REQUEST),
    ("training_run_receipt", SCHEMA_TRAINING_RUN_RECEIPT),
    ("training_head", SCHEMA_TRAINING_HEAD),
    ("training_promotion", SCHEMA_TRAINING_PROMOTION),
    ("training_status", SCHEMA_TRAINING_STATUS),
    ("training_evaluation", SCHEMA_TRAINING_EVALUATION),
    ("training_gate", SCHEMA_TRAINING_GATE),
    ("training_experiment_request", SCHEMA_TRAINING_EXPERIMENT_REQUEST),
    ("training_experiment", SCHEMA_TRAINING_EXPERIMENT),
    ("training_baseline_request", SCHEMA_TRAINING_BASELINE_REQUEST),
    ("training_baseline", SCHEMA_TRAINING_BASELINE),
    ("training_rejection", SCHEMA_TRAINING_REJECTION),
    ("training_audit_check", SCHEMA_TRAINING_AUDIT_CHECK),
    ("training_audit", SCHEMA_TRAINING_AUDIT),
];

/// Generate a schema from the authoritative Rust type.
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "train_nll_request" => schema_for!(NllRequest),
        "train_nll" => schema_for!(NllResult),
        "train_nll_case" => schema_for!(NllCase),
        "train_nll_case_result" => schema_for!(NllCaseResult),
        "train_rank_directions_request" => schema_for!(RankDirectionsRequest),
        "train_rank_directions" => schema_for!(RankDirectionsResult),
        "train_direction_rank" => schema_for!(DirectionRank),
        "train_direction_rank_input" => schema_for!(DirectionRankInput),
        "train_benchmark_request" => schema_for!(BenchmarkRequest),
        "train_benchmark" => schema_for!(BenchmarkResult),
        "train_paired_sample_size_request" => schema_for!(PairedSampleSizeRequest),
        "train_paired_sample_size" => schema_for!(PairedSampleSizeResult),
        "train_chapter_effects_request" => schema_for!(ChapterEffectsRequest),
        "train_chapter_effects" => schema_for!(ChapterEffectsResult),
        "train_paired_inference_request" => schema_for!(PairedInferenceRequest),
        "train_paired_inference" => schema_for!(PairedInferenceResult),
        "train_measurements_request" => schema_for!(MeasurementsRequest),
        "train_measurements" => schema_for!(MeasurementsResult),
        "train_direction_map_request" => schema_for!(DirectionMapRequest),
        "train_direction_map" => schema_for!(DirectionMapResult),
        "train_receipt" => schema_for!(TrainReceipt),
        "train_evidence_ref" => schema_for!(EvidenceRef),
        "train_state" => schema_for!(TrainState),
        "train_metric_reading" => schema_for!(MetricReading),
        "train_status" => schema_for!(TrainStatus),
        "train_plan" => schema_for!(TrainPlan),
        "training_run_request" => schema_for!(TrainingRunRequest),
        "training_run_receipt" => schema_for!(TrainingRunReceipt),
        "training_head" => schema_for!(TrainingHead),
        "training_promotion" => schema_for!(TrainingPromotion),
        "training_status" => schema_for!(TrainingStatus),
        "training_evaluation" => schema_for!(TrainingEvaluation),
        "training_gate" => schema_for!(TrainingGate),
        "training_experiment_request" => schema_for!(TrainingExperimentRequest),
        "training_experiment" => schema_for!(TrainingExperiment),
        "training_baseline_request" => schema_for!(TrainingBaselineRequest),
        "training_baseline" => schema_for!(TrainingBaseline),
        "training_rejection" => schema_for!(TrainingRejection),
        "training_audit_check" => schema_for!(TrainingAuditCheck),
        "training_audit" => schema_for!(TrainingAudit),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("atlas-train schema is JSON serializable"))
}

/// Kind for a registered schema id.
pub fn kind_of_schema(id: &str) -> Option<&'static str> {
    SCHEMA_IDS.iter().find(|(_, schema)| *schema == id).map(|(kind, _)| *kind)
}

/// Schema export file name.
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
