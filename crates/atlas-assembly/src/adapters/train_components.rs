//! Native training-measurement component adapter.

use crate::adapters::adapter::{operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, TypedValue};
use atlas_train::{
    evaluate_benchmark, evaluate_chapter_effects, evaluate_direction_map, evaluate_measurements,
    evaluate_nll, evaluate_paired_inference, evaluate_paired_sample_size, rank_directions, ChapterEffectsRequest,
    BenchmarkRequest, DirectionMapRequest, MeasurementsRequest, NllRequest, PairedInferenceRequest, PairedSampleSizeRequest, RankDirectionsRequest,
    SCHEMA_TRAIN_BENCHMARK, SCHEMA_TRAIN_BENCHMARK_REQUEST, SCHEMA_TRAIN_NLL, SCHEMA_TRAIN_NLL_REQUEST, SCHEMA_TRAIN_RANK_DIRECTIONS, SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST,
    SCHEMA_TRAIN_CHAPTER_EFFECTS, SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST,
    SCHEMA_TRAIN_DIRECTION_MAP, SCHEMA_TRAIN_DIRECTION_MAP_REQUEST,
    SCHEMA_TRAIN_MEASUREMENTS, SCHEMA_TRAIN_MEASUREMENTS_REQUEST,
    SCHEMA_TRAIN_PAIRED_INFERENCE, SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST,
    SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE, SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST,
};
use std::collections::BTreeMap;

/// Measurement-only train component.
pub struct TrainComponents;

impl ComponentAdapter for TrainComponents {
    fn component(&self) -> Component {
        Component {
            id: "train".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "train", "nll",
                    &[("request", SCHEMA_TRAIN_NLL_REQUEST, "frozen validation case NLL and target-token counts")],
                    ("result", SCHEMA_TRAIN_NLL, "token-weighted validation NLL with per-case states"),
                    true, None,
                ),
                operation(
                    "train", "rank_directions",
                    &[("request", SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST, "measured chapter alignments with optional selection count")],
                    ("result", SCHEMA_TRAIN_RANK_DIRECTIONS, "Atlas-owned deterministic ranking, selected ids, and optional halves"),
                    true, None,
                ),
                operation(
                    "train", "benchmark",
                    &[("request", SCHEMA_TRAIN_BENCHMARK_REQUEST, "measured fixed-workload engine timing and counts")],
                    ("result", SCHEMA_TRAIN_BENCHMARK, "Atlas-derived positions, throughput, seconds per window, and phase shares"),
                    true, None,
                ),
                operation(
                    "train", "paired_sample_size",
                    &[("request", SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE_REQUEST, "measured sd_pair or sd_chapter plus explicit mde/alpha/power")],
                    ("result", SCHEMA_TRAIN_PAIRED_SAMPLE_SIZE, "paired sample size or explicit missing/undetermined/backend state"),
                    true, None,
                ),
                operation(
                    "train", "chapter_effects",
                    &[("request", SCHEMA_TRAIN_CHAPTER_EFFECTS_REQUEST, "paired chapter measurements and explicit effect estimator")],
                    ("result", SCHEMA_TRAIN_CHAPTER_EFFECTS, "chapter mean/variance/sd/effect with provenance and gaps"),
                    true, None,
                ),
                operation(
                    "train", "paired_inference",
                    &[("request", SCHEMA_TRAIN_PAIRED_INFERENCE_REQUEST, "paired measurements plus explicit seed and resampling counts")],
                    ("result", SCHEMA_TRAIN_PAIRED_INFERENCE, "deterministic bootstrap interval and permutation p-value"),
                    true, None,
                ),
                operation(
                    "train", "measurements",
                    &[("request", SCHEMA_TRAIN_MEASUREMENTS_REQUEST, "measured NLL/timing/position/gradient inputs")],
                    ("result", SCHEMA_TRAIN_MEASUREMENTS, "derived NLL, throughput, timing, cosine, and norm-ratio readings"),
                    true, None,
                ),
                operation(
                    "train", "direction_map",
                    &[("request", SCHEMA_TRAIN_DIRECTION_MAP_REQUEST, "raw human/wrong state matrices by chapter or layer")],
                    ("result", SCHEMA_TRAIN_DIRECTION_MAP, "mean direction, pairwise cosines, and corpus-mean alignments"),
                    true, None,
                ),
            ],
            non_authorities: vec![
                "training or updating model parameters".into(),
                "loading model weights".into(),
                "executing forward or backward passes".into(),
                "choosing training hyperparameters".into(),
                "imputing missing variance or measurements".into(),
                "promoting or adopting a model on the caller's behalf".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "train.nll" => parse::<NllRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_nll(&request)).expect("train NLL serializes")),
            "train.rank_directions" => parse::<RankDirectionsRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(rank_directions(&request)).expect("train direction ranking serializes")),
            "train.benchmark" => parse::<BenchmarkRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_benchmark(&request)).expect("train benchmark serializes")),
            "train.paired_sample_size" => parse::<PairedSampleSizeRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_paired_sample_size(&request)).expect("train sample-size result serializes")),
            "train.chapter_effects" => parse::<ChapterEffectsRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_chapter_effects(&request)).expect("train chapter result serializes")),
            "train.paired_inference" => parse::<PairedInferenceRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_paired_inference(&request)).expect("train inference result serializes")),
            "train.measurements" => parse::<MeasurementsRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_measurements(&request)).expect("train measurements serialize")),
            "train.direction_map" => parse::<DirectionMapRequest>(operation, inputs, "request")
                .map(|request| serde_json::to_value(evaluate_direction_map(&request)).expect("train direction map serializes")),
            _ => return crate::adapters::adapter::failure(
                operation, crate::ResultStatus::Error, "unknown_operation", &operation.id,
                "operation is not implemented by the train component", "use a declared train operation",
            ),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(result) => result,
        }
    }
}
