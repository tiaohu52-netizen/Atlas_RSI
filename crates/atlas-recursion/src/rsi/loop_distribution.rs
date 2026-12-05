//! Empirical calibration of loop-exit measurements against next-token distributions.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Schema id of the distribution report written for one model and protocol.
pub const REPORT: &str = "atlas.loop_distribution/1";
/// Schema id of the teacher-forced reference likelihood panel set.
pub const REFERENCE_LIKELIHOOD: &str = "atlas.loop_reference_likelihood/1";

/// Teacher-forced probability of a frozen external continuation for each edited weight version.
#[derive(Serialize, Deserialize, JsonSchema)]
pub struct ReferenceLikelihood {
    /// Schema id this panel set is written under; equals REFERENCE_LIKELIHOOD.
    pub schema: String,
    /// Model identity whose continuation probabilities are measured here.
    pub model: String,
    /// Edited weight versions covered by this panel set, each named by its own digest.
    pub versions: Value,
    /// Decoder protocol declaration: batching, precision and window that every forward obeys.
    pub protocol: Value,
    /// Receipt of the inputs these probabilities were computed from.
    pub provenance: Value,
    /// Decoder work charged to this panel set.
    pub resources: Value,
    /// Grouping of rows by continuation length and window position.
    pub panels: Value,
    /// One row per version and context pair, carrying the teacher-forced probability of the frozen continuation.
    pub rows: Vec<Value>,
    /// Declared uncertainty statement for the reported probabilities.
    pub uncertainty: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Decoder work charged to one measurement, in forwards, head calls, windows and tokens.
pub struct Resources {
    /// Decoder forward passes over a full window.
    pub decoder_forwards: usize,
    /// Calls to the output head, one per scored position.
    pub output_head_calls: usize,
    /// Decoder forward passes of the frozen control model that supplies the reference.
    pub control_decoder_forwards: usize,
    /// Output-head calls spent on the control model.
    pub control_head_calls: usize,
    /// Tokens the measured model emitted while producing its own continuation.
    pub emitted_tokens: usize,
    /// Number of context windows scored.
    pub windows: usize,
    /// Total input positions read across all scored windows.
    pub input_positions: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Calibrated loop-exit measurement for one model, with matched logits and per-panel residuals.
pub struct Report {
    /// Schema id this report is written under; equals REPORT.
    pub schema: String,
    /// Model identity the calibration applies to.
    pub model: String,
    /// Weight versions this calibration covers, each named by its own digest.
    pub versions: Value,
    /// Decoder protocol declaration that every forward in the calibration obeys.
    pub protocol: Value,
    /// Receipt of the measurements and of the reference probabilities they were matched against.
    pub provenance: Value,
    /// Count of positions where measured and reference logits were actually compared.
    pub matched_logits: Value,
    /// Fitted map from the measured loop-exit statistic to next-token probability.
    pub calibration: Value,
    /// Grouping of rows by continuation length and window position.
    pub panels: Value,
    /// One row per version and context pair, carrying the calibrated measurement.
    pub rows: Vec<Value>,
    /// Decoder work charged to this calibration.
    pub resources: Resources,
    /// Declared uncertainty statement for the calibrated measurement.
    pub uncertainty: String,
}
