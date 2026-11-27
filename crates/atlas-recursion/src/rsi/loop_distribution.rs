//! Empirical calibration of loop-exit measurements against next-token distributions.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const REPORT: &str = "atlas.loop_distribution/1";
pub const REFERENCE_LIKELIHOOD: &str = "atlas.loop_reference_likelihood/1";

/// Teacher-forced probability of a frozen external continuation for each edited weight version.
#[derive(Serialize, Deserialize, JsonSchema)]
pub struct ReferenceLikelihood {
    pub schema: String,
    pub model: String,
    pub versions: Value,
    pub protocol: Value,
    pub provenance: Value,
    pub resources: Value,
    pub panels: Value,
    pub rows: Vec<Value>,
    pub uncertainty: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Resources {
    pub decoder_forwards: usize,
    pub output_head_calls: usize,
    pub control_decoder_forwards: usize,
    pub control_head_calls: usize,
    pub emitted_tokens: usize,
    pub windows: usize,
    pub input_positions: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Report {
    pub schema: String,
    pub model: String,
    pub versions: Value,
    pub protocol: Value,
    pub provenance: Value,
    pub matched_logits: Value,
    pub calibration: Value,
    pub panels: Value,
    pub rows: Vec<Value>,
    pub resources: Resources,
    pub uncertainty: String,
}
