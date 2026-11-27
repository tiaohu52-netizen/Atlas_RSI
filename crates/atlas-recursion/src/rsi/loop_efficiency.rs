//! Real execution, external-target loss and storage costs of a fixed loop implementation.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const REPORT: &str = "atlas.loop_efficiency/1";

pub const QUANT_PROBE: &str = "atlas.weight_quant_probe/1";

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Report {
    pub schema: String,
    pub action: String,
    pub model: String,
    pub baseline: Value,
    pub protocol: Value,
    pub evidence: Value,
    pub resources: Value,
    pub selection: Value,
    pub provenance: Value,
}
