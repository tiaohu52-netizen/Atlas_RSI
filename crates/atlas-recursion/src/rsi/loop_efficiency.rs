//! Real execution, external-target loss and storage costs of a fixed loop implementation.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Schema id of the loop-efficiency report.
pub const REPORT: &str = "atlas.loop_efficiency/1";

/// Schema id of the weight-quantisation probe report.
pub const QUANT_PROBE: &str = "atlas.weight_quant_probe/1";

#[derive(Serialize, Deserialize, JsonSchema)]
/// Replayable account of one loop operation: the measured evidence, the execution resources it cost and the decision taken from it.
pub struct Report {
    /// Schema id this report is written under; equals REPORT.
    pub schema: String,
    /// Loop operation the report was measured for; the replayer dispatches on this name.
    pub action: String,
    /// Model identity the loop runs on.
    pub model: String,
    /// Reference loop the measured implementation is compared against.
    pub baseline: Value,
    /// Timing protocol: the decode steps and warmup positions every arm was measured over.
    pub protocol: Value,
    /// Measured evidence the operation produced: paired external losses, timed cache rates and the physical shape accounting.
    pub evidence: Value,
    /// Execution accounting: forwards, head calls, windows and reused score rows charged to the measurement.
    pub resources: Value,
    /// Decision taken from the evidence, such as the accepted operator or the verified load.
    pub selection: Value,
    /// Receipt of the runs these numbers came from.
    pub provenance: Value,
}
