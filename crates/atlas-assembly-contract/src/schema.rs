//! Registered assembly contract ids and JSON Schema snapshots.

use crate::*;
use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Schema ID for `PartitionOdds`.
pub const SCHEMA_PARTITION_ODDS: &str = "atlas.partition_odds/1";
/// Schema ID for `PartitionLaw`.
pub const SCHEMA_PARTITION_LAW: &str = "atlas.partition_law/1";
/// Schema ID for `PartitionShift`.
pub const SCHEMA_PARTITION_SHIFT: &str = "atlas.partition_shift/1";
/// Schema ID for `PartitionResponse`.
pub const SCHEMA_PARTITION_RESPONSE: &str = "atlas.partition_response/1";
/// Schema ID for `PartitionDefinition`.
pub const SCHEMA_PARTITION_DEFINITION: &str = "atlas.partition_definition/1";
/// Schema ID for `PartitionGoal`.
pub const SCHEMA_PARTITION_GOAL: &str = "atlas.partition_goal/1";

/// Measured log-odds contrasts across partition labels (`atlas.partition_odds/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PartitionOdds {
    /// Contract schema ID (`atlas.partition_odds/1`).
    pub schema: String,
    /// Ordered partition labels.
    #[serde(default)]
    pub labels: Vec<String>,
    /// Row shape preceding the class axis.
    #[serde(default)]
    pub row_shape: Vec<usize>,
    /// Partition definition digest.
    #[serde(default)]
    pub partition_sha256: String,
    /// Log-odds matrix rows.
    #[serde(default)]
    pub log_odds: Vec<Vec<f64>>,
    /// Additional metadata.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Normalized log-probability law over a measured partition (`atlas.partition_law/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PartitionLaw {
    /// Contract schema ID (`atlas.partition_law/1`).
    pub schema: String,
    /// Subject digest linking back to `PartitionOdds`.
    #[serde(default)]
    pub subject: String,
    /// Ordered partition labels.
    #[serde(default)]
    pub labels: Vec<String>,
    /// Row shape.
    #[serde(default)]
    pub row_shape: Vec<usize>,
    /// Partition definition digest.
    #[serde(default)]
    pub partition_sha256: String,
    /// Normalized log probabilities per row.
    #[serde(default)]
    pub log_probabilities: Vec<Vec<f64>>,
    /// Additional metadata.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Partition shift perturbation (`atlas.partition_shift/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PartitionShift {
    /// Contract schema ID (`atlas.partition_shift/1`).
    pub schema: String,
    /// Additional shift parameters.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Partition intervention response (`atlas.partition_response/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PartitionResponse {
    /// Contract schema ID (`atlas.partition_response/1`).
    pub schema: String,
    /// Additional response metrics.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Registered artifact kinds.
pub const SCHEMA_KINDS: [&str; 39] = [
    "partition_odds",
    "partition_law",
    "partition_shift",
    "partition_response",
    "partition_definition",
    "partition_goal",
    "partition_mean_tv",
    "partition_max_tv",
    "partition_mean_kl",
    "cooperative_edit_cycle",
    "math_method_manifest", "math_method_value", "math_signature_survey", "routing_expert_gap", "routing_reroute_forecast",
    "operation_result",
    "composition",
    "composition_result",
    "component_definition",
    "capability_graph",
    "component_index",
    "component_envelope",
    "channel_message",
    "value_envelope",
    "capability_claim",
    "evidence_receipt",
    "component_error",
    "channel_contract",
    "value_number",
    "value_string",
    "value_bool",
    "value_count",
    "value_json",
    "value_string_array",
    "value_matrix",
    "check_report",
    "shared_plan",
    "shared_plan_result",
    "goal_relations",
];

/// `(kind, schema id)` pairs.
pub const SCHEMA_IDS: [(&str, &str); 39] = [
    ("partition_odds", SCHEMA_PARTITION_ODDS),
    ("partition_law", SCHEMA_PARTITION_LAW),
    ("partition_shift", SCHEMA_PARTITION_SHIFT),
    ("partition_response", SCHEMA_PARTITION_RESPONSE),
    ("partition_definition", SCHEMA_PARTITION_DEFINITION),
    ("partition_goal", SCHEMA_PARTITION_GOAL),
    ("partition_mean_tv", "atlas.partition_mean_tv/1"),
    ("partition_max_tv", "atlas.partition_max_tv/1"),
    ("partition_mean_kl", "atlas.partition_mean_kl/1"),
    ("cooperative_edit_cycle", crate::cooperative::CYCLE_SCHEMA),
    ("math_method_manifest", math_methods::SCHEMA_MATH_METHOD_MANIFEST),
    ("math_method_value", math_methods::SCHEMA_MATH_METHOD_VALUE),
    ("math_signature_survey", math_methods::SCHEMA_MATH_SIGNATURE_SURVEY),
    ("routing_expert_gap", "atlas.routing_expert_gap/1"),
    ("routing_reroute_forecast", "atlas.routing_reroute_forecast/1"),
    ("operation_result", SCHEMA_OPERATION_RESULT),
    ("composition", SCHEMA_COMPOSITION),
    ("composition_result", SCHEMA_COMPOSITION_RESULT),
    ("component_definition", SCHEMA_COMPONENT_DEFINITION),
    ("capability_graph", SCHEMA_CAPABILITY_GRAPH),
    ("component_index", SCHEMA_COMPONENT_INDEX),
    ("component_envelope", SCHEMA_COMPONENT_ENVELOPE),
    ("channel_message", SCHEMA_CHANNEL_MESSAGE),
    ("value_envelope", SCHEMA_VALUE_ENVELOPE),
    ("capability_claim", SCHEMA_CAPABILITY_CLAIM),
    ("evidence_receipt", SCHEMA_EVIDENCE_RECEIPT),
    ("component_error", SCHEMA_COMPONENT_ERROR),
    ("channel_contract", SCHEMA_CHANNEL_CONTRACT),
    ("value_number", SCHEMA_VALUE_NUMBER),
    ("value_string", SCHEMA_VALUE_STRING),
    ("value_bool", SCHEMA_VALUE_BOOL),
    ("value_count", SCHEMA_VALUE_COUNT),
    ("value_json", SCHEMA_VALUE_JSON),
    ("value_string_array", SCHEMA_VALUE_STRING_ARRAY),
    ("value_matrix", SCHEMA_VALUE_MATRIX),
    ("check_report", SCHEMA_CHECK_REPORT),
    ("shared_plan", SCHEMA_SHARED_PLAN),
    ("shared_plan_result", SCHEMA_SHARED_PLAN_RESULT),
    ("goal_relations", crate::goal_relations::SCHEMA_GOAL_RELATIONS),
];

/// JSON Schema for one registered kind.
///
/// The value kinds are generated from the primitive Rust type a port
/// deserializes into; nothing here is written by hand, so the schema and the
/// port's real acceptance set cannot diverge.
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "partition_odds" => schema_for!(PartitionOdds),
        "partition_law" => schema_for!(PartitionLaw),
        "partition_shift" => schema_for!(PartitionShift),
        "partition_response" | "partition_definition" | "partition_goal" => {
            schema_for!(PartitionResponse)
        }
        "math_method_manifest" => schema_for!(math_methods::MathMethodManifest),
        "math_method_value"
        | "routing_expert_gap"
        | "routing_reroute_forecast"
        | "partition_mean_tv"
        | "partition_max_tv"
        | "partition_mean_kl" => schema_for!(math_methods::MathMethodValue),
        "math_signature_survey" => schema_for!(math_methods::SignatureSurvey),
        "operation_result" => schema_for!(OperationResult),
        "cooperative_edit_cycle" => schema_for!(crate::cooperative::CycleRequest),
        "composition" => schema_for!(Composition),
        "composition_result" => schema_for!(CompositionResult),
        "component_definition" => schema_for!(CompositionDefinition),
        "capability_graph" => schema_for!(CapabilityGraph),
        "component_index" => schema_for!(ComponentIndex),
        "component_envelope" => schema_for!(ComponentEnvelope),
        "channel_message" => schema_for!(ChannelMessage),
        "value_envelope" => schema_for!(ValueEnvelope),
        "capability_claim" => schema_for!(CapabilityClaim),
        "evidence_receipt" => schema_for!(EvidenceReceipt),
        "component_error" => schema_for!(ComponentError),
        "channel_contract" => schema_for!(ChannelContract),
        "value_number" => schema_for!(f64),
        "value_string" => schema_for!(String),
        "value_bool" => schema_for!(bool),
        "value_count" => schema_for!(usize),
        "value_json" => schema_for!(Value),
        "value_string_array" => schema_for!(Vec<String>),
        "value_matrix" => schema_for!(MatrixValue),
        "check_report" => schema_for!(CheckReport),
        "shared_plan" => schema_for!(SharedPlan),
        "shared_plan_result" => schema_for!(SharedPlanResult),
        "goal_relations" => schema_for!(crate::goal_relations::GoalRelations),
        _ => return None,
    };
    serde_json::to_value(schema).ok()
}

/// Kind for a registered schema id.
pub fn kind_of_schema(id: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, schema)| *schema == id)
        .map(|(kind, _)| *kind)
}

/// Snapshot file name for one kind.
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}
