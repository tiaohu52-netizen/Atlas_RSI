//! `atlas.experiment_*` 的 JSON Schema 生成。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::worker_contracts::*;
use crate::{
    ExecutionSet, ExperimentDefinition, ExperimentPlan, ExperimentReview, SCHEMA_DEFINITION,
    SCHEMA_EXECUTION, SCHEMA_PLAN, SCHEMA_REVIEW,
};

/// Compiled demand derivation plan (`atlas.derivation_plan/1`).
pub const SCHEMA_DERIVATION_PLAN: &str = "atlas.derivation_plan/1";
/// Categorical log-loss projection panel (`atlas.expert_log_losses/1`).
pub const SCHEMA_EXPERT_LOG_LOSSES: &str = "atlas.expert_log_losses/1";
/// Paired material log-loss contrast (`atlas.material_loss_contrast/1`).
pub const SCHEMA_MATERIAL_LOSS_CONTRAST: &str = "atlas.material_loss_contrast/1";
/// Stored state response bank (`atlas.state_response_bank/1`).
pub const SCHEMA_STATE_RESPONSE_BANK: &str = "atlas.state_response_bank/1";
/// Calibrated state feature mapping (`atlas.state_feature_calibration/1`).
pub const SCHEMA_STATE_FEATURE_CALIBRATION: &str = "atlas.state_feature_calibration/1";
/// Prefix-local parameter policy selection (`atlas.prefix_selection/1`).
pub const SCHEMA_PREFIX_SELECTION: &str = "atlas.prefix_selection/1";

/// Compiled derivation plan & executable task program (`atlas.derivation_plan/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DerivationPlan {
    /// Contract schema ID (`atlas.derivation_plan/1`).
    pub schema: String,
    /// Planner status and resolved target routes.
    #[serde(default)]
    pub plan: Value,
    /// Compiled `atlas.agent_task_request/1` program.
    #[serde(default)]
    pub program: Value,
    /// Additional plan metadata.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Measured per-coordinate categorical negative log probabilities under named temperatures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExpertLogLosses {
    /// Contract schema ID (`atlas.expert_log_losses/1`).
    pub schema: String,
    /// Logarithm base (`"e"`).
    #[serde(default)]
    pub log_base: String,
    /// Named positive temperatures.
    #[serde(default)]
    pub temperatures: BTreeMap<String, f64>,
    /// Class vocabulary cardinality.
    #[serde(default)]
    pub class_count: usize,
    /// Coordinate loss observations.
    #[serde(default)]
    pub observations: Vec<Value>,
    /// Additional fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Paired document- and material-level log-loss contrast between two predictors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MaterialLossContrast {
    /// Contract schema ID (`atlas.material_loss_contrast/1`).
    pub schema: String,
    /// Baseline predictor label.
    #[serde(default)]
    pub parent: String,
    /// Alternative predictor label.
    #[serde(default)]
    pub alternative: String,
    /// Physical unit (`"nats"`).
    #[serde(default)]
    pub unit: String,
    /// Per-material mean log-loss changes.
    #[serde(default)]
    pub changes: BTreeMap<String, f64>,
    /// Additional contrast details.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Stored state response bank receipt (`atlas.state_response_bank/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateResponseBank {
    /// Contract schema ID (`atlas.state_response_bank/1`).
    pub schema: String,
    /// Persisted NPZ or artifact bank reference.
    #[serde(default)]
    pub bank: Value,
    /// Additional bank metadata.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Calibrated state feature anchor mapping (`atlas.state_feature_calibration/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateFeatureCalibration {
    /// Contract schema ID (`atlas.state_feature_calibration/1`).
    pub schema: String,
    /// Calibrated feature mapping payload.
    #[serde(default)]
    pub mapping: Value,
    /// Additional calibration fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Prefix-local parameter policy learned from paired document traces (`atlas.prefix_selection/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PrefixSelection {
    /// Contract schema ID (`atlas.prefix_selection/1`).
    pub schema: String,
    /// Additional selection clauses and holdout verification fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// 可导出的实验契约 kind。
pub const SCHEMA_KINDS: [&str; 41] = [
    "experiment_definition",
    "experiment_plan",
    "experiment_execution",
    "experiment_review",
    "derivation_plan",
    "expert_log_losses",
    "material_loss_contrast",
    "state_response_bank",
    "state_feature_calibration",
    "prefix_selection",
    "cache_policy_measurements",
    "cache_policy_assessment",
    "derived_results",
    "document_shift",
    "finite_policy_confirmation",
    "activation_spectrum",
    "group_shift",
    "prequential_report",
    "state_policy_fit",
    "state_policy_audit",
    "state_material_audit",
    "state_policy_execution",
    "state_prior_fit",
    "sequential_dose",
    "state_feature_observation",
    "transfer_fit_readings",
    "transfer_direction",
    "transfer_gradient_ablations",
    "transfer_calibration_fit",
    "transfer_calibration",
    "transfer_evaluation",
    "transport_readout_source",
    "transport_readout_target",
    "transport_readout_roles",
    "transport_readout_replay",
    "mixture_selection",
    "prefix_effects",
    "prefix_program_result",
    "stream_training_step",
    "target_shift_radius",
    "two_step_census",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 41] = [
    ("experiment_definition", SCHEMA_DEFINITION),
    ("experiment_plan", SCHEMA_PLAN),
    ("experiment_execution", SCHEMA_EXECUTION),
    ("experiment_review", SCHEMA_REVIEW),
    ("derivation_plan", SCHEMA_DERIVATION_PLAN),
    ("expert_log_losses", SCHEMA_EXPERT_LOG_LOSSES),
    ("material_loss_contrast", SCHEMA_MATERIAL_LOSS_CONTRAST),
    ("state_response_bank", SCHEMA_STATE_RESPONSE_BANK),
    ("state_feature_calibration", SCHEMA_STATE_FEATURE_CALIBRATION),
    ("prefix_selection", SCHEMA_PREFIX_SELECTION),
    ("cache_policy_measurements", SCHEMA_CACHE_POLICY_MEASUREMENTS),
    ("cache_policy_assessment", SCHEMA_CACHE_POLICY_ASSESSMENT),
    ("derived_results", SCHEMA_DERIVED_RESULTS),
    ("document_shift", SCHEMA_DOCUMENT_SHIFT),
    ("finite_policy_confirmation", SCHEMA_FINITE_POLICY_CONFIRMATION),
    ("activation_spectrum", SCHEMA_ACTIVATION_SPECTRUM),
    ("group_shift", SCHEMA_GROUP_SHIFT),
    ("prequential_report", SCHEMA_PREQUENTIAL_REPORT),
    ("state_policy_fit", SCHEMA_STATE_POLICY_FIT),
    ("state_policy_audit", SCHEMA_STATE_POLICY_AUDIT),
    ("state_material_audit", SCHEMA_STATE_MATERIAL_AUDIT),
    ("state_policy_execution", SCHEMA_STATE_POLICY_EXECUTION),
    ("state_prior_fit", SCHEMA_STATE_PRIOR_FIT),
    ("sequential_dose", SCHEMA_SEQUENTIAL_DOSE),
    ("state_feature_observation", SCHEMA_STATE_FEATURE_OBSERVATION),
    ("transfer_fit_readings", SCHEMA_TRANSFER_FIT_READINGS),
    ("transfer_direction", SCHEMA_TRANSFER_DIRECTION),
    ("transfer_gradient_ablations", SCHEMA_TRANSFER_GRADIENT_ABLATIONS),
    ("transfer_calibration_fit", SCHEMA_TRANSFER_CALIBRATION_FIT),
    ("transfer_calibration", SCHEMA_TRANSFER_CALIBRATION),
    ("transfer_evaluation", SCHEMA_TRANSFER_EVALUATION),
    ("transport_readout_source", SCHEMA_TRANSPORT_READOUT_SOURCE),
    ("transport_readout_target", SCHEMA_TRANSPORT_READOUT_TARGET),
    ("transport_readout_roles", SCHEMA_TRANSPORT_READOUT_ROLES),
    ("transport_readout_replay", SCHEMA_TRANSPORT_READOUT_REPLAY),
    ("mixture_selection", SCHEMA_MIXTURE_SELECTION),
    ("prefix_effects", SCHEMA_PREFIX_EFFECTS),
    ("prefix_program_result", SCHEMA_PREFIX_PROGRAM_RESULT),
    ("stream_training_step", SCHEMA_STREAM_TRAINING_STEP),
    ("target_shift_radius", SCHEMA_TARGET_SHIFT_RADIUS),
    ("two_step_census", SCHEMA_TWO_STEP_CENSUS),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "experiment_definition" => serde_json::to_value(schema_for!(ExperimentDefinition)).ok(),
        "experiment_plan" => serde_json::to_value(schema_for!(ExperimentPlan)).ok(),
        "experiment_execution" => serde_json::to_value(schema_for!(ExecutionSet)).ok(),
        "experiment_review" => serde_json::to_value(schema_for!(ExperimentReview)).ok(),
        "derivation_plan" => serde_json::to_value(schema_for!(DerivationPlan)).ok(),
        "expert_log_losses" => serde_json::to_value(schema_for!(ExpertLogLosses)).ok(),
        "material_loss_contrast" => serde_json::to_value(schema_for!(MaterialLossContrast)).ok(),
        "state_response_bank" => serde_json::to_value(schema_for!(StateResponseBank)).ok(),
        "state_feature_calibration" => {
            serde_json::to_value(schema_for!(StateFeatureCalibration)).ok()
        }
        "prefix_selection" => serde_json::to_value(schema_for!(PrefixSelection)).ok(),
        "cache_policy_measurements" => serde_json::to_value(schema_for!(CachePolicyMeasurements)).ok(),
        "cache_policy_assessment" => serde_json::to_value(schema_for!(CachePolicyAssessment)).ok(),
        "derived_results" => serde_json::to_value(schema_for!(DerivedResults)).ok(),
        "document_shift" => serde_json::to_value(schema_for!(DocumentShift)).ok(),
        "finite_policy_confirmation" => serde_json::to_value(schema_for!(FinitePolicyConfirmation)).ok(),
        "activation_spectrum" => serde_json::to_value(schema_for!(ActivationSpectrum)).ok(),
        "group_shift" => serde_json::to_value(schema_for!(GroupShift)).ok(),
        "prequential_report" => serde_json::to_value(schema_for!(PrequentialReport)).ok(),
        "state_policy_fit" => serde_json::to_value(schema_for!(StatePolicyFit)).ok(),
        "state_policy_audit" => serde_json::to_value(schema_for!(StatePolicyAudit)).ok(),
        "state_material_audit" => serde_json::to_value(schema_for!(StateMaterialAudit)).ok(),
        "state_policy_execution" => serde_json::to_value(schema_for!(StatePolicyExecution)).ok(),
        "state_prior_fit" => serde_json::to_value(schema_for!(StatePriorFit)).ok(),
        "sequential_dose" => serde_json::to_value(schema_for!(SequentialDose)).ok(),
        "state_feature_observation" => serde_json::to_value(schema_for!(StateFeatureObservation)).ok(),
        "transfer_fit_readings" => serde_json::to_value(schema_for!(TransferFitReadings)).ok(),
        "transfer_direction" => serde_json::to_value(schema_for!(TransferDirection)).ok(),
        "transfer_gradient_ablations" => serde_json::to_value(schema_for!(TransferGradientAblations)).ok(),
        "transfer_calibration_fit" => serde_json::to_value(schema_for!(TransferCalibrationFit)).ok(),
        "transfer_calibration" => serde_json::to_value(schema_for!(TransferCalibration)).ok(),
        "transfer_evaluation" => serde_json::to_value(schema_for!(TransferEvaluation)).ok(),
        "transport_readout_source" => serde_json::to_value(schema_for!(TransportReadoutSource)).ok(),
        "transport_readout_target" => serde_json::to_value(schema_for!(TransportReadoutTarget)).ok(),
        "transport_readout_roles" => serde_json::to_value(schema_for!(TransportReadoutRoles)).ok(),
        "transport_readout_replay" => serde_json::to_value(schema_for!(TransportReadoutReplay)).ok(),
        "mixture_selection" => serde_json::to_value(schema_for!(MixtureSelection)).ok(),
        "prefix_effects" => serde_json::to_value(schema_for!(PrefixEffects)).ok(),
        "prefix_program_result" => serde_json::to_value(schema_for!(PrefixProgramResult)).ok(),
        "stream_training_step" => serde_json::to_value(schema_for!(StreamTrainingStep)).ok(),
        "target_shift_radius" => serde_json::to_value(schema_for!(TargetShiftRadius)).ok(),
        "two_step_census" => serde_json::to_value(schema_for!(TwoStepCensus)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
