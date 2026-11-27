//! Typed Worker port contracts owned by `atlas-experiment` for single-source PY-7 alignment.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

macro_rules! worker_contract_struct {
    ($name:ident, $const_name:ident, $schema_id:literal, $doc:literal) => {
        #[doc = $doc]
        pub const $const_name: &str = $schema_id;

        #[doc = $doc]
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
        pub struct $name {
            /// Contract schema identifier.
            pub schema: String,
            /// Contract payload fields.
            #[serde(flatten)]
            pub payload: BTreeMap<String, Value>,
        }
    };
}

worker_contract_struct!(CachePolicyMeasurements, SCHEMA_CACHE_POLICY_MEASUREMENTS, "atlas.cache_policy_measurements/1", "Cache policy measurement panel (`atlas.cache_policy_measurements/1`).");
worker_contract_struct!(CachePolicyAssessment, SCHEMA_CACHE_POLICY_ASSESSMENT, "atlas.cache_policy_assessment/1", "Cache policy assessment (`atlas.cache_policy_assessment/1`).");
worker_contract_struct!(DerivedResults, SCHEMA_DERIVED_RESULTS, "atlas.derived_results/1", "Derived results bundle (`atlas.derived_results/1`).");
worker_contract_struct!(DocumentShift, SCHEMA_DOCUMENT_SHIFT, "atlas.document_shift/1", "Document shift contrast (`atlas.document_shift/1`).");
worker_contract_struct!(FinitePolicyConfirmation, SCHEMA_FINITE_POLICY_CONFIRMATION, "atlas.finite_policy_confirmation/1", "Finite-population policy confirmation (`atlas.finite_policy_confirmation/1`).");
worker_contract_struct!(ActivationSpectrum, SCHEMA_ACTIVATION_SPECTRUM, "atlas.activation_spectrum/1", "Activation singular spectrum projection (`atlas.activation_spectrum/1`).");
worker_contract_struct!(GroupShift, SCHEMA_GROUP_SHIFT, "atlas.group_shift/1", "Group shift contrast (`atlas.group_shift/1`).");
worker_contract_struct!(PrequentialReport, SCHEMA_PREQUENTIAL_REPORT, "atlas.prequential_report/1", "Prequential log-loss report (`atlas.prequential_report/1`).");
worker_contract_struct!(StatePolicyFit, SCHEMA_STATE_POLICY_FIT, "atlas.state_policy_fit/1", "State policy fit (`atlas.state_policy_fit/1`).");
worker_contract_struct!(StatePolicyAudit, SCHEMA_STATE_POLICY_AUDIT, "atlas.state_policy_audit/1", "State policy audit (`atlas.state_policy_audit/1`).");
worker_contract_struct!(StateMaterialAudit, SCHEMA_STATE_MATERIAL_AUDIT, "atlas.state_material_audit/1", "State material audit (`atlas.state_material_audit/1`).");
worker_contract_struct!(StatePolicyExecution, SCHEMA_STATE_POLICY_EXECUTION, "atlas.state_policy_execution/1", "State policy execution receipt (`atlas.state_policy_execution/1`).");
worker_contract_struct!(StatePriorFit, SCHEMA_STATE_PRIOR_FIT, "atlas.state_prior_fit/1", "State prior fit (`atlas.state_prior_fit/1`).");
worker_contract_struct!(SequentialDose, SCHEMA_SEQUENTIAL_DOSE, "atlas.sequential_dose/1", "Sequential dose study (`atlas.sequential_dose/1`).");
worker_contract_struct!(StateFeatureObservation, SCHEMA_STATE_FEATURE_OBSERVATION, "atlas.state_feature_observation/1", "State feature observation (`atlas.state_feature_observation/1`).");
worker_contract_struct!(TransferFitReadings, SCHEMA_TRANSFER_FIT_READINGS, "atlas.transfer_fit_readings/1", "Transfer fit readings (`atlas.transfer_fit_readings/1`).");
worker_contract_struct!(TransferDirection, SCHEMA_TRANSFER_DIRECTION, "atlas.transfer_direction/1", "Transfer direction (`atlas.transfer_direction/1`).");
worker_contract_struct!(TransferGradientAblations, SCHEMA_TRANSFER_GRADIENT_ABLATIONS, "atlas.transfer_gradient_ablations/1", "Transfer gradient ablations (`atlas.transfer_gradient_ablations/1`).");
worker_contract_struct!(TransferCalibrationFit, SCHEMA_TRANSFER_CALIBRATION_FIT, "atlas.transfer_calibration_fit/1", "Transfer calibration fit (`atlas.transfer_calibration_fit/1`).");
worker_contract_struct!(TransferCalibration, SCHEMA_TRANSFER_CALIBRATION, "atlas.transfer_calibration/1", "Transfer calibration (`atlas.transfer_calibration/1`).");
worker_contract_struct!(TransferEvaluation, SCHEMA_TRANSFER_EVALUATION, "atlas.transfer_evaluation/1", "Transfer evaluation (`atlas.transfer_evaluation/1`).");
worker_contract_struct!(TransportReadoutSource, SCHEMA_TRANSPORT_READOUT_SOURCE, "atlas.transport_readout_source/1", "Transport readout source (`atlas.transport_readout_source/1`).");
worker_contract_struct!(TransportReadoutTarget, SCHEMA_TRANSPORT_READOUT_TARGET, "atlas.transport_readout_target/1", "Transport readout target (`atlas.transport_readout_target/1`).");
worker_contract_struct!(TransportReadoutRoles, SCHEMA_TRANSPORT_READOUT_ROLES, "atlas.transport_readout_roles/1", "Transport readout roles (`atlas.transport_readout_roles/1`).");
worker_contract_struct!(TransportReadoutReplay, SCHEMA_TRANSPORT_READOUT_REPLAY, "atlas.transport_readout_replay/1", "Transport readout replay (`atlas.transport_readout_replay/1`).");
worker_contract_struct!(MixtureSelection, SCHEMA_MIXTURE_SELECTION, "atlas.mixture_selection/1", "Mixture selection (`atlas.mixture_selection/1`).");
worker_contract_struct!(PrefixEffects, SCHEMA_PREFIX_EFFECTS, "atlas.prefix_effects/1", "Prefix effects (`atlas.prefix_effects/1`).");
worker_contract_struct!(PrefixProgramResult, SCHEMA_PREFIX_PROGRAM_RESULT, "atlas.prefix_program_result/1", "Prefix program result (`atlas.prefix_program_result/1`).");
worker_contract_struct!(StreamTrainingStep, SCHEMA_STREAM_TRAINING_STEP, "atlas.stream_training_step/1", "Stream training step (`atlas.stream_training_step/1`).");
worker_contract_struct!(TargetShiftRadius, SCHEMA_TARGET_SHIFT_RADIUS, "atlas.target_shift_radius/1", "Target shift radius (`atlas.target_shift_radius/1`).");
worker_contract_struct!(TwoStepCensus, SCHEMA_TWO_STEP_CENSUS, "atlas.two_step_census/1", "Two-step continuation census (`atlas.two_step_census/1`).");
