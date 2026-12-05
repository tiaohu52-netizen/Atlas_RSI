//! 递归契约的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::rsi::cooperative_edit::{
    Decision, DecisionRequest, Direction, DirectionRequest, SCHEMA_DECISION,
    SCHEMA_DECISION_REQUEST, SCHEMA_DIRECTION, SCHEMA_DIRECTION_REQUEST,
};
use crate::rsi::dynamic_feedback::readout::{
    ReadoutStep, ReadoutStepRequest, SCHEMA_READOUT_STEP, SCHEMA_READOUT_STEP_REQUEST,
};
use crate::rsi::dynamic_feedback::{
    DynamicFeedback, DynamicFeedbackRequest, SCHEMA_DYNAMIC_FEEDBACK,
    SCHEMA_DYNAMIC_FEEDBACK_REQUEST,
};
use crate::rsi::sim::runtime::{
    ModelCaptureRequest, ModelCreateRequest, ModelMeasureRequest, ModelMeasurement,
    ModelSearchReport, ModelSearchRequest, TrajectoryMeasurement, TrajectoryRequest,
    SCHEMA_MODEL_CAPTURE_REQUEST, SCHEMA_MODEL_CREATE_REQUEST, SCHEMA_MODEL_MEASUREMENT,
    SCHEMA_MODEL_MEASURE_REQUEST, SCHEMA_MODEL_SEARCH_REPORT, SCHEMA_MODEL_SEARCH_REQUEST,
    SCHEMA_MODEL_TRAJECTORY, SCHEMA_MODEL_TRAJECTORY_REQUEST,
};
use crate::rsi::specimen_lab::retrieval::feedback::{
    ProbeRequest, SelectionProposal, SCHEMA_PROBE_REQUEST, SCHEMA_SELECTION_PROPOSAL,
};
use crate::rsi::specimen_lab::routing::{
    RoutingCase, RoutingFactors, SCHEMA_ROUTING_CASE, SCHEMA_ROUTING_FACTORS,
};
use crate::rsi::events::{RsiEvent, RsiTriggerProposal, SCHEMA_RSI_EVENT, SCHEMA_RSI_TRIGGER_PROPOSAL};
use crate::rsi::virtual_model::{PlaceboAxis, PlaceboReading, VirtualAxisSpec, VirtualEditProposal};

/// 虚拟模型可编辑轴描述的 schema id。
pub const SCHEMA_VIRTUAL_AXIS_SPEC: &str = "atlas.virtual_axis_spec/1";
/// 虚构模型主动提出的可证伪编辑的 schema id。
pub const SCHEMA_VIRTUAL_EDIT_PROPOSAL: &str = "atlas.virtual_edit_proposal/1";
/// F3 安慰剂维度声明的 schema id。
pub const SCHEMA_PLACEBO_AXIS: &str = "atlas.placebo_axis/1";
use crate::rsi::specimen_lab::{
    LabReport, LabRequest, SCHEMA_SPECIMEN_LAB_REPORT, SCHEMA_SPECIMEN_LAB_REQUEST,
};
use crate::rsi::specimen_round::feedback::{
    RoundFeedback, RoundObservation, SCHEMA_ROUND_FEEDBACK, SCHEMA_ROUND_OBSERVATION,
};
use crate::rsi::specimen_round::{RoundRequest, SpecimenRound, SCHEMA_ROUND, SCHEMA_ROUND_REQUEST};
use crate::rsi::{
    CoevolutionReport, CoevolutionRequest, ContextDigest, DebtLedger, DebtTicket, EmergenceReport,
    EmergenceRequest, MachineReport, MachineRequest, ProjectionReport, ProjectionRequest,
    RsiClosedLoop, RsiClosedLoopRequest, RsiCurriculum, RsiCurriculumRequest, RsiDiscovery,
    RsiDiscoveryRequest, RsiExhaustive, RsiExhaustiveRequest, RsiJudgeCalibration, RsiJudgeGain,
    RsiJump, RsiJumpRequest, RsiMetaUtility, RsiProposals, RsiReport, RsiRequest, StorageReport,
    StorageRequest, SubstrateReport, SubstrateRequest, TopologyReal, TopologyRealRequest,
    TopologyTrain, TopologyTrainRequest, SCHEMA_COEVOLUTION_REPORT, SCHEMA_COEVOLUTION_REQUEST,
    SCHEMA_CONTEXT_DIGEST, SCHEMA_DEBT_LEDGER, SCHEMA_DEBT_TICKET, SCHEMA_EMERGENCE_REPORT,
    SCHEMA_EMERGENCE_REQUEST, SCHEMA_MACHINE_REPORT, SCHEMA_MACHINE_REQUEST,
    SCHEMA_PROJECTION_REPORT, SCHEMA_PROJECTION_REQUEST, SCHEMA_RSI_CLOSED_LOOP,
    SCHEMA_RSI_CLOSED_LOOP_REQUEST, SCHEMA_RSI_CURRICULUM, SCHEMA_RSI_CURRICULUM_REQUEST,
    SCHEMA_RSI_DISCOVERY, SCHEMA_RSI_DISCOVERY_REQUEST, SCHEMA_RSI_EXHAUSTIVE,
    SCHEMA_RSI_EXHAUSTIVE_REQUEST, SCHEMA_RSI_JUDGE_CALIBRATION, SCHEMA_RSI_JUDGE_GAIN,
    SCHEMA_RSI_JUMP, SCHEMA_RSI_JUMP_REQUEST, SCHEMA_RSI_META_UTILITY, SCHEMA_RSI_PROPOSALS,
    SCHEMA_RSI_REPORT, SCHEMA_RSI_REQUEST, SCHEMA_STORAGE_REPORT, SCHEMA_STORAGE_REQUEST,
    SCHEMA_SUBSTRATE_REPORT, SCHEMA_SUBSTRATE_REQUEST, SCHEMA_TOPOLOGY_REAL,
    SCHEMA_TOPOLOGY_REAL_REQUEST, SCHEMA_TOPOLOGY_TRAIN, SCHEMA_TOPOLOGY_TRAIN_REQUEST,
};
use crate::{
    ActionRegistry, GateEvidenceCollection, GateEvidenceRequest, GateProposalRequest,
    ImprovementProposal, ImprovementVerdict, InstrumentFaces, InstrumentInvalidation,
    InstrumentState, InvalidationRequest, KernelImproveRequest, KernelImprovementPlan,
    RecursionChain, RecursionChain2, RecursionReport, RecursionReport2, RecursionRequest,
    RecursionRequest2, StateTransition, StateTransition2, SCHEMA_ACTION_REGISTRY,
    SCHEMA_FOUNDRY_CHAIN, SCHEMA_FOUNDRY_CHAIN_2, SCHEMA_GATE_EVIDENCE_COLLECTION,
    SCHEMA_GATE_EVIDENCE_REQUEST, SCHEMA_GATE_PROPOSAL_REQUEST, SCHEMA_IMPROVEMENT_PROPOSAL,
    SCHEMA_IMPROVEMENT_VERDICT, SCHEMA_INSTRUMENT_FACES, SCHEMA_INSTRUMENT_INVALIDATION,
    SCHEMA_INSTRUMENT_STATE, SCHEMA_INVALIDATION_REQUEST, SCHEMA_KERNEL_IMPROVEMENT_PLAN,
    SCHEMA_KERNEL_IMPROVE_REQUEST, SCHEMA_RECURSION_REPORT, SCHEMA_RECURSION_REPORT_2,
    SCHEMA_RECURSION_REQUEST, SCHEMA_RECURSION_REQUEST_2, SCHEMA_STATE_TRANSITION,
    SCHEMA_STATE_TRANSITION_2,
};

/// 可导出的递归契约 kind（R1/R2 范式 + RSI/整机/共进化契约）。
pub const SCHEMA_KINDS: [&str; 98] = [
    "recursion_request",
    "recursion_report",
    "foundry_chain",
    "state_transition",
    "action_registry",
    "instrument_state",
    "instrument_faces",
    "recursion_request_2",
    "recursion_report_2",
    "improvement_proposal",
    "improvement_verdict",
    "gate_proposal_request",
    "instrument_invalidation",
    "instrument_invalidation_request",
    "kernel_improvement_plan",
    "kernel_improve_request",
    "gate_evidence_collection",
    "gate_evidence_request",
    "state_transition_2",
    "foundry_chain_2",
    "rsi_request",
    "rsi_report",
    "rsi_meta_utility",
    "rsi_judge_calibration",
    "rsi_judge_gain",
    "rsi_discovery_request",
    "rsi_discovery",
    "rsi_jump_request",
    "rsi_jump",
    "loop_capture",
    "loop_policy",
    "loop_policy_audit",
    "loop_weight_edit",
    "loop_footprint",
    "loop_distribution",
    "loop_reference_likelihood",
    "loop_efficiency",
    "weight_quant_probe",
    "joint_step_request",
    "joint_step",
    "rsi_proposals",
    "debt_ticket",
    "debt_ledger",
    "rsi_exhaustive_request",
    "rsi_exhaustive",
    "rsi_curriculum_request",
    "rsi_curriculum",
    "coevolution_request",
    "coevolution_report",
    "projection_request",
    "projection_report",
    "machine_request",
    "machine_report",
    "machine_storage_request",
    "machine_storage_report",
    "machine_emergence_request",
    "machine_emergence_report",
    "substrate_request",
    "substrate_report",
    "topology_train_request",
    "topology_train",
    "topology_real_request",
    "topology_real",
    "readout_step_request",
    "cooperative_direction_request",
    "cooperative_direction",
    "cooperative_decision_request",
    "cooperative_decision",
    "readout_step",
    "dynamic_feedback_request",
    "dynamic_feedback",
    "specimen_round_request",
    "specimen_round",
    "specimen_round_observation",
    "specimen_round_feedback",
    "model_create_request",
    "model_capture_request",
    "model_measure_request",
    "model_measurement",
    "model_trajectory_request",
    "model_trajectory",
    "model_search_request",
    "model_search_report",
    "specimen_lab_request",
    "specimen_lab_report",
    "retrieval_probe_request",
    "retrieval_selection_proposal",
    "routing_case",
    "routing_factors",
    "rsi_closed_loop_request",
    "rsi_closed_loop",
    "context_digest",
    "rsi_event",
    "rsi_trigger_proposal",
    "virtual_axis_spec",
    "virtual_edit_proposal",
    "placebo_axis",
    "placebo_reading",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 98] = [
    ("recursion_request", SCHEMA_RECURSION_REQUEST),
    ("recursion_report", SCHEMA_RECURSION_REPORT),
    ("foundry_chain", SCHEMA_FOUNDRY_CHAIN),
    ("state_transition", SCHEMA_STATE_TRANSITION),
    ("action_registry", SCHEMA_ACTION_REGISTRY),
    ("instrument_state", SCHEMA_INSTRUMENT_STATE),
    ("instrument_faces", SCHEMA_INSTRUMENT_FACES),
    ("recursion_request_2", SCHEMA_RECURSION_REQUEST_2),
    ("recursion_report_2", SCHEMA_RECURSION_REPORT_2),
    ("improvement_proposal", SCHEMA_IMPROVEMENT_PROPOSAL),
    ("improvement_verdict", SCHEMA_IMPROVEMENT_VERDICT),
    ("gate_proposal_request", SCHEMA_GATE_PROPOSAL_REQUEST),
    ("instrument_invalidation", SCHEMA_INSTRUMENT_INVALIDATION),
    (
        "instrument_invalidation_request",
        SCHEMA_INVALIDATION_REQUEST,
    ),
    ("kernel_improvement_plan", SCHEMA_KERNEL_IMPROVEMENT_PLAN),
    ("kernel_improve_request", SCHEMA_KERNEL_IMPROVE_REQUEST),
    ("gate_evidence_collection", SCHEMA_GATE_EVIDENCE_COLLECTION),
    ("gate_evidence_request", SCHEMA_GATE_EVIDENCE_REQUEST),
    ("state_transition_2", SCHEMA_STATE_TRANSITION_2),
    ("foundry_chain_2", SCHEMA_FOUNDRY_CHAIN_2),
    ("rsi_request", SCHEMA_RSI_REQUEST),
    ("rsi_report", SCHEMA_RSI_REPORT),
    ("rsi_meta_utility", SCHEMA_RSI_META_UTILITY),
    ("rsi_judge_calibration", SCHEMA_RSI_JUDGE_CALIBRATION),
    ("rsi_judge_gain", SCHEMA_RSI_JUDGE_GAIN),
    ("rsi_discovery_request", SCHEMA_RSI_DISCOVERY_REQUEST),
    ("rsi_discovery", SCHEMA_RSI_DISCOVERY),
    ("rsi_jump_request", SCHEMA_RSI_JUMP_REQUEST),
    ("rsi_jump", SCHEMA_RSI_JUMP),
    ("loop_capture", crate::rsi::loop_policy::CAPTURE),
    ("loop_policy", crate::rsi::loop_policy::POLICY),
    ("loop_policy_audit", crate::rsi::loop_policy::AUDIT),
    ("loop_weight_edit", crate::rsi::hidden_edit::REPORT),
    ("loop_footprint", crate::rsi::hidden_edit::FOOTPRINT),
    ("loop_distribution", crate::rsi::loop_distribution::REPORT),
    (
        "loop_reference_likelihood",
        crate::rsi::loop_distribution::REFERENCE_LIKELIHOOD,
    ),
    ("loop_efficiency", crate::rsi::loop_efficiency::REPORT),
    (
        "weight_quant_probe",
        crate::rsi::loop_efficiency::QUANT_PROBE,
    ),
    (
        "joint_step_request",
        crate::rsi::cooperative_edit::JOINT_REQUEST,
    ),
    ("joint_step", crate::rsi::cooperative_edit::JOINT_RESULT),
    ("rsi_proposals", SCHEMA_RSI_PROPOSALS),
    ("debt_ticket", SCHEMA_DEBT_TICKET),
    ("debt_ledger", SCHEMA_DEBT_LEDGER),
    ("rsi_exhaustive_request", SCHEMA_RSI_EXHAUSTIVE_REQUEST),
    ("rsi_exhaustive", SCHEMA_RSI_EXHAUSTIVE),
    ("rsi_curriculum_request", SCHEMA_RSI_CURRICULUM_REQUEST),
    ("rsi_curriculum", SCHEMA_RSI_CURRICULUM),
    ("coevolution_request", SCHEMA_COEVOLUTION_REQUEST),
    ("coevolution_report", SCHEMA_COEVOLUTION_REPORT),
    ("projection_request", SCHEMA_PROJECTION_REQUEST),
    ("projection_report", SCHEMA_PROJECTION_REPORT),
    ("machine_request", SCHEMA_MACHINE_REQUEST),
    ("machine_report", SCHEMA_MACHINE_REPORT),
    ("machine_storage_request", SCHEMA_STORAGE_REQUEST),
    ("machine_storage_report", SCHEMA_STORAGE_REPORT),
    ("machine_emergence_request", SCHEMA_EMERGENCE_REQUEST),
    ("machine_emergence_report", SCHEMA_EMERGENCE_REPORT),
    ("substrate_request", SCHEMA_SUBSTRATE_REQUEST),
    ("substrate_report", SCHEMA_SUBSTRATE_REPORT),
    ("topology_train_request", SCHEMA_TOPOLOGY_TRAIN_REQUEST),
    ("topology_train", SCHEMA_TOPOLOGY_TRAIN),
    ("topology_real_request", SCHEMA_TOPOLOGY_REAL_REQUEST),
    ("topology_real", SCHEMA_TOPOLOGY_REAL),
    ("readout_step_request", SCHEMA_READOUT_STEP_REQUEST),
    ("cooperative_direction_request", SCHEMA_DIRECTION_REQUEST),
    ("cooperative_direction", SCHEMA_DIRECTION),
    ("cooperative_decision_request", SCHEMA_DECISION_REQUEST),
    ("cooperative_decision", SCHEMA_DECISION),
    ("readout_step", SCHEMA_READOUT_STEP),
    ("dynamic_feedback_request", SCHEMA_DYNAMIC_FEEDBACK_REQUEST),
    ("dynamic_feedback", SCHEMA_DYNAMIC_FEEDBACK),
    ("specimen_round_request", SCHEMA_ROUND_REQUEST),
    ("specimen_round", SCHEMA_ROUND),
    ("specimen_round_observation", SCHEMA_ROUND_OBSERVATION),
    ("specimen_round_feedback", SCHEMA_ROUND_FEEDBACK),
    ("model_create_request", SCHEMA_MODEL_CREATE_REQUEST),
    ("model_capture_request", SCHEMA_MODEL_CAPTURE_REQUEST),
    ("model_measure_request", SCHEMA_MODEL_MEASURE_REQUEST),
    ("model_measurement", SCHEMA_MODEL_MEASUREMENT),
    ("model_trajectory_request", SCHEMA_MODEL_TRAJECTORY_REQUEST),
    ("model_trajectory", SCHEMA_MODEL_TRAJECTORY),
    ("model_search_request", SCHEMA_MODEL_SEARCH_REQUEST),
    ("model_search_report", SCHEMA_MODEL_SEARCH_REPORT),
    ("specimen_lab_request", SCHEMA_SPECIMEN_LAB_REQUEST),
    ("specimen_lab_report", SCHEMA_SPECIMEN_LAB_REPORT),
    ("retrieval_probe_request", SCHEMA_PROBE_REQUEST),
    ("retrieval_selection_proposal", SCHEMA_SELECTION_PROPOSAL),
    ("routing_case", SCHEMA_ROUTING_CASE),
    ("routing_factors", SCHEMA_ROUTING_FACTORS),
    ("rsi_closed_loop_request", SCHEMA_RSI_CLOSED_LOOP_REQUEST),
    ("rsi_closed_loop", SCHEMA_RSI_CLOSED_LOOP),
    ("context_digest", SCHEMA_CONTEXT_DIGEST),
    ("rsi_event", SCHEMA_RSI_EVENT),
    ("rsi_trigger_proposal", SCHEMA_RSI_TRIGGER_PROPOSAL),
    ("virtual_axis_spec", SCHEMA_VIRTUAL_AXIS_SPEC),
    ("virtual_edit_proposal", SCHEMA_VIRTUAL_EDIT_PROPOSAL),
    ("placebo_axis", SCHEMA_PLACEBO_AXIS),
    ("placebo_reading", "atlas.placebo_reading/1"),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "recursion_request" => serde_json::to_value(schema_for!(RecursionRequest)).ok(),
        "recursion_report" => serde_json::to_value(schema_for!(RecursionReport)).ok(),
        "foundry_chain" => serde_json::to_value(schema_for!(RecursionChain)).ok(),
        "state_transition" => serde_json::to_value(schema_for!(StateTransition)).ok(),
        "action_registry" => serde_json::to_value(schema_for!(ActionRegistry)).ok(),
        "instrument_state" => serde_json::to_value(schema_for!(InstrumentState)).ok(),
        "instrument_faces" => serde_json::to_value(schema_for!(InstrumentFaces)).ok(),
        "recursion_request_2" => serde_json::to_value(schema_for!(RecursionRequest2)).ok(),
        "recursion_report_2" => serde_json::to_value(schema_for!(RecursionReport2)).ok(),
        "improvement_proposal" => serde_json::to_value(schema_for!(ImprovementProposal)).ok(),
        "improvement_verdict" => serde_json::to_value(schema_for!(ImprovementVerdict)).ok(),
        "gate_proposal_request" => serde_json::to_value(schema_for!(GateProposalRequest)).ok(),
        "instrument_invalidation" => serde_json::to_value(schema_for!(InstrumentInvalidation)).ok(),
        "instrument_invalidation_request" => {
            serde_json::to_value(schema_for!(InvalidationRequest)).ok()
        }
        "kernel_improvement_plan" => serde_json::to_value(schema_for!(KernelImprovementPlan)).ok(),
        "kernel_improve_request" => serde_json::to_value(schema_for!(KernelImproveRequest)).ok(),
        "gate_evidence_collection" => {
            serde_json::to_value(schema_for!(GateEvidenceCollection)).ok()
        }
        "gate_evidence_request" => serde_json::to_value(schema_for!(GateEvidenceRequest)).ok(),
        "state_transition_2" => serde_json::to_value(schema_for!(StateTransition2)).ok(),
        "foundry_chain_2" => serde_json::to_value(schema_for!(RecursionChain2)).ok(),
        "rsi_request" => serde_json::to_value(schema_for!(RsiRequest)).ok(),
        "rsi_report" => serde_json::to_value(schema_for!(RsiReport)).ok(),
        "rsi_meta_utility" => serde_json::to_value(schema_for!(RsiMetaUtility)).ok(),
        "rsi_judge_calibration" => serde_json::to_value(schema_for!(RsiJudgeCalibration)).ok(),
        "rsi_judge_gain" => serde_json::to_value(schema_for!(RsiJudgeGain)).ok(),
        "rsi_discovery_request" => serde_json::to_value(schema_for!(RsiDiscoveryRequest)).ok(),
        "rsi_discovery" => serde_json::to_value(schema_for!(RsiDiscovery)).ok(),
        "rsi_jump_request" => serde_json::to_value(schema_for!(RsiJumpRequest)).ok(),
        "rsi_jump" => serde_json::to_value(schema_for!(RsiJump)).ok(),
        "loop_capture" => serde_json::to_value(schema_for!(crate::rsi::loop_policy::Capture)).ok(),
        "loop_policy" => serde_json::to_value(schema_for!(crate::rsi::loop_policy::Policy)).ok(),
        "loop_policy_audit" => {
            serde_json::to_value(schema_for!(crate::rsi::loop_policy::Audit)).ok()
        }
        "loop_weight_edit" => {
            serde_json::to_value(schema_for!(crate::rsi::hidden_edit::Report)).ok()
        }
        "loop_footprint" => {
            serde_json::to_value(schema_for!(crate::rsi::hidden_edit::Footprint)).ok()
        }
        "loop_distribution" => {
            serde_json::to_value(schema_for!(crate::rsi::loop_distribution::Report)).ok()
        }
        "loop_reference_likelihood" => serde_json::to_value(schema_for!(
            crate::rsi::loop_distribution::ReferenceLikelihood
        ))
        .ok(),
        "loop_efficiency" => {
            serde_json::to_value(schema_for!(crate::rsi::loop_efficiency::Report)).ok()
        }
        "weight_quant_probe" => {
            serde_json::to_value(schema_for!(crate::rsi::loop_efficiency::Report)).ok()
        }
        "joint_step_request" => {
            serde_json::to_value(schema_for!(crate::rsi::cooperative_edit::JointRequest)).ok()
        }
        "joint_step" => {
            serde_json::to_value(schema_for!(crate::rsi::cooperative_edit::JointResult)).ok()
        }
        "rsi_proposals" => serde_json::to_value(schema_for!(RsiProposals)).ok(),
        "debt_ticket" => serde_json::to_value(schema_for!(DebtTicket)).ok(),
        "debt_ledger" => serde_json::to_value(schema_for!(DebtLedger)).ok(),
        "rsi_exhaustive_request" => serde_json::to_value(schema_for!(RsiExhaustiveRequest)).ok(),
        "rsi_exhaustive" => serde_json::to_value(schema_for!(RsiExhaustive)).ok(),
        "rsi_curriculum_request" => serde_json::to_value(schema_for!(RsiCurriculumRequest)).ok(),
        "rsi_curriculum" => serde_json::to_value(schema_for!(RsiCurriculum)).ok(),
        "coevolution_request" => serde_json::to_value(schema_for!(CoevolutionRequest)).ok(),
        "coevolution_report" => serde_json::to_value(schema_for!(CoevolutionReport)).ok(),
        "projection_request" => serde_json::to_value(schema_for!(ProjectionRequest)).ok(),
        "projection_report" => serde_json::to_value(schema_for!(ProjectionReport)).ok(),
        "machine_request" => serde_json::to_value(schema_for!(MachineRequest)).ok(),
        "machine_report" => serde_json::to_value(schema_for!(MachineReport)).ok(),
        "machine_storage_request" => serde_json::to_value(schema_for!(StorageRequest)).ok(),
        "machine_storage_report" => serde_json::to_value(schema_for!(StorageReport)).ok(),
        "machine_emergence_request" => serde_json::to_value(schema_for!(EmergenceRequest)).ok(),
        "machine_emergence_report" => serde_json::to_value(schema_for!(EmergenceReport)).ok(),
        "substrate_request" => serde_json::to_value(schema_for!(SubstrateRequest)).ok(),
        "substrate_report" => serde_json::to_value(schema_for!(SubstrateReport)).ok(),
        "topology_train_request" => serde_json::to_value(schema_for!(TopologyTrainRequest)).ok(),
        "topology_train" => serde_json::to_value(schema_for!(TopologyTrain)).ok(),
        "topology_real_request" => serde_json::to_value(schema_for!(TopologyRealRequest)).ok(),
        "topology_real" => serde_json::to_value(schema_for!(TopologyReal)).ok(),
        "readout_step_request" => serde_json::to_value(schema_for!(ReadoutStepRequest)).ok(),
        "cooperative_direction_request" => serde_json::to_value(schema_for!(DirectionRequest)).ok(),
        "cooperative_direction" => serde_json::to_value(schema_for!(Direction)).ok(),
        "cooperative_decision_request" => serde_json::to_value(schema_for!(DecisionRequest)).ok(),
        "cooperative_decision" => serde_json::to_value(schema_for!(Decision)).ok(),
        "readout_step" => serde_json::to_value(schema_for!(ReadoutStep)).ok(),
        "dynamic_feedback_request" => {
            serde_json::to_value(schema_for!(DynamicFeedbackRequest)).ok()
        }
        "dynamic_feedback" => serde_json::to_value(schema_for!(DynamicFeedback)).ok(),
        "specimen_round_request" => serde_json::to_value(schema_for!(RoundRequest)).ok(),
        "specimen_round" => serde_json::to_value(schema_for!(SpecimenRound)).ok(),
        "specimen_round_observation" => serde_json::to_value(schema_for!(RoundObservation)).ok(),
        "specimen_round_feedback" => serde_json::to_value(schema_for!(RoundFeedback)).ok(),
        "model_create_request" => serde_json::to_value(schema_for!(ModelCreateRequest)).ok(),
        "model_capture_request" => serde_json::to_value(schema_for!(ModelCaptureRequest)).ok(),
        "model_measure_request" => serde_json::to_value(schema_for!(ModelMeasureRequest)).ok(),
        "model_measurement" => serde_json::to_value(schema_for!(ModelMeasurement)).ok(),
        "model_trajectory_request" => serde_json::to_value(schema_for!(TrajectoryRequest)).ok(),
        "model_trajectory" => serde_json::to_value(schema_for!(TrajectoryMeasurement)).ok(),
        "model_search_request" => serde_json::to_value(schema_for!(ModelSearchRequest)).ok(),
        "model_search_report" => serde_json::to_value(schema_for!(ModelSearchReport)).ok(),
        "specimen_lab_request" => serde_json::to_value(schema_for!(LabRequest)).ok(),
        "specimen_lab_report" => serde_json::to_value(schema_for!(LabReport)).ok(),
        "retrieval_probe_request" => serde_json::to_value(schema_for!(ProbeRequest)).ok(),
        "retrieval_selection_proposal" => serde_json::to_value(schema_for!(SelectionProposal)).ok(),
        "routing_case" => serde_json::to_value(schema_for!(RoutingCase)).ok(),
        "routing_factors" => serde_json::to_value(schema_for!(RoutingFactors)).ok(),
        "rsi_closed_loop_request" => serde_json::to_value(schema_for!(RsiClosedLoopRequest)).ok(),
        "rsi_closed_loop" => serde_json::to_value(schema_for!(RsiClosedLoop)).ok(),
        "context_digest" => serde_json::to_value(schema_for!(ContextDigest)).ok(),
        "rsi_event" => serde_json::to_value(schema_for!(RsiEvent)).ok(),
        "rsi_trigger_proposal" => serde_json::to_value(schema_for!(RsiTriggerProposal)).ok(),
        "virtual_axis_spec" => serde_json::to_value(schema_for!(VirtualAxisSpec)).ok(),
        "virtual_edit_proposal" => serde_json::to_value(schema_for!(VirtualEditProposal)).ok(),
        "placebo_axis" => serde_json::to_value(schema_for!(PlaceboAxis)).ok(),
        "placebo_reading" => serde_json::to_value(schema_for!(PlaceboReading)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
