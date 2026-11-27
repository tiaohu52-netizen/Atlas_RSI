//! Compare process observations from model runs supplied by a caller.
//!
//! The functions retain observations, functional changes, and counterfactual
//! support as separate results. Model loading, interventions, and training are
//! performed by the producer of the supplied measurements.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod benchmark;
mod capture;
mod change;
mod contract;
mod function;
mod obligation;
mod response;
mod trajectory;
mod unit;
#[cfg(feature = "schema")]
pub mod schema;
mod validation;

pub use benchmark::{
    compare_benchmark, select_regions, BenchmarkArm, BenchmarkContrast, BenchmarkItem,
    ItemContrast, RegionMeasure, SCHEMA_PROCESS_BENCHMARK_COMPARISON,
    SCHEMA_PROCESS_REGION_SELECTION,
};
// 其余名字按模块内 `pub` 项补齐。
pub use capture::{
    declaration_violations, alignment_violations, result_violations, CaptureDeclaration,
    CaptureRunRef, HardwareTap, InterventionSpec, PayloadMode, ResultPayload, TapIndex, TapPayload,
    TapPhase, TapResult, TapSelector, TapSpec, TapWhen, SCHEMA_CAPTURE_RESULT, SCHEMA_CAPTURE_TAPS,
};
pub use change::{classify_change, ChangeClassification, ChangeClass, ChangeInput};
pub use contract::{
    CapabilityDecl, EventCoverage, EventKind, EvidenceStatus, ObservationContext, ProcessEvent,
    ProcessRun, Provenance, RealizationRef, ValueObservation, ValuePayload, SCHEMA_PROCESS_EVENT,
    SCHEMA_PROCESS_RUN,
};
pub use function::{
    function_candidates, FunctionCandidate, FunctionCandidatesRequest, FunctionCandidatesResult,
    FunctionGrouping, InterventionEvidence, ResponseProfile, SCHEMA_FUNCTION_CANDIDATE,
    SCHEMA_FUNCTION_CANDIDATES_REQUEST, SCHEMA_FUNCTION_CANDIDATES_RESULT,
};
pub use obligation::{
    ledger_errors, obligation_declaration_errors, obligation_dependency_graph, obligation_errors, obligation_gaps,
    obligation_status, report_errors, ExplanationObligation, ObligationDependencyGraph,
    ObligationEdge, ObligationGap, ObligationLedger, ObligationNode, ObligationReport,
    ObligationView, RequiredEvidence, SCHEMA_EXPLANATION_OBLIGATION, SCHEMA_OBLIGATION_LEDGER,
    SCHEMA_OBLIGATION_REPORT,
};
pub use response::{
    compare_histories, compare_persistent_change, ForkComparison, ForkOutcome,
    PersistentComparison, PersistentOutcome, SCHEMA_PROCESS_FORK_COMPARISON,
    SCHEMA_PROCESS_PERSISTENT_COMPARISON,
};
pub use trajectory::{
    unit_trajectory, TrajectoryObservation, UnitPoint, UnitSeries, UnitTrajectoryRequest,
    UnitTrajectoryResult, SCHEMA_UNIT_TRAJECTORY, SCHEMA_UNIT_TRAJECTORY_REQUEST,
};
pub use unit::{
    compose_units, evaluate_unit, transport_unit, ObservationFn, UnitComposition,
    UnitCompositionRequest, UnitCompositionResult, UnitEvaluateRequest, UnitResponse, UnitResult,
    UnitSignal, UnitTransport, UnitTransportRequest, UnitTransportResult, SCHEMA_UNIT_COMPOSITION,
    SCHEMA_UNIT_COMPOSITION_REQUEST, SCHEMA_UNIT_EVALUATE_REQUEST, SCHEMA_UNIT_RESULT,
    SCHEMA_UNIT_TRANSPORT, SCHEMA_UNIT_TRANSPORT_REQUEST,
};
pub use validation::{ValidationIssue, ValidationReport, SCHEMA_PROCESS_VALIDATION};

#[cfg(feature = "schema")]
pub use schema::{schema_of, validation_report, SCHEMA_IDS, SCHEMA_KINDS};

/// The versioned synthetic process artifact used by the P0 Python/Rust bridge.
pub const SCHEMA_PROCESS_BATCH: &str = "atlas.process_batch/1";

/// One paired benchmark arm.
pub const SCHEMA_PROCESS_BENCHMARK_ARM: &str = "atlas.process_benchmark_arm/1";

/// A measured list of gradient regions.
pub const SCHEMA_PROCESS_REGION_MEASURES: &str = "atlas.process_region_measures/1";

/// A batch of externally recorded events belonging to one declared run.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProcessBatch {
    /// Schema id.
    pub schema: String,
    /// Identity and coverage of the run.
    pub run: ProcessRun,
    /// Events are explicitly ordered by the producing execution record.
    pub events: Vec<ProcessEvent>,
}

impl ProcessBatch {
    /// Validate self-consistency, never whether a claim about a model is true.
    pub fn validate(&self) -> ValidationReport {
        validation::validate_batch(self)
    }

    /// Export the authoritative contract from the Rust type.
    #[cfg(feature = "schema")]
    pub fn json_schema() -> schemars::schema::RootSchema {
        schemars::schema_for!(ProcessBatch)
    }
}

#[cfg(test)]
mod tests;
