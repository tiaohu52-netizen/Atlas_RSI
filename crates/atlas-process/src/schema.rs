//! Process schema registration and validation adapters.

use schemars::schema_for;
use serde_json::Value;

/// Top-level process artifact kinds.
pub const SCHEMA_KINDS: [&str; 24] = [
    "process_batch",
    "process_benchmark_arm",
    "process_region_measures",
    "capture_taps",
    "capture_result",
    "unit_evaluate_request",
    "unit_result",
    "unit_transport_request",
    "unit_transport",
    "unit_composition_request",
    "unit_composition",
    "function_candidates_request",
    "function_candidate",
    "function_candidates_result",
    "explanation_obligation",
    "obligation_ledger",
    "obligation_report",
    "unit_trajectory_request",
    "unit_trajectory",
    "process_validation",
    "process_fork_comparison",
    "process_persistent_comparison",
    "process_benchmark_comparison",
    "process_region_selection",
];
/// Kind to schema id mapping. Registered in atlas-registry.
pub const SCHEMA_IDS: [(&str, &str); 24] = [
    ("process_batch", crate::SCHEMA_PROCESS_BATCH),
    (
        "process_benchmark_arm",
        crate::SCHEMA_PROCESS_BENCHMARK_ARM,
    ),
    (
        "process_region_measures",
        crate::SCHEMA_PROCESS_REGION_MEASURES,
    ),
    ("capture_taps", crate::SCHEMA_CAPTURE_TAPS),
    ("capture_result", crate::SCHEMA_CAPTURE_RESULT),
    ("unit_evaluate_request", crate::SCHEMA_UNIT_EVALUATE_REQUEST),
    ("unit_result", crate::SCHEMA_UNIT_RESULT),
    ("unit_transport_request", crate::SCHEMA_UNIT_TRANSPORT_REQUEST),
    ("unit_transport", crate::SCHEMA_UNIT_TRANSPORT),
    ("unit_composition_request", crate::SCHEMA_UNIT_COMPOSITION_REQUEST),
    ("unit_composition", crate::SCHEMA_UNIT_COMPOSITION),
    (
        "function_candidates_request",
        crate::SCHEMA_FUNCTION_CANDIDATES_REQUEST,
    ),
    ("function_candidate", crate::SCHEMA_FUNCTION_CANDIDATE),
    (
        "function_candidates_result",
        crate::SCHEMA_FUNCTION_CANDIDATES_RESULT,
    ),
    (
        "explanation_obligation",
        crate::SCHEMA_EXPLANATION_OBLIGATION,
    ),
    ("obligation_ledger", crate::SCHEMA_OBLIGATION_LEDGER),
    ("obligation_report", crate::SCHEMA_OBLIGATION_REPORT),
    (
        "unit_trajectory_request",
        crate::SCHEMA_UNIT_TRAJECTORY_REQUEST,
    ),
    ("unit_trajectory", crate::SCHEMA_UNIT_TRAJECTORY),
    ("process_validation", crate::SCHEMA_PROCESS_VALIDATION),
    (
        "process_fork_comparison",
        crate::SCHEMA_PROCESS_FORK_COMPARISON,
    ),
    (
        "process_persistent_comparison",
        crate::SCHEMA_PROCESS_PERSISTENT_COMPARISON,
    ),
    (
        "process_benchmark_comparison",
        crate::SCHEMA_PROCESS_BENCHMARK_COMPARISON,
    ),
    ("process_region_selection", crate::SCHEMA_PROCESS_REGION_SELECTION),
];

/// Generate the schema from the authoritative Rust contract.
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "process_batch" => schema_for!(crate::ProcessBatch),
        "process_benchmark_arm" => schema_for!(crate::BenchmarkArm),
        "process_region_measures" => schema_for!(Vec<crate::RegionMeasure>),
        "capture_taps" => schema_for!(crate::CaptureDeclaration),
        "capture_result" => schema_for!(crate::TapResult),
        "unit_evaluate_request" => schema_for!(crate::UnitEvaluateRequest),
        "unit_result" => schema_for!(crate::UnitResult),
        "unit_transport_request" => schema_for!(crate::UnitTransportRequest),
        "unit_transport" => schema_for!(crate::UnitTransportResult),
        "unit_composition_request" => schema_for!(crate::UnitCompositionRequest),
        "unit_composition" => schema_for!(crate::UnitCompositionResult),
        "function_candidates_request" => schema_for!(crate::FunctionCandidatesRequest),
        "function_candidate" => schema_for!(crate::FunctionCandidate),
        "function_candidates_result" => schema_for!(crate::FunctionCandidatesResult),
        "explanation_obligation" => schema_for!(crate::ExplanationObligation),
        "obligation_ledger" => schema_for!(crate::ObligationLedger),
        "obligation_report" => schema_for!(crate::ObligationReport),
        "unit_trajectory_request" => schema_for!(crate::UnitTrajectoryRequest),
        "unit_trajectory" => schema_for!(crate::UnitTrajectoryResult),
        "process_validation" => schema_for!(crate::ValidationReport),
        "process_fork_comparison" => schema_for!(crate::ForkComparison),
        "process_persistent_comparison" => schema_for!(crate::PersistentComparison),
        "process_benchmark_comparison" => schema_for!(crate::BenchmarkContrast),
        "process_region_selection" => schema_for!(Vec<crate::RegionMeasure>),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("process schema is JSON serializable"))
}

/// Kind for a registered schema id.
pub fn kind_of_schema(id: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, schema)| *schema == id)
        .map(|(kind, _)| *kind)
}

/// Semantic validation after schema parsing; a report is not a scientific pass.
pub fn validation_report(value: &Value) -> Result<crate::ValidationReport, serde_json::Error> {
    serde_json::from_value::<crate::ProcessBatch>(value.clone()).map(|batch| batch.validate())
}
