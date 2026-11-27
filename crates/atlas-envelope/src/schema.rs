//! Registered contract ids and JSON Schema snapshots for the envelope family.

use crate::contract::*;
use schemars::schema_for;
use serde_json::Value;

/// Envelope declaration embedded in `atlas.answerable_request/1`.
pub const SCHEMA_ANSWERABLE_ENVELOPE: &str = "atlas.answerable_envelope/1";
/// Evidence summary embedded in `atlas.answerable_request/1`.
pub const SCHEMA_EVIDENCE_SUMMARY: &str = "atlas.evidence_summary/1";
/// Conclusion record embedded in `atlas.revalidation_request/1`.
pub const SCHEMA_CONCLUSION_RECORD: &str = "atlas.conclusion_record/1";
/// Model change embedded in `atlas.revalidation_request/1`.
pub const SCHEMA_MODEL_CHANGE: &str = "atlas.model_change/1";
/// Measurement protocol embedded in `atlas.sensitivity_request/1`.
pub const SCHEMA_METHOD_PROTOCOL: &str = "atlas.method_protocol/1";

/// Answerability request.
pub const SCHEMA_ANSWERABLE_REQUEST: &str = "atlas.answerable_request/1";
/// Answerability assessment.
pub const SCHEMA_EVIDENCE_ASSESSMENT: &str = "atlas.evidence_assessment/1";
/// Revalidation request.
pub const SCHEMA_REVALIDATION_REQUEST: &str = "atlas.revalidation_request/1";
/// Update assessment.
pub const SCHEMA_UPDATE_ASSESSMENT: &str = "atlas.update_assessment/1";
/// Witness search request.
pub const SCHEMA_WITNESS_REQUEST: &str = "atlas.witness_request/1";
/// Executable witness.
pub const SCHEMA_EXECUTABLE_WITNESS: &str = "atlas.executable_witness/1";
/// Method sensitivity request.
pub const SCHEMA_SENSITIVITY_REQUEST: &str = "atlas.sensitivity_request/1";
/// Method sensitivity artifact.
pub const SCHEMA_METHOD_SENSITIVITY: &str = "atlas.method_sensitivity/1";

/// Registered artifact kinds.
pub const SCHEMA_KINDS: [&str; 8] = [
    "answerable_request",
    "evidence_assessment",
    "revalidation_request",
    "update_assessment",
    "witness_request",
    "executable_witness",
    "sensitivity_request",
    "method_sensitivity",
];

/// `(kind, schema id)` pairs.
pub const SCHEMA_IDS: [(&str, &str); 8] = [
    ("answerable_request", SCHEMA_ANSWERABLE_REQUEST),
    ("evidence_assessment", SCHEMA_EVIDENCE_ASSESSMENT),
    ("revalidation_request", SCHEMA_REVALIDATION_REQUEST),
    ("update_assessment", SCHEMA_UPDATE_ASSESSMENT),
    ("witness_request", SCHEMA_WITNESS_REQUEST),
    ("executable_witness", SCHEMA_EXECUTABLE_WITNESS),
    ("sensitivity_request", SCHEMA_SENSITIVITY_REQUEST),
    ("method_sensitivity", SCHEMA_METHOD_SENSITIVITY),
];

/// JSON Schema for one registered kind.
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "answerable_request" => schema_for!(AnswerableRequest),
        "evidence_assessment" => schema_for!(EvidenceAssessment),
        "revalidation_request" => schema_for!(RevalidationRequest),
        "update_assessment" => schema_for!(UpdateAssessment),
        "witness_request" => schema_for!(WitnessRequest),
        "executable_witness" => schema_for!(ExecutableWitness),
        "sensitivity_request" => schema_for!(SensitivityRequest),
        "method_sensitivity" => schema_for!(MethodSensitivity),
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
