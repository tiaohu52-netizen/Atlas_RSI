//! Registered session contract ids and JSON Schema snapshots.

use crate::measurement::{
    MeasurementArtifact, MeasurementEnsemble, MeasurementPlan, MeasurementRoute, MeasurementRun,
    MeasurementSession, SCHEMA_MEASUREMENT_ARTIFACT, SCHEMA_MEASUREMENT_ENSEMBLE,
    SCHEMA_MEASUREMENT_PLAN, SCHEMA_MEASUREMENT_ROUTE, SCHEMA_MEASUREMENT_RUN,
    SCHEMA_MEASUREMENT_SESSION,
};
use crate::{
    ModelView, Session, SessionAppendRequest, SessionOpenRequest, SessionRevalidateRequest,
    SessionRevalidation, SessionReport, SCHEMA_MODEL_VIEW, SCHEMA_SESSION,
    SCHEMA_SESSION_APPEND_REQUEST, SCHEMA_SESSION_OPEN_REQUEST, SCHEMA_SESSION_REPORT,
    SCHEMA_SESSION_REVALIDATE_REQUEST, SCHEMA_SESSION_REVALIDATION,
};
use schemars::schema_for;
use serde_json::Value;

/// Registered artifact kinds.
pub const SCHEMA_KINDS: [&str; 13] = [
    "model_view",
    "session",
    "session_report",
    "session_revalidation",
    "session_open_request",
    "session_append_request",
    "session_revalidate_request",
    "measurement_session",
    "measurement_artifact",
    "measurement_plan",
    "measurement_run",
    "measurement_route",
    "measurement_ensemble",
];

/// `(kind, schema id)` pairs.
pub const SCHEMA_IDS: [(&str, &str); 13] = [
    ("model_view", SCHEMA_MODEL_VIEW),
    ("session", SCHEMA_SESSION),
    ("session_report", SCHEMA_SESSION_REPORT),
    ("session_revalidation", SCHEMA_SESSION_REVALIDATION),
    ("session_open_request", SCHEMA_SESSION_OPEN_REQUEST),
    ("session_append_request", SCHEMA_SESSION_APPEND_REQUEST),
    (
        "session_revalidate_request",
        SCHEMA_SESSION_REVALIDATE_REQUEST,
    ),
    ("measurement_session", SCHEMA_MEASUREMENT_SESSION),
    ("measurement_artifact", SCHEMA_MEASUREMENT_ARTIFACT),
    ("measurement_plan", SCHEMA_MEASUREMENT_PLAN),
    ("measurement_run", SCHEMA_MEASUREMENT_RUN),
    ("measurement_route", SCHEMA_MEASUREMENT_ROUTE),
    ("measurement_ensemble", SCHEMA_MEASUREMENT_ENSEMBLE),
];

/// JSON Schema for one registered kind.
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "model_view" => schema_for!(ModelView),
        "session" => schema_for!(Session),
        "session_report" => schema_for!(SessionReport),
        "session_revalidation" => schema_for!(SessionRevalidation),
        "session_open_request" => schema_for!(SessionOpenRequest),
        "session_append_request" => schema_for!(SessionAppendRequest),
        "session_revalidate_request" => schema_for!(SessionRevalidateRequest),
        "measurement_session" => schema_for!(MeasurementSession),
        "measurement_artifact" => schema_for!(MeasurementArtifact),
        "measurement_plan" => schema_for!(MeasurementPlan),
        "measurement_run" => schema_for!(MeasurementRun),
        "measurement_route" => schema_for!(MeasurementRoute),
        "measurement_ensemble" => schema_for!(MeasurementEnsemble),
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
