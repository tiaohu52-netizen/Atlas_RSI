//! Registered hand-calc contract ids and JSON Schema snapshots.
//!
//! The registry owns the merge table; this module owns the ids. The schema
//! is always generated from the Rust type — never hand-written.

use schemars::schema_for;
use serde_json::Value;

use crate::{
    HandcalcCheckReport, HandcalcEdge, HandcalcEvidence, HandcalcLoop, HandcalcOpenRequest,
    HandcalcReceipt, HandcalcRequest, HandcalcResult, SCHEMA_HANDCALC_CHECK_REPORT,
    SCHEMA_HANDCALC_EDGE, SCHEMA_HANDCALC_EVIDENCE, SCHEMA_HANDCALC_LOOP,
    SCHEMA_HANDCALC_OPEN_REQUEST, SCHEMA_HANDCALC_RECEIPT, SCHEMA_HANDCALC_REQUEST,
    SCHEMA_HANDCALC_RESULT,
};

/// Registered artifact kinds.
pub const SCHEMA_KINDS: [&str; 8] = [
    "handcalc_loop",
    "handcalc_edge",
    "handcalc_evidence",
    "handcalc_receipt",
    "handcalc_check_report",
    "handcalc_open_request",
    "handcalc_request",
    "handcalc_result",
];

/// `(kind, schema id)` pairs.
pub const SCHEMA_IDS: [(&str, &str); 8] = [
    ("handcalc_loop", SCHEMA_HANDCALC_LOOP),
    ("handcalc_edge", SCHEMA_HANDCALC_EDGE),
    ("handcalc_evidence", SCHEMA_HANDCALC_EVIDENCE),
    ("handcalc_receipt", SCHEMA_HANDCALC_RECEIPT),
    ("handcalc_check_report", SCHEMA_HANDCALC_CHECK_REPORT),
    ("handcalc_open_request", SCHEMA_HANDCALC_OPEN_REQUEST),
    ("handcalc_request", SCHEMA_HANDCALC_REQUEST),
    ("handcalc_result", SCHEMA_HANDCALC_RESULT),
];

/// JSON Schema for one registered kind.
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "handcalc_loop" => schema_for!(HandcalcLoop),
        "handcalc_edge" => schema_for!(HandcalcEdge),
        "handcalc_evidence" => schema_for!(HandcalcEvidence),
        "handcalc_receipt" => schema_for!(HandcalcReceipt),
        "handcalc_check_report" => schema_for!(HandcalcCheckReport),
        "handcalc_open_request" => schema_for!(HandcalcOpenRequest),
        "handcalc_request" => schema_for!(HandcalcRequest),
        "handcalc_result" => schema_for!(HandcalcResult),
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
