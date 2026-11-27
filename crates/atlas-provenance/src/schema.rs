//! `atlas.identity*` / `atlas.provenance*` 的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    CompareRequest, Identity, IdentityComparison, ProvenanceResolution, ResolveRequest, Witness,
    WitnessRequest, SCHEMA_COMPARE_REQUEST, SCHEMA_COMPARISON, SCHEMA_IDENTITY, SCHEMA_REQUEST,
    SCHEMA_RESOLUTION, SCHEMA_WITNESS, SCHEMA_WITNESS_REQUEST,
};

/// 可导出的 provenance 契约 kind。
pub const SCHEMA_KINDS: [&str; 7] = [
    "identity",
    "provenance_request",
    "provenance_resolution",
    "identity_compare_request",
    "identity_comparison",
    "provenance_witness_request",
    "provenance_witness",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 7] = [
    ("identity", SCHEMA_IDENTITY),
    ("provenance_request", SCHEMA_REQUEST),
    ("provenance_resolution", SCHEMA_RESOLUTION),
    ("identity_compare_request", SCHEMA_COMPARE_REQUEST),
    ("identity_comparison", SCHEMA_COMPARISON),
    ("provenance_witness_request", SCHEMA_WITNESS_REQUEST),
    ("provenance_witness", SCHEMA_WITNESS),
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
        "identity" => serde_json::to_value(schema_for!(Identity)).ok(),
        "provenance_request" => serde_json::to_value(schema_for!(ResolveRequest)).ok(),
        "provenance_resolution" => serde_json::to_value(schema_for!(ProvenanceResolution)).ok(),
        "identity_compare_request" => serde_json::to_value(schema_for!(CompareRequest)).ok(),
        "identity_comparison" => serde_json::to_value(schema_for!(IdentityComparison)).ok(),
        "provenance_witness_request" => serde_json::to_value(schema_for!(WitnessRequest)).ok(),
        "provenance_witness" => serde_json::to_value(schema_for!(Witness)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
