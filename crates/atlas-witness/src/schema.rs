//! `atlas.witness_*` 的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    WitnessCandidate, WitnessRequest, WitnessSet, SCHEMA_CANDIDATE, SCHEMA_REQUEST,
    SCHEMA_WITNESS_SET,
};

/// 可导出的见证契约 kind。
pub const SCHEMA_KINDS: [&str; 3] = [
    "witness_search_request",
    "witness_search_candidate",
    "witness_search_set",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 3] = [
    ("witness_search_request", SCHEMA_REQUEST),
    ("witness_search_candidate", SCHEMA_CANDIDATE),
    ("witness_search_set", SCHEMA_WITNESS_SET),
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
        "witness_search_request" => serde_json::to_value(schema_for!(WitnessRequest)).ok(),
        "witness_search_candidate" => serde_json::to_value(schema_for!(WitnessCandidate)).ok(),
        "witness_search_set" => serde_json::to_value(schema_for!(WitnessSet)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
