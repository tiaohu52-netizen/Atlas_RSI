//! 后端契约的 JSON Schema 生成。
//!
//! 唯一源头是 Rust 类型；开放词表（quantity / pathway / unit / kind）在 schema 里
//! 都是 `string`，不把 Atlas 的已知集合写成封闭世界。

use schemars::schema_for;
use serde_json::Value;

use crate::contract::{
    BackendManifest, BackendRequest, BackendResult, BackendSelection};
use crate::{
    SCHEMA_BACKEND, SCHEMA_BACKEND_MANIFEST_SET, SCHEMA_BACKEND_REQUEST, SCHEMA_BACKEND_RESULT,
    SCHEMA_BACKEND_RESULT_VALIDATION, SCHEMA_BACKEND_SELECTION,
};

/// 可导出的后端契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "backend",
    "backend_request",
    "backend_result",
    "backend_selection",
    "backend_manifest_set",
    "backend_result_validation",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    ("backend", SCHEMA_BACKEND),
    ("backend_request", SCHEMA_BACKEND_REQUEST),
    ("backend_result", SCHEMA_BACKEND_RESULT),
    ("backend_selection", SCHEMA_BACKEND_SELECTION),
    ("backend_manifest_set", SCHEMA_BACKEND_MANIFEST_SET),
    ("backend_result_validation", SCHEMA_BACKEND_RESULT_VALIDATION),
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
        "backend" => serde_json::to_value(schema_for!(BackendManifest)).ok(),
        "backend_request" => serde_json::to_value(schema_for!(BackendRequest)).ok(),
        "backend_result" => serde_json::to_value(schema_for!(BackendResult)).ok(),
        "backend_selection" => serde_json::to_value(schema_for!(BackendSelection)).ok(),
        "backend_manifest_set" => {
            serde_json::to_value(schema_for!(Vec<BackendManifest>)).ok()
        }
        // 违规清单就是 BackendResult::violations 的返回类型，不另设结构。
        "backend_result_validation" => serde_json::to_value(schema_for!(Vec<String>)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
