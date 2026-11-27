//! `atlas.revision*` 的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 三份 kind 都由本 crate 的真实类型生成：一份输入端口与两份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::revision::{AgmReading, ConsistentReading, RevisionRequest};
use crate::{SCHEMA_REVISION_AGM, SCHEMA_REVISION_CONSISTENT, SCHEMA_REVISION_REQUEST};

/// 可导出的 revision 契约 kind。
pub const SCHEMA_KINDS: [&str; 3] = [
    "revision_request",
    "revision_agm",
    "revision_consistent",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 3] = [
    ("revision_request", SCHEMA_REVISION_REQUEST),
    ("revision_agm", SCHEMA_REVISION_AGM),
    ("revision_consistent", SCHEMA_REVISION_CONSISTENT),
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
    let schema = match kind {
        "revision_request" => schema_for!(RevisionRequest),
        "revision_agm" => schema_for!(AgmReading),
        "revision_consistent" => schema_for!(ConsistentReading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("revision schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
