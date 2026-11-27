//! 访问层级契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 每份 kind 都由本 crate 的真实类型生成（schemars）。

use schemars::schema_for;
use serde_json::Value;

use crate::access_level::{AccessLevelReport, AccessLevelRequest};
use crate::{SCHEMA_ACCESS_LEVEL, SCHEMA_ACCESS_LEVEL_REPORT};

/// 可导出的访问层级 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["access_level_contract", "access_level_report"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("access_level_contract", SCHEMA_ACCESS_LEVEL),
    ("access_level_report", SCHEMA_ACCESS_LEVEL_REPORT),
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
        "access_level_contract" => schema_for!(AccessLevelRequest),
        "access_level_report" => schema_for!(AccessLevelReport),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("access level schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
