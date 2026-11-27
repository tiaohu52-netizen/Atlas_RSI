//! `atlas.role` 输入/输出的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{ImpactInput, ImpactOutput, SCHEMA_IMPACT, SCHEMA_IMPACT_INPUT};

/// 可导出的角色契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["role_impacts_input", "role_impacts"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("role_impacts_input", SCHEMA_IMPACT_INPUT),
    ("role_impacts", SCHEMA_IMPACT),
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
        "role_impacts_input" => serde_json::to_value(schema_for!(ImpactInput)).ok(),
        "role_impacts" => serde_json::to_value(schema_for!(ImpactOutput)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
