//! 组合契约的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::interaction::{CompositionArms, CompositionReading};
use crate::topology::CompositionTopology;
use crate::{SCHEMA_COMPOSITION_REQUEST, SCHEMA_COMPOSITION_TOPOLOGY};

/// 可导出的组合契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = [
    "composition_reading",
    "composition_request",
    "composition_topology",
    "composition_arms",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("composition_reading", crate::SCHEMA_COMPOSITION_READING),
    ("composition_request", SCHEMA_COMPOSITION_REQUEST),
    ("composition_topology", SCHEMA_COMPOSITION_TOPOLOGY),
    ("composition_arms", "atlas.composition_arms/1"),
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
        "composition_reading" => schema_for!(CompositionReading),
        "composition_request" => schema_for!(crate::topology::CompositionTopology),
        "composition_topology" => schema_for!(CompositionTopology),
        "composition_arms" => schema_for!(CompositionArms),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("composition schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
