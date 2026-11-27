//! 压缩感知的恢复界（ML 理论轴）契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K92 裁决一致：一份输入端口与一份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::csbound::{CsBoundRequest, CsBound};
use crate::{SCHEMA_CSBOUND_REQUEST, SCHEMA_CSBOUND};

/// 可导出的契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["csbound_request", "csbound"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] =
    [("csbound_request", SCHEMA_CSBOUND_REQUEST), ("csbound", SCHEMA_CSBOUND)];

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
        "csbound_request" => schema_for!(CsBoundRequest),
        "csbound" => schema_for!(CsBound),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
