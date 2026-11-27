//! 矩阵浓度契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K20 裁决一致：一份输入端口与一份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::matconc::{MatConc, MatConcRequest};
use crate::{SCHEMA_MATCONC, SCHEMA_MATCONC_REQUEST};

/// 可导出的矩阵浓度契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["matconc_request", "matconc"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] =
    [("matconc_request", SCHEMA_MATCONC_REQUEST), ("matconc", SCHEMA_MATCONC)];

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
        "matconc_request" => schema_for!(MatConcRequest),
        "matconc" => schema_for!(MatConc),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("matconc schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
