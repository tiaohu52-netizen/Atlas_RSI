//! AD 舍入误差契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K38 裁决一致：一份输入端口与一份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::aderr::{Aderr, AderrRequest};
use crate::{SCHEMA_AD_ERROR, SCHEMA_AD_ERROR_REQUEST};

/// 可导出的 AD 舍入误差契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["ad_error_request", "ad_error"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("ad_error_request", SCHEMA_AD_ERROR_REQUEST),
    ("ad_error", SCHEMA_AD_ERROR),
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
        "ad_error_request" => schema_for!(AderrRequest),
        "ad_error" => schema_for!(Aderr),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("aderr schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
