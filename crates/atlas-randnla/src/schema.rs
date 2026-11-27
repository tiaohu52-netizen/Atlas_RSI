//! 随机化 NLA 概率界契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K12 裁决一致：一份输入端口与一份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::randnla::{RandnlaBound, RandnlaParams, RandnlaRequest};
use crate::{SCHEMA_RANDNLA_BOUND, SCHEMA_RANDNLA_BOUND_PARAMS, SCHEMA_RANDNLA_BOUND_REQUEST};

/// 可导出的随机化 NLA 界契约 kind。
pub const SCHEMA_KINDS: [&str; 3] = [
    "randnla_bound_request",
    "randnla_bound",
    "randnla_bound_params",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 3] = [
    ("randnla_bound_request", SCHEMA_RANDNLA_BOUND_REQUEST),
    ("randnla_bound", SCHEMA_RANDNLA_BOUND),
    ("randnla_bound_params", SCHEMA_RANDNLA_BOUND_PARAMS),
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
        "randnla_bound_request" => schema_for!(RandnlaRequest),
        "randnla_bound" => schema_for!(RandnlaBound),
        "randnla_bound_params" => schema_for!(RandnlaParams),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("randnla schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
