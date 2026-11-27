//! MoE 负载契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K69 裁决一致：一份输入声明（L0）
//! 与一份读数产物（L1/L2）。

use schemars::schema_for;
use serde_json::Value;

use crate::moe::{MoeLoad, MoeRequest};
use crate::{SCHEMA_MOE_LOAD, SCHEMA_MOE_LOAD_REQUEST};

/// 可导出的 MoE 负载契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["moe_load_request", "moe_load"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("moe_load_request", SCHEMA_MOE_LOAD_REQUEST),
    ("moe_load", SCHEMA_MOE_LOAD),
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
        "moe_load_request" => schema_for!(MoeRequest),
        "moe_load" => schema_for!(MoeLoad),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("moe schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
