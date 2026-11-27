//! 低秩界契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K2 裁决一致：这是一份**边产物 schema**
//! （由公式边生产、现有 op 消费），不是组件契约之外的执行语义。

use schemars::schema_for;
use serde_json::Value;

use crate::lowrank::{LowrankBound, LowrankParams, LowrankRequest};
use crate::{
    SCHEMA_LOWRANK_BOUND, SCHEMA_LOWRANK_BOUND_PARAMS, SCHEMA_LOWRANK_BOUND_REQUEST,
};

/// 可导出的低秩界契约 kind。
pub const SCHEMA_KINDS: [&str; 3] = [
    "lowrank_bound_request",
    "lowrank_bound",
    "lowrank_bound_params",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 3] = [
    ("lowrank_bound_request", SCHEMA_LOWRANK_BOUND_REQUEST),
    ("lowrank_bound", SCHEMA_LOWRANK_BOUND),
    ("lowrank_bound_params", SCHEMA_LOWRANK_BOUND_PARAMS),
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
        "lowrank_bound_request" => schema_for!(LowrankRequest),
        "lowrank_bound" => schema_for!(LowrankBound),
        "lowrank_bound_params" => schema_for!(LowrankParams),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("lowrank schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
