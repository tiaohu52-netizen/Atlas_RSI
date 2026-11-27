//! 归一化与残差流动力学契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 K4 裁决一致：`atlas.norm_dynamics/1` 是
//! L0 声明对象（不产读数），`atlas.residual_recurrence/1` 是读数产物。

use schemars::schema_for;
use serde_json::Value;

use crate::normdyn::{NormDynamics, ResidualRecurrence};
use crate::{SCHEMA_NORM_DYNAMICS, SCHEMA_RESIDUAL_RECURRENCE};

/// 可导出的归一化动力学契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["norm_dynamics", "residual_recurrence"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("norm_dynamics", SCHEMA_NORM_DYNAMICS),
    ("residual_recurrence", SCHEMA_RESIDUAL_RECURRENCE),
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
        "norm_dynamics" => schema_for!(NormDynamics),
        "residual_recurrence" => schema_for!(ResidualRecurrence),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("normdyn schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
