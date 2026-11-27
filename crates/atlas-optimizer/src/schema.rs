//! 优化器动力学契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份 kind 都由本 crate 的真实类型生成。与 K7 裁决一致：`atlas.curvature_spectrum/1`
//! 是 L0 声明对象，其余三份是读数产物。

use schemars::schema_for;
use serde_json::Value;

use crate::optimizer::{
    AdamPrecondition, ConvergenceRate, CurvatureSpectrum, UpdateStability,
};
use crate::{
    SCHEMA_ADAM_PRECONDITION, SCHEMA_CONVERGENCE_RATE, SCHEMA_CURVATURE_SPECTRUM,
    SCHEMA_UPDATE_STABILITY,
};

/// 可导出的优化器动力学契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = [
    "curvature_spectrum",
    "update_stability",
    "convergence_rate",
    "adam_precondition",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("curvature_spectrum", SCHEMA_CURVATURE_SPECTRUM),
    ("update_stability", SCHEMA_UPDATE_STABILITY),
    ("convergence_rate", SCHEMA_CONVERGENCE_RATE),
    ("adam_precondition", SCHEMA_ADAM_PRECONDITION),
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
        "curvature_spectrum" => schema_for!(CurvatureSpectrum),
        "update_stability" => schema_for!(UpdateStability),
        "convergence_rate" => schema_for!(ConvergenceRate),
        "adam_precondition" => schema_for!(AdamPrecondition),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("optimizer schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
