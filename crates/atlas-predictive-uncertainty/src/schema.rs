//! 预测不确定度契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成：一份输入端口（请求）与一份产物（读数）。
//! 与 X3 裁决一致：语义熵 / 分解 / 校准 / conformal 四个 operation 共用一份请求与一份读数。

use schemars::schema_for;
use serde_json::Value;

use crate::predictive_uncertainty::{PredictiveUncertaintyRequest, Reading};
use crate::{SCHEMA_PREDICTIVE_UNCERTAINTY, SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST};

/// 可导出的预测不确定度契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["predictive_uncertainty_request", "predictive_uncertainty"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("predictive_uncertainty_request", SCHEMA_PREDICTIVE_UNCERTAINTY_REQUEST),
    ("predictive_uncertainty", SCHEMA_PREDICTIVE_UNCERTAINTY),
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
        "predictive_uncertainty_request" => schema_for!(PredictiveUncertaintyRequest),
        "predictive_uncertainty" => schema_for!(Reading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("predictive uncertainty schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
