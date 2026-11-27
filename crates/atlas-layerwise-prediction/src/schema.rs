//! 中间层预测解码契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 X8 裁决一致：一份输入端口（请求）与
//! 一份产物（读数）。

use schemars::schema_for;
use serde_json::Value;

use crate::layerwise_prediction::{LayerwisePredictionRequest, Reading};
use crate::{SCHEMA_LAYERWISE_PREDICTION, SCHEMA_LAYERWISE_PREDICTION_REQUEST};

/// 可导出的中间层预测解码契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["layerwise_prediction_request", "layerwise_prediction"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("layerwise_prediction_request", SCHEMA_LAYERWISE_PREDICTION_REQUEST),
    ("layerwise_prediction", SCHEMA_LAYERWISE_PREDICTION),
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
        "layerwise_prediction_request" => schema_for!(LayerwisePredictionRequest),
        "layerwise_prediction" => schema_for!(Reading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("layerwise prediction schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
