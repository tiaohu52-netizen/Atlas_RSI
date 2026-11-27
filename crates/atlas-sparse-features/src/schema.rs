//! 稀疏特征字典契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成：一份输入端口（请求）与一份产物（读数）。
//! 与 X9 裁决一致：encode / dictionary_metrics / feature_effect / identify 四个
//! operation 共用一份请求与一份读数。

use schemars::schema_for;
use serde_json::Value;

use crate::sparse_features::{Reading, SparseFeaturesRequest};
use crate::{SCHEMA_SPARSE_FEATURES, SCHEMA_SPARSE_FEATURES_REQUEST};

/// 可导出的稀疏特征字典契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["sparse_features_request", "sparse_features"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("sparse_features_request", SCHEMA_SPARSE_FEATURES_REQUEST),
    ("sparse_features", SCHEMA_SPARSE_FEATURES),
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
        "sparse_features_request" => schema_for!(SparseFeaturesRequest),
        "sparse_features" => schema_for!(Reading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("sparse features schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
