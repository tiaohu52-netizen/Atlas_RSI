//! 解析谱参照契约的 JSON Schema 生成（`schema` feature 打开时编译；默认打开）。
//!
//! 四份 kind 都由本 crate 的真实输入/输出类型生成，避免契约与 serde 反序列化类型分离。
//! 与 K9 裁决一致：这里没有"会执行语义"的注册，只有数据契约。

use schemars::schema_for;
use serde_json::Value;

use crate::deviation::{DeviationRequest, SpectralDeviation};
use crate::reference::{ReferenceRequest, SpectralReference};
use crate::{
    SCHEMA_SPECTRAL_DEVIATION, SCHEMA_SPECTRAL_DEVIATION_REQUEST, SCHEMA_SPECTRAL_REFERENCE,
    SCHEMA_SPECTRAL_REFERENCE_REQUEST,
};

/// 可导出的解析谱参照契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = [
    "spectral_reference_request",
    "spectral_reference",
    "spectral_deviation_request",
    "spectral_deviation",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    (
        "spectral_reference_request",
        SCHEMA_SPECTRAL_REFERENCE_REQUEST,
    ),
    ("spectral_reference", SCHEMA_SPECTRAL_REFERENCE),
    (
        "spectral_deviation_request",
        SCHEMA_SPECTRAL_DEVIATION_REQUEST,
    ),
    ("spectral_deviation", SCHEMA_SPECTRAL_DEVIATION),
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
        "spectral_reference_request" => schema_for!(ReferenceRequest),
        "spectral_reference" => schema_for!(SpectralReference),
        "spectral_deviation_request" => schema_for!(DeviationRequest),
        "spectral_deviation" => schema_for!(SpectralDeviation),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("spectral schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
