//! `atlas.sufficiency*` 的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份 kind 都由本 crate 的真实类型生成：一份输入端口与三份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::sufficiency::{
    BlackwellReading, DpiReading, FanoReading, LeCamReading, SufficiencyRequest,
};
use crate::{
    SCHEMA_SUFFICIENCY_BLACKWELL, SCHEMA_SUFFICIENCY_DPI, SCHEMA_SUFFICIENCY_FANO,
    SCHEMA_SUFFICIENCY_REQUEST,
};

/// 可导出的 sufficiency 契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = [
    "sufficiency_request",
    "sufficiency_dpi",
    "sufficiency_blackwell",
    "sufficiency_fano",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("sufficiency_request", SCHEMA_SUFFICIENCY_REQUEST),
    ("sufficiency_dpi", SCHEMA_SUFFICIENCY_DPI),
    ("sufficiency_blackwell", SCHEMA_SUFFICIENCY_BLACKWELL),
    ("sufficiency_fano", SCHEMA_SUFFICIENCY_FANO),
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
        "sufficiency_request" => schema_for!(SufficiencyRequest),
        "sufficiency_dpi" => schema_for!(DpiReading),
        "sufficiency_blackwell" => schema_for!(BlackwellReading),
        "sufficiency_fano" => schema_for!(FanoReading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("sufficiency schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
