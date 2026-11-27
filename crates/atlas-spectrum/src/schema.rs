//! `atlas.spectrum*` 的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份 kind 都由本 crate 的真实类型生成：一份输入端口与三份产物。

use schemars::schema_for;
use serde_json::Value;

use crate::spectrum::{CheegerReading, FiedlerReading, LaplacianReading, SpectrumRequest};
use crate::{
    SCHEMA_SPECTRUM_CHEEGER, SCHEMA_SPECTRUM_FIEDLER, SCHEMA_SPECTRUM_LAPLACIAN,
    SCHEMA_SPECTRUM_REQUEST,
};

/// 可导出的 spectrum 契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = [
    "spectrum_request",
    "spectrum_laplacian",
    "spectrum_fiedler",
    "spectrum_cheeger",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("spectrum_request", SCHEMA_SPECTRUM_REQUEST),
    ("spectrum_laplacian", SCHEMA_SPECTRUM_LAPLACIAN),
    ("spectrum_fiedler", SCHEMA_SPECTRUM_FIEDLER),
    ("spectrum_cheeger", SCHEMA_SPECTRUM_CHEEGER),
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
        "spectrum_request" => schema_for!(SpectrumRequest),
        "spectrum_laplacian" => schema_for!(LaplacianReading),
        "spectrum_fiedler" => schema_for!(FiedlerReading),
        "spectrum_cheeger" => schema_for!(CheegerReading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("spectrum schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
