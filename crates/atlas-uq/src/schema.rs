//! UQ 契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 六份 kind 都由本 crate 的真实类型生成。与 K28 裁决一致：三份产物 + 三份输入端口。

use schemars::schema_for;
use serde_json::Value;

use crate::uq::{
    MorrisRequest, MorrisScreening, PceExpansion, PceRequest, SobolIndices, SobolRequest,
};
use crate::{
    SCHEMA_MORRIS_REQUEST, SCHEMA_MORRIS_SCREENING, SCHEMA_PCE_EXPANSION, SCHEMA_PCE_REQUEST,
    SCHEMA_SOBOL_INDICES, SCHEMA_SOBOL_REQUEST,
};

/// 可导出的 UQ 契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "pce_expansion_request",
    "pce_expansion",
    "sobol_indices_request",
    "sobol_indices",
    "morris_screening_request",
    "morris_screening",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    ("pce_expansion_request", SCHEMA_PCE_REQUEST),
    ("pce_expansion", SCHEMA_PCE_EXPANSION),
    ("sobol_indices_request", SCHEMA_SOBOL_REQUEST),
    ("sobol_indices", SCHEMA_SOBOL_INDICES),
    ("morris_screening_request", SCHEMA_MORRIS_REQUEST),
    ("morris_screening", SCHEMA_MORRIS_SCREENING),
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
        "pce_expansion_request" => schema_for!(PceRequest),
        "pce_expansion" => schema_for!(PceExpansion),
        "sobol_indices_request" => schema_for!(SobolRequest),
        "sobol_indices" => schema_for!(SobolIndices),
        "morris_screening_request" => schema_for!(MorrisRequest),
        "morris_screening" => schema_for!(MorrisScreening),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("uq schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
