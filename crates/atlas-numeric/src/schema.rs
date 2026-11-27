//! 浮点语义与归约可重现性契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 五份 kind 都由本 crate 的真实类型生成。与 K0 裁决一致：这里没有「会执行语义」的
//! 注册，只有数据契约（声明对象、深度记账产物、证书与界产物）。

use schemars::schema_for;
use serde_json::Value;

use crate::numeric::{NumericBound, NumericRequest, NumericScheme, ReductionTopology, ReproCertificate};
use crate::{
    SCHEMA_NUMERIC_BOUND, SCHEMA_NUMERIC_BOUND_REQUEST, SCHEMA_NUMERIC_SCHEME,
    SCHEMA_REDUCTION_TOPOLOGY, SCHEMA_REPRO_CERTIFICATE,
};

/// 可导出的数值方案契约 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "numeric_scheme",
    "reduction_topology",
    "repro_certificate",
    "numeric_bound_request",
    "numeric_bound",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    ("numeric_scheme", SCHEMA_NUMERIC_SCHEME),
    ("reduction_topology", SCHEMA_REDUCTION_TOPOLOGY),
    ("repro_certificate", SCHEMA_REPRO_CERTIFICATE),
    ("numeric_bound_request", SCHEMA_NUMERIC_BOUND_REQUEST),
    ("numeric_bound", SCHEMA_NUMERIC_BOUND),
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
        "numeric_scheme" => schema_for!(NumericScheme),
        "reduction_topology" => schema_for!(ReductionTopology),
        "repro_certificate" => schema_for!(ReproCertificate),
        "numeric_bound_request" => schema_for!(NumericRequest),
        "numeric_bound" => schema_for!(NumericBound),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("numeric schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
