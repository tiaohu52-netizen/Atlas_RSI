//! 局部复杂度契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 五份 kind 都由本 crate 的真实类型生成。与 K83 裁决一致：三份产物 kind
//! （局部 Rademacher / 快速率界 / 可算性分级）+ 两份输入端口。

use schemars::schema_for;
use serde_json::Value;

use crate::localrad::{
    ComplexityProfile, FastRateBound, FastRateRequest, LocalRademacher, LocalRademacherRequest,
};
use crate::{
    SCHEMA_COMPLEXITY_PROFILE, SCHEMA_FAST_RATE_BOUND, SCHEMA_FAST_RATE_REQUEST, SCHEMA_LOCAL_RADEMACHER,
    SCHEMA_LOCAL_RADEMACHER_REQUEST,
};

/// 可导出的局部复杂度契约 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "local_rademacher_request",
    "local_rademacher",
    "fast_rate_request",
    "fast_rate_bound",
    "complexity_profile",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    (
        "local_rademacher_request",
        SCHEMA_LOCAL_RADEMACHER_REQUEST,
    ),
    ("local_rademacher", SCHEMA_LOCAL_RADEMACHER),
    ("fast_rate_request", SCHEMA_FAST_RATE_REQUEST),
    ("fast_rate_bound", SCHEMA_FAST_RATE_BOUND),
    ("complexity_profile", SCHEMA_COMPLEXITY_PROFILE),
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
        "local_rademacher_request" => schema_for!(LocalRademacherRequest),
        "local_rademacher" => schema_for!(LocalRademacher),
        "fast_rate_request" => schema_for!(FastRateRequest),
        "fast_rate_bound" => schema_for!(FastRateBound),
        "complexity_profile" => schema_for!(ComplexityProfile),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("localrad schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
