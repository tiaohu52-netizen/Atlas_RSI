//! 学习理论界契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份 kind 都由本 crate 的真实类型生成。与 K8 裁决一致：界是 L2、可算性分级是 L2、
//! 差距是 L3，三分槽登记。

use schemars::schema_for;
use serde_json::Value;

use crate::learning::{
    BoundGap, BoundGapRequest, BoundRequest, ComputabilityGrade, ComputabilityGradeRequest,
    GeneralizationBound,
};
use crate::{
    SCHEMA_BOUND_GAP, SCHEMA_BOUND_REQUEST, SCHEMA_COMPUTABILITY_GRADE,
    SCHEMA_BOUND_GAP_REQUEST, SCHEMA_COMPUTABILITY_GRADE_REQUEST, SCHEMA_GENERALIZATION_BOUND,
};

/// 可导出的学习理论界契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "generalization_bound_request",
    "generalization_bound",
    "computability_grade_request",
    "computability_grade",
    "bound_gap_request",
    "bound_gap",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    (
        "generalization_bound_request",
        SCHEMA_BOUND_REQUEST,
    ),
    ("generalization_bound", SCHEMA_GENERALIZATION_BOUND),
    (
        "computability_grade_request",
        SCHEMA_COMPUTABILITY_GRADE_REQUEST,
    ),
    ("computability_grade", SCHEMA_COMPUTABILITY_GRADE),
    ("bound_gap_request", SCHEMA_BOUND_GAP_REQUEST),
    ("bound_gap", SCHEMA_BOUND_GAP),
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
        "generalization_bound_request" => schema_for!(BoundRequest),
        "generalization_bound" => schema_for!(GeneralizationBound),
        "computability_grade_request" => schema_for!(ComputabilityGradeRequest),
        "computability_grade" => schema_for!(ComputabilityGrade),
        "bound_gap_request" => schema_for!(BoundGapRequest),
        "bound_gap" => schema_for!(BoundGap),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("learning schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
