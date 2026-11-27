//! `atlas.inquiry*` / `atlas.operation_catalog` 的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    Inquiry, InquiryAnswer, InquiryPlan, InquiryRequest, OperationCatalog, SCHEMA_ANSWER,
    SCHEMA_INQUIRY, SCHEMA_OPERATION_CATALOG, SCHEMA_PLAN, SCHEMA_REQUEST,
};

/// 可导出的 inquiry 契约 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "inquiry",
    "inquiry_plan",
    "inquiry_answer",
    "inquiry_request",
    "operation_catalog",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    ("inquiry", SCHEMA_INQUIRY),
    ("inquiry_plan", SCHEMA_PLAN),
    ("inquiry_answer", SCHEMA_ANSWER),
    ("inquiry_request", SCHEMA_REQUEST),
    ("operation_catalog", SCHEMA_OPERATION_CATALOG),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "inquiry" => serde_json::to_value(schema_for!(Inquiry)).ok(),
        "inquiry_plan" => serde_json::to_value(schema_for!(InquiryPlan)).ok(),
        "inquiry_answer" => serde_json::to_value(schema_for!(InquiryAnswer)).ok(),
        "inquiry_request" => serde_json::to_value(schema_for!(InquiryRequest)).ok(),
        "operation_catalog" => serde_json::to_value(schema_for!(OperationCatalog)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
