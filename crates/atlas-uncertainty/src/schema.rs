//! `atlas.error_budget*` / `atlas.uncertainty_explanation` 的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    ErrorBudget, ErrorBudgetRequest, UncertaintyExplanation, SCHEMA_ERROR_BUDGET, SCHEMA_EXPLANATION,
    SCHEMA_REQUEST,
};

/// 可导出的 uncertainty 契约 kind。
pub const SCHEMA_KINDS: [&str; 3] = [
    "error_budget",
    "error_budget_request",
    "uncertainty_explanation",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 3] = [
    ("error_budget", SCHEMA_ERROR_BUDGET),
    ("error_budget_request", SCHEMA_REQUEST),
    ("uncertainty_explanation", SCHEMA_EXPLANATION),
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
        "error_budget" => serde_json::to_value(schema_for!(ErrorBudget)).ok(),
        "error_budget_request" => serde_json::to_value(schema_for!(ErrorBudgetRequest)).ok(),
        "uncertainty_explanation" => serde_json::to_value(schema_for!(UncertaintyExplanation)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
