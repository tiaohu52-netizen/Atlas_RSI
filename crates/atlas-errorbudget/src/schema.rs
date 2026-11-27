//! `atlas.error_budget_randomized*` 的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成：一份输入端口与一份产物。
//! 注意：`atlas.error_budget/1`（数值误差预算）由 `atlas-uncertainty` 拥有，本 crate
//! 不重复声明它；这里是随机化判定侧的姊妹 kind。

use schemars::schema_for;
use serde_json::Value;

use crate::errorbudget::{ErrorBudgetReading, ErrorBudgetRequest};
use crate::{SCHEMA_ERROR_BUDGET, SCHEMA_ERROR_BUDGET_REQUEST};

/// 可导出的 error_budget 契约 kind。
///
/// 注意 kind 名与 `atlas-uncertainty` 的 `error_budget` / `error_budget_request`
/// 刻意区分：registry 的 kind 全局唯一，重复声明会被测试拒绝。
pub const SCHEMA_KINDS: [&str; 2] = ["error_budget_randomized_request", "error_budget_randomized"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    (
        "error_budget_randomized_request",
        SCHEMA_ERROR_BUDGET_REQUEST,
    ),
    ("error_budget_randomized", SCHEMA_ERROR_BUDGET),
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
        "error_budget_randomized_request" => schema_for!(ErrorBudgetRequest),
        "error_budget_randomized" => schema_for!(ErrorBudgetReading),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("error_budget schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
