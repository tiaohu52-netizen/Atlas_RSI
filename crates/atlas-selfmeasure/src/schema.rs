//! 自测量契约的 JSON Schema 生成。
//!
//! 唯一源头是 Rust 类型（`schemars`）；`atlas schema` 只负责落盘。
//! schema 表的每一项都必须能反查回 kind —— 只抄一半的对照表会让
//! `atlas check` 把产物判成未知种类并降级（PROTOCOL §3 的契约层闸）。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    DeclarationInspection, DeclarationV4, ObservationPlan, PlanBudget, SCHEMA_DECLARATION_INSPECTION,
    SCHEMA_DECLARATION_V4, SCHEMA_OBSERVATION_PLAN, SCHEMA_PLAN_BUDGET,
};

/// 可导出的自测量契约类型。
pub const SCHEMA_KINDS: [&str; 4] = [
    "observation_plan",
    "declaration",
    "declaration_inspection",
    "plan_budget",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("observation_plan", SCHEMA_OBSERVATION_PLAN),
    ("declaration", SCHEMA_DECLARATION_V4),
    ("declaration_inspection", SCHEMA_DECLARATION_INSPECTION),
    ("plan_budget", SCHEMA_PLAN_BUDGET),
];

/// 已废弃但仍需识别的 schema id → kind。
///
/// `/3` 是 v4 的子集，直接按 v4 schema 校验（`schema` 字段不做 const 约束），
/// 所以不需要为它维护第二份 schema。
pub const SCHEMA_ALIASES: [(&str, &str); 1] = [("declaration", "atlas.declaration/3")];

/// 由产物里的 `schema` 标识反查产物 kind；未知标识返回 `None`。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .chain(SCHEMA_ALIASES.iter())
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "observation_plan" => serde_json::to_value(schema_for!(ObservationPlan)).ok(),
        "declaration" => serde_json::to_value(schema_for!(DeclarationV4)).ok(),
        "declaration_inspection" => serde_json::to_value(schema_for!(DeclarationInspection)).ok(),
        "plan_budget" => serde_json::to_value(schema_for!(PlanBudget)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
