//! 计算计划回执的 JSON Schema（仅在 `schema` feature 打开时编译）。
//!
//! 唯一源头是 `types.rs` 里的 `Receipt`：`flow.validate` 输出的
//! 就是这个类型序列化的结果，所以端口声明、反序列化目标与导出的契约是同一件事。
//!
//! `atlas.plan/1` 不在这里注册：它的磁盘契约是 `schemas/atlas.plan.schema.json`
//! 那份手写文件，而 `Plan` 的操作名是严格解析的封闭集合；把它换成由类型生成的
//! schema 会让原本可表达的计划变成非法，属于缩小范围。

use schemars::schema_for;
use serde_json::Value;

use crate::types::Receipt;
use crate::SCHEMA_RECEIPT;

/// 可导出的计划回执 kind。
pub const SCHEMA_KINDS: [&str; 1] = ["plan_receipt"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 1] = [("plan_receipt", SCHEMA_RECEIPT)];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "plan_receipt" => serde_json::to_value(schema_for!(Receipt)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}
