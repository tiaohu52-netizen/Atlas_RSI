//! `atlas.order*` 的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成：一份输入端口与一份产物。
//! 四个 operation（`order.frontier` / `order.antichain` / `order.dominance` /
//! `order.structure`）共用同一份产物类型，各自填写不同的视图字段。

use schemars::schema_for;
use serde_json::Value;

use crate::order::{OrderReport, OrderRequest};
use crate::{SCHEMA_ORDER_REPORT, SCHEMA_ORDER_REQUEST};

/// 可导出的 order 契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["order_request", "order_report"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("order_request", SCHEMA_ORDER_REQUEST),
    ("order_report", SCHEMA_ORDER_REPORT),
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
        "order_request" => schema_for!(OrderRequest),
        "order_report" => schema_for!(OrderReport),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("order schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
