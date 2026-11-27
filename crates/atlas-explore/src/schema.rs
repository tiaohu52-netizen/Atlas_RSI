//! 差分算子端口的 JSON Schema（仅在 `schema` feature 打开时编译）。
//!
//! 唯一源头是 `measure.rs` 里那批真实类型：端口的声明、端口反序列化的类型和
//! 这里导出的 schema 是同一件事，不存在第二份描述。开放词表（`kind` / `unit`）
//! 由 `atlas-core` 的 `open_enum!` 生成成 `string`，不会在这里变成封闭集合。

use schemars::schema_for;
use serde_json::Value;

use crate::{
    Delta, Readout, RelativeChange, SignConsistency, SCHEMA_DELTA, SCHEMA_DELTA_SET,
    SCHEMA_READOUT, SCHEMA_RELATIVE, SCHEMA_SIGN_CONSISTENCY,
};

/// 可导出的探索端口 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "explore_readout",
    "explore_delta",
    "explore_delta_set",
    "explore_relative",
    "explore_sign_consistency",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    ("explore_readout", SCHEMA_READOUT),
    ("explore_delta", SCHEMA_DELTA),
    ("explore_delta_set", SCHEMA_DELTA_SET),
    ("explore_relative", SCHEMA_RELATIVE),
    ("explore_sign_consistency", SCHEMA_SIGN_CONSISTENCY),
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
        "explore_readout" => schema_for!(Readout),
        "explore_delta" => schema_for!(Delta),
        // `explore.sign_set` 接的是一组已经算好的差分，形状就是数组。
        "explore_delta_set" => schema_for!(Vec<Delta>),
        "explore_relative" => schema_for!(RelativeChange),
        "explore_sign_consistency" => schema_for!(SignConsistency),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("explore schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}
