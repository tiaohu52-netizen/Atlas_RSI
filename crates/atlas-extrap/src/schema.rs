//! 长度外推契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 四份 kind 都由本 crate 的真实类型生成。与 K71 裁决一致：一份声明（L0）
//! 与三份产物（L2）。

use schemars::schema_for;
use serde_json::Value;

use crate::extrap::{AlibiDecay, AttentionLengthShift, LengthExtrapolation, RopeExtrapolation};
use crate::{
    SCHEMA_ALIBI_DECAY, SCHEMA_ATTENTION_LENGTH_SHIFT, SCHEMA_LENGTH_EXTRAPOLATION,
    SCHEMA_ROPE_EXTRAPOLATION,
};

/// 可导出的长度外推契约 kind。
pub const SCHEMA_KINDS: [&str; 4] = [
    "length_extrapolation",
    "alibi_decay",
    "rope_extrapolation",
    "attention_length_shift",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("length_extrapolation", SCHEMA_LENGTH_EXTRAPOLATION),
    ("alibi_decay", SCHEMA_ALIBI_DECAY),
    ("rope_extrapolation", SCHEMA_ROPE_EXTRAPOLATION),
    ("attention_length_shift", SCHEMA_ATTENTION_LENGTH_SHIFT),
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
        "length_extrapolation" => schema_for!(LengthExtrapolation),
        "alibi_decay" => schema_for!(AlibiDecay),
        "rope_extrapolation" => schema_for!(RopeExtrapolation),
        "attention_length_shift" => schema_for!(AttentionLengthShift),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("extrap schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
