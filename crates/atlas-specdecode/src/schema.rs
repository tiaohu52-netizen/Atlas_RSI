//! 投机解码契约的 JSON Schema 生成。

use schemars::schema_for;
use serde_json::Value;

use crate::decoding::{
    AcceptanceProfile, AcceptanceReading, DraftDivergence, DraftDivergenceReading,
    WindowImpact, WindowImpactReading,
};

/// 可导出的投机解码契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "acceptance_profile",
    "acceptance_request",
    "acceptance_reading",
    "draft_divergence",
    "draft_divergence_reading",
    "window_impact",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    ("acceptance_profile", crate::SCHEMA_ACCEPTANCE_PROFILE),
    ("acceptance_request", crate::SCHEMA_ACCEPTANCE_REQUEST),
    ("acceptance_reading", "atlas.acceptance_reading/1"),
    ("draft_divergence", crate::SCHEMA_DRAFT_DIVERGENCE),
    ("draft_divergence_reading", "atlas.draft_divergence_reading/1"),
    ("window_impact", crate::SCHEMA_WINDOW_IMPACT),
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
        "acceptance_profile" => schema_for!(AcceptanceProfile),
        "acceptance_request" => schema_for!(AcceptanceProfile),
        "acceptance_reading" => schema_for!(AcceptanceReading),
        "draft_divergence" => schema_for!(DraftDivergence),
        "draft_divergence_reading" => schema_for!(DraftDivergenceReading),
        "window_impact" => schema_for!(WindowImpact),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("specdecode schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
