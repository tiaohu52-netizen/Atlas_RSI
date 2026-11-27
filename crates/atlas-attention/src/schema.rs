//! 注意力与位置编码闭式机理契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 六份 kind 都由本 crate 的真实类型生成。与 K3 裁决一致：`atlas.arch_declaration/1`
//! 是 L0 声明对象，其余五份是闭式量产物。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::archmech::{
    ArchDeclaration, AttentionOutputGate, AttentionSaturation, GqaQuotient, HybridRopeSpectrum,
    LinearAttentionState, PositionResolution, RopeSpectrum,
};
use crate::{
    SCHEMA_ARCH_DECLARATION, SCHEMA_ATTENTION_OUTPUT_GATE, SCHEMA_ATTENTION_SATURATION,
    SCHEMA_GQA_QUOTIENT, SCHEMA_HYBRID_ROPE_SPECTRUM, SCHEMA_LINEAR_ATTENTION_STATE,
    SCHEMA_POSITION_RESOLUTION, SCHEMA_ROPE_SPECTRUM,
};

/// Attention cache perturbation sensitivity bound (`atlas.attention_cache_bound/1`).
pub const SCHEMA_ATTENTION_CACHE_BOUND: &str = "atlas.attention_cache_bound/1";
/// Single observed attention call wrapper (`atlas.attention_observation/1`).
pub const SCHEMA_ATTENTION_OBSERVATION: &str = "atlas.attention_observation/1";
/// Atomic kernel attention observation with tensor/mask payloads (`atlas.attention_kernel_observation/1`).
pub const SCHEMA_ATTENTION_KERNEL_OBSERVATION: &str = "atlas.attention_kernel_observation/1";
/// Attention cache bound summary (`atlas.attention_cache_bound_summary/1`).
pub const SCHEMA_ATTENTION_CACHE_BOUND_SUMMARY: &str = "atlas.attention_cache_bound_summary/1";

/// Summarized attention cache sensitivity bound (`atlas.attention_cache_bound_summary/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttentionCacheBoundSummary {
    /// Contract schema ID (`atlas.attention_cache_bound_summary/1`).
    pub schema: String,
    /// Summary payload fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Local cache sensitivity bound and paired comparison controls from atomic kernel events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttentionCacheBound {
    /// Contract schema ID (`atlas.attention_cache_bound/1`).
    pub schema: String,
    /// Analytical bound condition statement.
    #[serde(default)]
    pub condition: String,
    /// Total variation upper bound.
    #[serde(default)]
    pub tv_upper: Option<f64>,
    /// Context L2 upper bound.
    #[serde(default)]
    pub context_l2_upper: Option<f64>,
    /// Additional bound measurements and comparison metadata.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Wire identity and observed attention coordinates (`atlas.attention_observation/1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttentionObservation {
    /// Contract schema ID (`atlas.attention_observation/1`).
    pub schema: String,
    /// Model or session observation status.
    #[serde(default)]
    pub status: String,
    /// Recorded attention events or readings.
    #[serde(default)]
    pub events: Vec<Value>,
    /// Additional observation fields.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Atomic kernel attention event with content-verified tensor and mask payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttentionKernelObservation {
    /// Contract schema ID (`atlas.attention_kernel_observation/1`).
    pub schema: String,
    /// Content-addressed event digest.
    #[serde(default)]
    pub event_id: String,
    /// Observation status (`observed`, etc.).
    #[serde(default)]
    pub status: String,
    /// Score tensor shape.
    #[serde(default)]
    pub score_shape: Vec<usize>,
    /// Additional kernel tensor and mask coordinates.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// 可导出的注意力契约 kind。
pub const SCHEMA_KINDS: [&str; 12] = [
    "arch_declaration",
    "rope_spectrum",
    "position_resolution",
    "hybrid_rope_spectrum",
    "attention_output_gate",
    "attention_saturation",
    "linear_attention_state",
    "gqa_quotient",
    "attention_cache_bound",
    "attention_observation",
    "attention_kernel_observation",
    "attention_cache_bound_summary",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 12] = [
    ("arch_declaration", SCHEMA_ARCH_DECLARATION),
    ("rope_spectrum", SCHEMA_ROPE_SPECTRUM),
    ("position_resolution", SCHEMA_POSITION_RESOLUTION),
    ("hybrid_rope_spectrum", SCHEMA_HYBRID_ROPE_SPECTRUM),
    ("attention_output_gate", SCHEMA_ATTENTION_OUTPUT_GATE),
    ("attention_saturation", SCHEMA_ATTENTION_SATURATION),
    ("linear_attention_state", SCHEMA_LINEAR_ATTENTION_STATE),
    ("gqa_quotient", SCHEMA_GQA_QUOTIENT),
    ("attention_cache_bound", SCHEMA_ATTENTION_CACHE_BOUND),
    ("attention_observation", SCHEMA_ATTENTION_OBSERVATION),
    (
        "attention_kernel_observation",
        SCHEMA_ATTENTION_KERNEL_OBSERVATION,
    ),
    (
        "attention_cache_bound_summary",
        SCHEMA_ATTENTION_CACHE_BOUND_SUMMARY,
    ),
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
        "arch_declaration" => schema_for!(ArchDeclaration),
        "rope_spectrum" => schema_for!(RopeSpectrum),
        "hybrid_rope_spectrum" => schema_for!(HybridRopeSpectrum),
        "attention_output_gate" => schema_for!(AttentionOutputGate),
        "position_resolution" => schema_for!(PositionResolution),
        "attention_saturation" => schema_for!(AttentionSaturation),
        "linear_attention_state" => schema_for!(LinearAttentionState),
        "gqa_quotient" => schema_for!(GqaQuotient),
        "attention_cache_bound" => schema_for!(AttentionCacheBound),
        "attention_observation" => schema_for!(AttentionObservation),
        "attention_kernel_observation" => schema_for!(AttentionKernelObservation),
        "attention_cache_bound_summary" => schema_for!(AttentionCacheBoundSummary),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("attention schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
