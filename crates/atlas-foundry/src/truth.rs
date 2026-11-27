//! `atlas.planted_truth/1`：种植真值账本。
//!
//! 每条真值只声明一个量：期望值、容差与容差来源。容差不是 Rust 常量，
//! 而是生产者从浮点语义 / 公式 / 声明读出的数据。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// schema id。
pub const SCHEMA_PLANTED_TRUTH: &str = "atlas.planted_truth/1";

/// 一条种植真值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TruthRow {
    /// 量的名字（如 `head0_output_norm`、`function_vector_norm`、`top_singular_value`）。
    pub quantity: String,
    /// 位置（张量名 / 模块名 / `layer0.head0`）。
    pub location: String,
    /// 期望值。
    pub expected_value: f64,
    /// 容差（必须 > 0；0 表示没有可声明来源，按未定义处理）。
    pub tolerance: f64,
    /// 容差来源（公式名 / 浮点界 / 声明字段路径）。
    pub tolerance_source: String,
    /// 推导说明（人话，可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<String>,
}

/// `atlas.planted_truth/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlantedTruth {
    /// 格式版本。
    pub schema: String,
    /// 对应规格 id。
    pub spec_id: String,
    /// 规格文件摘要（sha256）。
    pub spec_digest: String,
    /// 生产者名。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 真值行。
    pub rows: Vec<TruthRow>,
}
