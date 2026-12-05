//! 架构声明（L0 输入对象）与其参数类型。
//!
//! 声明是**静态**的：`config.json` 式的显式字段，不读 payload、不推断缺失值。
//! 混合架构（Spark2_5 等）逐层 attention 类型各有一份 RoPE 基数，见 [`RopeVariant`]。

use serde::{Deserialize, Serialize};
#[cfg(feature = "schema")]
use schemars::JsonSchema;
/// YaRN 缩放参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct YarnScaling {
    /// 缩放因子。
    pub factor: f64,
    /// 原始最大位置。
    pub original_max_position_embeddings: u64,
    /// 快速频率 beta。
    pub beta_fast: f64,
    /// 慢速频率 beta。
    pub beta_slow: f64,
}

/// 线性注意力参数（`linear` 声明）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct LinearParams {
    /// key 头数。
    pub num_key_heads: u32,
    /// value 头数。
    pub num_value_heads: u32,
    /// key 头维。
    pub key_head_dim: u32,
    /// value 头维。
    pub value_head_dim: u32,
}

/// 混合 RoPE 变体：一种 attention 类型（layer_type）的 RoPE 参数。
///
/// Spark2_5 等混合架构每层可以是 sliding/full attention，两种类型有**各自独立**的
/// RoPE 基数与部分旋转因子。把这种结构压成单值 `rope_theta` 会丢信息——
/// 这就是本类型存在的理由（G1）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct RopeVariant {
    /// attention 类型名（调用方命名，如 `sliding_attention` / `full_attention`）。
    pub layer_type: String,
    /// RoPE 基数 `θ`。
    pub rope_theta: f64,
    /// RoPE 维度 `d_r`（偶数；缺省 = 声明的 rope_dim）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dim: Option<u32>,
    /// 部分旋转因子 `∈ (0,1]`（缺省 = 1.0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_rotary_factor: Option<f64>,
    /// 该类型的层数（若架构声明；用于加权聚合读数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_count: Option<u32>,
}

/// 架构声明（`atlas.arch_declaration/1`，L0 对象）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ArchDeclaration {
    /// 固定为 [`crate::SCHEMA_ARCH_DECLARATION`]。
    pub schema: String,
    /// RoPE 基数 `θ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    /// RoPE 维度 `d_r`（偶数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dim: Option<u32>,
    /// 最大位置数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<u64>,
    /// 注意力头数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_attention_heads: Option<u32>,
    /// KV 头数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_key_value_heads: Option<u32>,
    /// 头维。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    /// 隐藏维。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u32>,
    /// 层数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hidden_layers: Option<u32>,
    /// 每元素字节数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_per_element: Option<u32>,
    /// YaRN 声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn: Option<YarnScaling>,
    /// 线性注意力声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear: Option<LinearParams>,
    /// 部分旋转因子。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_rotary_factor: Option<f64>,
    /// QK RoPE 头维。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qk_rope_head_dim: Option<u32>,
    /// 饱和判定参数 `(n, delta)`（问饱和阈值时必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturation: Option<SaturationParams>,
    /// 熵界参数 `(n, range)`（问熵下界时必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy: Option<EntropyParams>,
    /// 混合 RoPE：每层类型的独立 RoPE 参数（G1；与单值 `rope_theta` 二选一）。
    ///
    /// 混合架构（如 Spark2_5）每层可以是 sliding/full attention，两种类型有各自
    /// 独立的 θ 与部分旋转因子。单值 `rope_theta` 只能表达单一 RoPE 的架构——
    /// 遇到混合架构应改声明本字段，`rope_theta`/`rope_dim` 留空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_rope: Option<Vec<RopeVariant>>,
    /// 逐层 attention 类型序列（与 `hybrid_rope` 配合；缺省 = 类型分布未知）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_types: Option<Vec<String>>,
}

/// 饱和判定参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct SaturationParams {
    /// key 数 `n >= 2`。
    pub n: u32,
    /// 置信参数 `δ ∈ (0,1)`。
    pub delta: f64,
}

/// 熵界参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct EntropyParams {
    /// key 数 `n >= 1`。
    pub n: u32,
    /// logit 极差 `R >= 0`。
    pub range: f64,
}
