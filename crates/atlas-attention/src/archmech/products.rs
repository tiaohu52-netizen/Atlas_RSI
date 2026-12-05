//! 读数产物（L1/L2 输出对象）：RoPE 谱、位置分辨率、饱和、线性注意力状态、GQA 商。
//!
//! 每个产物都带 `status`（`ready` / `undetermined` / `missing`）与 `reason`；
//! **缺失不折叠**：算不出时状态如实是 `undetermined` / `missing`，不是 0、不是空集。

use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(feature = "schema")]
use schemars::JsonSchema;
/// RoPE 谱产物（`atlas.rope_spectrum/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct RopeSpectrum {
    /// 固定为 [`crate::SCHEMA_ROPE_SPECTRUM`]。
    pub schema: String,
    /// 各频率对的波长。
    #[serde(default)]
    pub wavelengths: Vec<f64>,
    /// 最大频率 `θ_max = θ^{−2·0/d_r} = 1` 对应的角频率。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_lambda: Option<f64>,
    /// 最大角频率。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_max: Option<f64>,
    /// Nyquist 频率。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nyquist: Option<f64>,
    /// YaRN 波长（声明 YaRN 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn_wavelengths: Option<Vec<f64>>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 位置分辨率产物（`atlas.position_resolution/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PositionResolution {
    /// 固定为 [`crate::SCHEMA_POSITION_RESOLUTION`]。
    pub schema: String,
    /// 最大角频率。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theta_max: Option<f64>,
    /// Nyquist 频率。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nyquist: Option<f64>,
    /// 精确混叠集（标准 RoPE 约定下为空）。
    #[serde(default)]
    pub exact_alias_set: Vec<u64>,
    /// cycles 约定的周期（位置单位，`2π·factor`；不是整数四舍五入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cycles_period: Option<f64>,
    /// 分辨率极限 `T_res`（`ε` 声明时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_res: Option<TRes>,
    /// 最小成对距离。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pairwise_distance: Option<MinDistance>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 分辨率极限。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct TRes {
    /// 声明的 `ε`。
    pub eps: f64,
    /// 对应的最小可分辨位置差 `T`。
    pub t: u64,
}

/// 最小成对距离。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct MinDistance {
    /// 样本数 `N`。
    pub n: u64,
    /// 最小距离 `d_min`。
    pub d_min: f64,
}

/// 注意力饱和产物（`atlas.attention_saturation/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AttentionSaturation {
    /// 固定为 [`crate::SCHEMA_ATTENTION_SATURATION`]。
    pub schema: String,
    /// 饱和阈值 `R_sat`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r_sat: Option<f64>,
    /// `p_max` 界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_max_bound: Option<f64>,
    /// 熵下界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_lower_bound: Option<f64>,
    /// 缩放 logit 方差 `σ⁴`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_variance_scaled: Option<f64>,
    /// 未缩放 logit 方差 `d·σ⁴`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_variance_unscaled: Option<f64>,
    /// 温度参数（声明时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_t: Option<f64>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 线性注意力状态产物（`atlas.linear_attention_state/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct LinearAttentionState {
    /// 固定为 [`crate::SCHEMA_LINEAR_ATTENTION_STATE`]。
    pub schema: String,
    /// 状态维数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_dimension: Option<u64>,
    /// 秩界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank_bound: Option<u32>,
    /// 对偶界平方根。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duality_bound_sqrt: Option<f64>,
    /// 注意力矩阵秩界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_matrix_rank_bound: Option<u32>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// GQA 商产物（`atlas.gqa_quotient/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct GqaQuotient {
    /// 固定为 [`crate::SCHEMA_GQA_QUOTIENT`]。
    pub schema: String,
    /// 组大小 `g = n_q / n_kv`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u32>,
    /// 商大小 `n_kv`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quotient_size: Option<u32>,
    /// KV cache 字节 / token / layer。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_bytes: Option<u64>,
    /// MHA 等价 cache 字节。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mha_cache_bytes: Option<u64>,
    /// 压缩比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression_ratio: Option<f64>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}
