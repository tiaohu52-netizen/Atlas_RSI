//! 注意力与位置编码闭式机理：RoPE 谱、位置分辨率、饱和阈值、线性注意力状态与 GQA 商。
//!
//! 数学定义来自 K3 报告（`research/kseries_20261107/K3/`，文献见该报告 §1）：
//! Su et al. (2024, RoFormer)、Press et al. (2022, YaRN)、
//! Shao et al. (2023, linear attention)、Choromanski et al. (2021) 等。
//! 闭式量同时登记在公式语言里（`formulas/attention.atlas`）。
//!
//! 本模块只做纯算术，不读任何矩阵 payload，不执行前向。
//!
//! # 公式单一实现
//!
//! 可登记的标量闭式经公共执行切片 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式：
//! logit 方差（`arch_logit_variance_scaled` / `arch_logit_variance_unscaled`）、饱和阈值
//! （`arch_saturation_threshold`）、`p_max` 界（`arch_p_max_bound`）、熵下界
//! （`arch_entropy_lower_bound`）、线性注意力秩界 / 对偶界 / 状态维数
//! （`arch_linear_attention_rank_bound` / `arch_linear_attention_duality_sqrt` /
//! `arch_linear_attention_state_dim`）、GQA cache 字节与压缩比
//! （`arch_gqa_kv_cache_bytes` / `arch_gqa_mha_cache_bytes` / `arch_gqa_compression_ratio`）、
//! cycles 周期（`arch_cycles_period`）。整数端口（维数 / 字节）在取值后做整值与范围校验。
//!
//! **仍然只能落在 Rust 的量**：RoPE 单频角频率 `θ_j = θ^{−2j/d_r}`、波长 `2π/θ_j`、
//! 相邻波长比 `θ^{−2/d_r}`（`pow` 的指数必须是字面量，变量指数无法在类型层折进单位代数）、
//! 精确混叠集（定理 1 的负结果：标准约定下为空集）、`group_size` 的整数商与整除判定、
//! Nyquist `π`（常数）。这些是**唯一实现**，不是影子算式。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{
    AttentionError, SCHEMA_ARCH_DECLARATION, SCHEMA_ATTENTION_SATURATION,
    SCHEMA_GQA_QUOTIENT, SCHEMA_LINEAR_ATTENTION_STATE, SCHEMA_POSITION_RESOLUTION,
    SCHEMA_ROPE_SPECTRUM,
};

const PI: f64 = std::f64::consts::PI;

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AttentionError> {
    atlas_compute::eval_scalar(name, args).map_err(AttentionError::from)
}

impl From<atlas_compute::ExecFailure> for AttentionError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AttentionError::Undetermined(failure.reason().to_string())
    }
}

/// 整数端口（维数 / 字节数）的公式取值：必须是有限、非负、整值的标量，否则如实 undetermined。
/// 公式语言只有 f64 标量；回到整数端口前的这一步是端口校验，不是第二份算式。
fn eval_count(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AttentionError> {
    let value = eval_scalar(name, args)?;
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(AttentionError::undetermined(format!(
            "formula_{name}_not_count: 计数/字节读数必须有限非负且整值，得到 {value}"
        )));
    }
    Ok(value)
}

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

/// RoPE 单频角频率 `θ_j = θ^{−2j/d_r}`。
pub fn rope_theta_j(rope_theta: f64, rope_dim: u32, j: u32) -> Result<f64, AttentionError> {
    if rope_theta <= 0.0 {
        return Err(AttentionError::undetermined(format!(
            "rope_theta_invalid: θ={rope_theta} 必须 > 0（b=0 或负数谱退化）"
        )));
    }
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    Ok(rope_theta.powf(-(2.0 * j as f64) / rope_dim as f64))
}

/// RoPE 波长 `λ_j = 2π / θ_j`。
pub fn wavelengths(rope_theta: f64, rope_dim: u32) -> Result<Vec<f64>, AttentionError> {
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    if rope_dim % 2 != 0 {
        return Err(AttentionError::undetermined(format!(
            "rope_dim_odd: d_r={rope_dim} 为奇 ⇒ 频率配对未定义"
        )));
    }
    let half = rope_dim / 2;
    let mut out = Vec::with_capacity(half as usize);
    for j in 0..half {
        let theta_j = rope_theta_j(rope_theta, rope_dim, j)?;
        out.push(2.0 * PI / theta_j);
    }
    Ok(out)
}

/// 相邻波长比 `λ_{j+1}/λ_j = θ^{−2/d_r}`。
pub fn wavelength_ratio(rope_theta: f64, rope_dim: u32) -> Result<f64, AttentionError> {
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    if rope_theta <= 0.0 {
        return Err(AttentionError::undetermined(format!(
            "rope_theta_invalid: θ={rope_theta} 必须 > 0"
        )));
    }
    Ok(rope_theta.powf(-2.0 / rope_dim as f64))
}

/// 精确混叠集：标准 RoPE 约定（`θ_j = θ^{−2j/d_r}`）下无精确混叠 ⇒ 空集。
pub fn exact_aliases(
    _rope_theta: f64,
    _rope_dim: u32,
    _max_delta: u32,
    _tol: f64,
) -> Result<Vec<u64>, AttentionError> {
    // 定理 1（K3 §1）：标准约定无精确混叠。负结果本身即结论。
    Ok(Vec::new())
}

/// cycles 约定的周期（位置单位）：`2π·factor`。YaRN 缩放因子与 RoPE 谱使用同一 factor。
/// 数学定义唯一来源是公式 `arch_cycles_period`，生产路径经求值器取值。
pub fn cycles_period(rope_dim: u32, yarn_factor: f64) -> Result<f64, AttentionError> {
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    if !yarn_factor.is_finite() || yarn_factor <= 0.0 {
        return Err(AttentionError::undetermined(format!(
            "yarn_factor_invalid: factor={yarn_factor} 必须为正有限"
        )));
    }
    // cycles 约定：θ_j = 1 ⇒ 周期 2π；YaRN 的频率缩放等价于把位置周期乘 factor。
    eval_scalar(
        "arch_cycles_period",
        &[atlas_formula::Value::Scalar(yarn_factor)],
    )
}

/// 缩放 logit 方差 `σ⁴`：数学定义唯一来源是公式 `arch_logit_variance_scaled`，
/// 生产路径经求值器取值。
pub fn logit_variance_scaled(sigma2: f64) -> Result<f64, AttentionError> {
    if sigma2 < 0.0 {
        return Err(AttentionError::missing(format!(
            "sigma2_negative: σ²={sigma2} < 0"
        )));
    }
    eval_scalar(
        "arch_logit_variance_scaled",
        &[atlas_formula::Value::Scalar(sigma2)],
    )
}

/// 未缩放 logit 方差 `d·σ⁴`：数学定义唯一来源是公式 `arch_logit_variance_unscaled`，
/// 生产路径经求值器取值。
pub fn logit_variance_unscaled(sigma2: f64, d: u32) -> Result<f64, AttentionError> {
    if sigma2 < 0.0 {
        return Err(AttentionError::missing(format!(
            "sigma2_negative: σ²={sigma2} < 0"
        )));
    }
    eval_scalar(
        "arch_logit_variance_unscaled",
        &[
            atlas_formula::Value::Scalar(sigma2),
            atlas_formula::Value::Scalar(d as f64),
        ],
    )
}

/// 饱和阈值 `R_sat = ln((n−1)(1−δ)/δ)`：数学定义唯一来源是公式
/// `arch_saturation_threshold`，生产路径经求值器取值。
pub fn saturation_threshold(n: u32, delta: f64) -> Result<f64, AttentionError> {
    if n < 2 {
        return Err(AttentionError::undetermined(format!(
            "n_lt_2: n={n} < 2 ⇒ 单 key 无需饱和判定"
        )));
    }
    if !(0.0 < delta && delta < 1.0) {
        return Err(AttentionError::missing(format!(
            "delta_out_of_range: δ={delta} 必须 ∈ (0,1)"
        )));
    }
    eval_scalar(
        "arch_saturation_threshold",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// 熵下界 `H ≥ ln(1 + (n−1)e^{−R})`：数学定义唯一来源是公式 `arch_entropy_lower_bound`，
/// 生产路径经求值器取值（`n = 1` 时公式自身给出 `ln 1 = 0`，不再手写端点）。
pub fn entropy_lower_bound(n: u32, range: f64) -> Result<f64, AttentionError> {
    if n == 0 {
        return Err(AttentionError::missing("n_zero: n=0 无 softmax"));
    }
    if range < 0.0 {
        return Err(AttentionError::missing(format!(
            "range_negative: R={range} < 0"
        )));
    }
    eval_scalar(
        "arch_entropy_lower_bound",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(range),
        ],
    )
}

/// 线性注意力秩界 `min(d_feat, d_v)`：数学定义唯一来源是公式
/// `arch_linear_attention_rank_bound`，生产路径经求值器取值后回到整数端口。
pub fn rank_bound(d_feat: u32, d_v: u32) -> Result<u32, AttentionError> {
    let value = eval_count(
        "arch_linear_attention_rank_bound",
        &[
            atlas_formula::Value::Scalar(d_feat as f64),
            atlas_formula::Value::Scalar(d_v as f64),
        ],
    )?;
    Ok(value as u32)
}

/// 对偶界平方根 `sqrt(d_feat · d_v)`：数学定义唯一来源是公式
/// `arch_linear_attention_duality_sqrt`，生产路径经求值器取值。
pub fn duality_bound(d_feat: u32, d_v: u32) -> Result<f64, AttentionError> {
    if d_feat == 0 || d_v == 0 {
        return Err(AttentionError::missing(
            "dimension_zero: d_feat / d_v 未声明或为 0",
        ));
    }
    eval_scalar(
        "arch_linear_attention_duality_sqrt",
        &[
            atlas_formula::Value::Scalar(d_feat as f64),
            atlas_formula::Value::Scalar(d_v as f64),
        ],
    )
}

/// GQA 组大小 `g = n_q / n_kv`（要求整除）。
///
/// 这是**整数商 + 整除判定**（结构事实），不是实数闭式读数：实数压缩比由公式
/// `arch_gqa_compression_ratio` 给出（见 [`evaluate_gqa_quotient`]），本函数只负责商结构。
pub fn group_size(n_q: u32, n_kv: u32) -> Result<u32, AttentionError> {
    if n_kv == 0 {
        return Err(AttentionError::missing("n_kv_zero: KV 头数为 0"));
    }
    if n_q == 0 {
        return Err(AttentionError::missing("n_q_zero: 注意力头数为 0"));
    }
    if n_q % n_kv != 0 {
        return Err(AttentionError::undetermined(format!(
            "group_inconsistent: n_q={n_q} 不被 n_kv={n_kv} 整除 ⇒ 商结构未定义（已算出的 n_q/n_kv 保留）"
        )));
    }
    Ok(n_q / n_kv)
}

/// KV cache 字节 / token / layer `= 2·n_kv·d_h·b`：数学定义唯一来源是公式
/// `arch_gqa_kv_cache_bytes`（MHA 等价口径用同一公式喂 `n_q`，即 `arch_gqa_mha_cache_bytes`），
/// 生产路径经求值器取值后回到整数端口。
pub fn kv_cache_bytes(
    n_kv: u32,
    head_dim: u32,
    bytes_per_element: u32,
) -> Result<u64, AttentionError> {
    if bytes_per_element == 0 {
        return Err(AttentionError::missing(
            "bytes_per_element_zero: 每元素字节数为 0",
        ));
    }
    let value = eval_count(
        "arch_gqa_kv_cache_bytes",
        &[
            atlas_formula::Value::Scalar(n_kv as f64),
            atlas_formula::Value::Scalar(head_dim as f64),
            atlas_formula::Value::Scalar(bytes_per_element as f64),
        ],
    )?;
    if value > u64::MAX as f64 {
        return Err(AttentionError::undetermined(format!(
            "kv_cache_bytes_overflow: 字节数 {value} 超出 u64 端口可表示范围"
        )));
    }
    Ok(value as u64)
}

/// MHA 等价 cache 字节 / token / layer `= 2·n_q·d_h·b`：数学定义唯一来源是公式
/// `arch_gqa_mha_cache_bytes`，在 [`evaluate_gqa_quotient`] 里经求值器取值。
fn mha_cache_bytes(
    n_q: u32,
    head_dim: u32,
    bytes_per_element: u32,
) -> Result<u64, AttentionError> {
    let value = eval_count(
        "arch_gqa_mha_cache_bytes",
        &[
            atlas_formula::Value::Scalar(n_q as f64),
            atlas_formula::Value::Scalar(head_dim as f64),
            atlas_formula::Value::Scalar(bytes_per_element as f64),
        ],
    )?;
    if value > u64::MAX as f64 {
        return Err(AttentionError::undetermined(format!(
            "mha_cache_bytes_overflow: 字节数 {value} 超出 u64 端口可表示范围"
        )));
    }
    Ok(value as u64)
}

/// 由架构声明产出 RoPE 谱。
pub fn evaluate_rope_spectrum(
    declaration: &ArchDeclaration,
) -> Result<RopeSpectrum, AttentionError> {
    let rope_theta = declaration.rope_theta.ok_or_else(|| {
        AttentionError::missing("rope_theta_absent: RoPE 基数未声明（不猜默认值）")
    })?;
    let rope_dim = declaration.rope_dim.ok_or_else(|| {
        AttentionError::missing("rope_dim_absent: RoPE 维度未声明")
    })?;
    let waves = wavelengths(rope_theta, rope_dim)?;
    let ratio = wavelength_ratio(rope_theta, rope_dim)?;
    let theta_max = rope_theta_j(rope_theta, rope_dim, rope_dim / 2)?;
    let nyquist = PI;

    let mut spectrum = RopeSpectrum {
        schema: SCHEMA_ROPE_SPECTRUM.into(),
        wavelengths: waves,
        rho_lambda: Some(ratio),
        theta_max: Some(theta_max),
        nyquist: Some(nyquist),
        yarn_wavelengths: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rope_wavelength",
            "source": "formula_derivation",
            "formula_bindings": {},
            "inputs": "declared",
            "literature": ["Su et al. (2024), doi:10.48550/arXiv.2104.09864"],
            "note": "θ_j = θ^{−2j/d_r} 与 λ_j = 2π/θ_j 含变量指数，公式语言未登记，\
                     由本 crate 的纯函数单一实现；Nyquist = π 是常数，不是公式读数",
        }),
    };

    if let Some(yarn) = &declaration.yarn {
        if yarn.factor <= 0.0 {
            spectrum.status = "undetermined".into();
            spectrum.reason = Some(format!(
                "yarn_factor_invalid: factor={} ≤ 0",
                yarn.factor
            ));
        } else {
            // YaRN：波长按 t_j = j/(d_r/2) 插值；简化为基数缩放。
            let scaled = rope_theta * yarn.factor;
            spectrum.yarn_wavelengths = Some(wavelengths(scaled, rope_dim).unwrap_or_default());
        }
    }

    Ok(spectrum)
}

/// 由架构声明产出位置分辨率。
pub fn evaluate_position_resolution(
    declaration: &ArchDeclaration,
) -> Result<PositionResolution, AttentionError> {
    let rope_theta = declaration.rope_theta.ok_or_else(|| {
        AttentionError::missing("rope_theta_absent: RoPE 基数未声明")
    })?;
    let rope_dim = declaration.rope_dim.ok_or_else(|| {
        AttentionError::missing("rope_dim_absent: RoPE 维度未声明")
    })?;
    let aliases = exact_aliases(rope_theta, rope_dim, 0, 1e-12)?;
    let theta_max = rope_theta_j(rope_theta, rope_dim, rope_dim / 2)?;
    let yarn_factor = declaration.yarn.as_ref().map(|yarn| yarn.factor).unwrap_or(1.0);
    Ok(PositionResolution {
        schema: SCHEMA_POSITION_RESOLUTION.into(),
        theta_max: Some(theta_max),
        nyquist: Some(PI),
        exact_alias_set: aliases,
        cycles_period: Some(cycles_period(rope_dim, yarn_factor)?),
        t_res: None,
        min_pairwise_distance: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rope_exact_alias",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "cycles_period": "arch_cycles_period",
            },
            "inputs": "declared",
            "negative_result": "标准 RoPE 约定无精确混叠（定理 1）；混叠只出现在 cycles 约定",
            "note": "theta_max 含变量指数（Rust 单一实现）；exact_alias_set 是定理 1 的负结果（空集），\
                     不是公式读数；Nyquist = π 是常数",
        }),
    })
}

/// 由架构声明产出注意力饱和。
pub fn evaluate_attention_saturation(
    declaration: &ArchDeclaration,
) -> Result<AttentionSaturation, AttentionError> {
    let params = declaration.saturation.as_ref().ok_or_else(|| {
        AttentionError::missing("saturation_absent: (n, δ) 未声明 ⇒ 饱和阈值不产出")
    })?;
    let r_sat = saturation_threshold(params.n, params.delta)?;
    // p_max 界 `1/(1+(n−1)e^{−R_sat})`：数学定义唯一来源是公式 arch_p_max_bound。
    let p_max_bound = eval_scalar(
        "arch_p_max_bound",
        &[
            atlas_formula::Value::Scalar(params.n as f64),
            atlas_formula::Value::Scalar(r_sat),
        ],
    )?;
    let mut formula_bindings = serde_json::Map::new();
    formula_bindings.insert("r_sat".into(), json!("arch_saturation_threshold"));
    formula_bindings.insert("p_max_bound".into(), json!("arch_p_max_bound"));
    let entropy_bound = match &declaration.entropy {
        Some(entropy) => {
            let value = entropy_lower_bound(entropy.n, entropy.range)?;
            formula_bindings.insert(
                "entropy_lower_bound".into(),
                json!("arch_entropy_lower_bound"),
            );
            Some(value)
        }
        None => None,
    };

    Ok(AttentionSaturation {
        schema: SCHEMA_ATTENTION_SATURATION.into(),
        r_sat: Some(r_sat),
        p_max_bound: Some(p_max_bound),
        entropy_lower_bound: entropy_bound,
        logit_variance_scaled: None,
        logit_variance_unscaled: None,
        temperature_t: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "softmax_saturation_threshold",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "inputs": "declared",
            "note": "熵下界只在显式声明 (n, R) 时产出；logit 方差 / 温度未声明不补值。\
                     RoPE 单频角频率含变量指数，公式语言未登记，由本 crate 的纯函数单一实现",
        }),
    })
}

/// 由架构声明产出线性注意力状态。
pub fn evaluate_linear_attention_state(
    declaration: &ArchDeclaration,
) -> Result<LinearAttentionState, AttentionError> {
    let linear = declaration.linear.as_ref().ok_or_else(|| {
        AttentionError::missing("linear_absent: 线性注意力参数未声明")
    })?;
    let rank = rank_bound(linear.key_head_dim, linear.value_head_dim)?;
    let duality = duality_bound(linear.key_head_dim, linear.value_head_dim)?;
    // 状态维数 `n_kv_heads·(d_k·d_v + d_v)`：数学定义唯一来源是公式
    // arch_linear_attention_state_dim，取值后回到整数端口。
    let state_dimension = eval_count(
        "arch_linear_attention_state_dim",
        &[
            atlas_formula::Value::Scalar(linear.num_key_heads as f64),
            atlas_formula::Value::Scalar(linear.key_head_dim as f64),
            atlas_formula::Value::Scalar(linear.value_head_dim as f64),
        ],
    )?;
    Ok(LinearAttentionState {
        schema: SCHEMA_LINEAR_ATTENTION_STATE.into(),
        state_dimension: Some(state_dimension as u64),
        rank_bound: Some(rank),
        duality_bound_sqrt: Some(duality),
        attention_matrix_rank_bound: Some(rank),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "linear_attention_state",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "state_dimension": "arch_linear_attention_state_dim",
                "rank_bound": "arch_linear_attention_rank_bound",
                "attention_matrix_rank_bound": "arch_linear_attention_rank_bound",
                "duality_bound_sqrt": "arch_linear_attention_duality_sqrt",
            },
            "inputs": "declared",
        }),
    })
}

/// 由架构声明产出 GQA 商。
pub fn evaluate_gqa_quotient(
    declaration: &ArchDeclaration,
) -> Result<GqaQuotient, AttentionError> {
    let n_q = declaration.num_attention_heads.ok_or_else(|| {
        AttentionError::missing("num_attention_heads_absent: 注意力头数未声明")
    })?;
    let n_kv = declaration.num_key_value_heads.ok_or_else(|| {
        AttentionError::missing("num_key_value_heads_absent: KV 头数未声明")
    })?;
    let head_dim = declaration.head_dim.ok_or_else(|| {
        AttentionError::missing("head_dim_absent: 头维未声明")
    })?;
    let bytes = declaration.bytes_per_element.ok_or_else(|| {
        AttentionError::missing("bytes_per_element_absent: 每元素字节数未声明")
    })?;

    let mut quotient = GqaQuotient {
        schema: SCHEMA_GQA_QUOTIENT.into(),
        group_size: None,
        quotient_size: Some(n_kv),
        kv_cache_bytes: Some(kv_cache_bytes(n_kv, head_dim, bytes)?),
        mha_cache_bytes: Some(mha_cache_bytes(n_q, head_dim, bytes)?),
        compression_ratio: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "gqa_kv_cache",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "kv_cache_bytes": "arch_gqa_kv_cache_bytes",
                "mha_cache_bytes": "arch_gqa_mha_cache_bytes",
            },
            "formulas": ["arch_gqa_kv_cache_bytes", "arch_gqa_mha_cache_bytes"],
            "inputs": "declared",
            "note": "group_size 是整数商 + 整除判定（结构事实，Rust）；压缩比是实数闭式，\
                     只在商结构成立时由 arch_gqa_compression_ratio 给出",
        }),
    };

    match group_size(n_q, n_kv) {
        Ok(g) => {
            quotient.group_size = Some(g);
            // 压缩比 `n_q/n_kv`：数学定义唯一来源是公式 arch_gqa_compression_ratio。
            quotient.compression_ratio = Some(eval_scalar(
                "arch_gqa_compression_ratio",
                &[
                    atlas_formula::Value::Scalar(n_q as f64),
                    atlas_formula::Value::Scalar(n_kv as f64),
                ],
            )?);
            quotient.provenance["formula_bindings"]["compression_ratio"] =
                json!("arch_gqa_compression_ratio");
            if let Some(formulas) = quotient.provenance["formulas"].as_array_mut() {
                formulas.push(json!("arch_gqa_compression_ratio"));
            }
        }
        Err(error) => {
            quotient.status = "undetermined".into();
            quotient.reason = Some(error.reason().to_string());
        }
    }
    Ok(quotient)
}

/// 序列化用的声明 schema 标识（供 adapter 与测试引用）。
pub fn declaration_schema() -> &'static str {
    SCHEMA_ARCH_DECLARATION
}

#[cfg(test)]
mod tests;

/// 混合 RoPE 谱产物（`atlas.hybrid_rope_spectrum/1`，G1）。
///
/// 每种 layer_type 一份独立谱（波长 / ratio / θ_max），加类型级汇总
/// （逐层加权的最短/最长波长）。**不把两种 RoPE 压成一个读数**——
/// 混合架构的两种类型有不同频率分辨率，压平即丢信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct HybridRopeSpectrum {
    /// 固定为 [`crate::SCHEMA_HYBRID_ROPE_SPECTRUM`]。
    pub schema: String,
    /// 逐类型谱（按 layer_type 名排序，复算稳定）。
    pub variants: Vec<RopeVariantSpectrum>,
    /// 逐层加权的波长范围（按 layer_count 加权；缺 layer_count = 等权）。
    pub weighted_wavelength_range: Option<(f64, f64)>,
    /// 类型数。
    pub n_variants: usize,
    /// 状态（任一类型参数非法 ⇒ `undetermined` 且 reason 具名）。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 一种 attention 类型的 RoPE 谱。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct RopeVariantSpectrum {
    /// attention 类型名。
    pub layer_type: String,
    /// 各频率对的波长（降序）。
    pub wavelengths: Vec<f64>,
    /// 波长比 `ρ_λ = θ^{2/d_r}`。
    pub rho_lambda: f64,
    /// 最大频率对应角频率 `θ_max`。
    pub theta_max: f64,
    /// 部分旋转因子（缺省 1.0）。
    pub partial_rotary_factor: f64,
    /// 有效 RoPE 维度（`partial_rotary_factor × rope_dim`，向下取偶）。
    pub effective_rope_dim: u32,
    /// 该类型层数（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_count: Option<u32>,
}

/// 混合架构声明的自洽核：类型名非空、θ>0、d_r 偶、因子 ∈ (0,1]、类型名不重复。
pub fn hybrid_rope_violations(declaration: &ArchDeclaration) -> Vec<String> {
    let mut out = Vec::new();
    let Some(variants) = &declaration.hybrid_rope else {
        return out;
    };
    if variants.is_empty() {
        out.push("hybrid_rope 为空：声明了字段就必须至少一种类型".into());
        return out;
    }
    let mut seen = std::collections::BTreeSet::new();
    for (index, variant) in variants.iter().enumerate() {
        let label = format!("hybrid_rope[{index}]({})", variant.layer_type);
        if variant.layer_type.trim().is_empty() {
            out.push(format!("{label}: layer_type 为空"));
        }
        if !seen.insert(variant.layer_type.as_str()) {
            out.push(format!("{label}: layer_type 重复"));
        }
        if !variant.rope_theta.is_finite() || variant.rope_theta <= 0.0 {
            out.push(format!("{label}: rope_theta={} 非有限或 ≤ 0", variant.rope_theta));
        }
        if let Some(factor) = variant.partial_rotary_factor {
            if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
                out.push(format!("{label}: partial_rotary_factor={factor} ∉ (0,1]"));
            }
        }
        let dim = variant.rope_dim.or(declaration.rope_dim);
        match dim {
            None => out.push(format!("{label}: rope_dim 未声明（类型级与全局都没有）")),
            Some(dim) if dim == 0 || dim % 2 != 0 => {
                out.push(format!("{label}: rope_dim={dim} 为 0 或奇数"))
            }
            Some(_) => {}
        }
    }
    // layer_types 序列（若声明）必须引用已声明的类型。
    if let Some(layer_types) = &declaration.layer_types {
        if layer_types.is_empty() {
            out.push("layer_types 为空：声明了字段就不能是空序列".into());
        }
        for (index, layer_type) in layer_types.iter().enumerate() {
            if !variants.iter().any(|variant| &variant.layer_type == layer_type) {
                out.push(format!(
                    "layer_types[{index}]=`{layer_type}` 不在 hybrid_rope 声明的类型里"
                ));
            }
        }
    }
    out
}

/// 由混合声明产出逐类型 RoPE 谱（G1 的核心读数）。
pub fn evaluate_hybrid_rope_spectrum(
    declaration: &ArchDeclaration,
) -> Result<HybridRopeSpectrum, AttentionError> {
    let violations = hybrid_rope_violations(declaration);
    if !violations.is_empty() {
        return Err(AttentionError::undetermined(violations.join("; ")));
    }
    let variants = declaration
        .hybrid_rope
        .as_ref()
        .ok_or_else(|| AttentionError::missing(
            "hybrid_rope_absent: 混合 RoPE 未声明（问混合谱必须声明 hybrid_rope）",
        ))?;

    let mut variant_spectra = Vec::with_capacity(variants.len());
    let mut weighted_min = 0.0f64;
    let mut weighted_max = 0.0f64;
    let mut weight_sum = 0.0f64;

    for variant in variants {
        let dim = variant
            .rope_dim
            .or(declaration.rope_dim)
            .ok_or_else(|| AttentionError::missing(
                "rope_dim_absent: 类型级与全局 rope_dim 都未声明",
            ))?;
        let factor = variant.partial_rotary_factor.unwrap_or(1.0);
        let effective = effective_rope_dim(dim, factor)?;
        let waves = wavelengths(variant.rope_theta, effective)?;
        let ratio = wavelength_ratio(variant.rope_theta, effective)?;
        let theta_max = rope_theta_j(variant.rope_theta, effective, effective / 2)?;
        let weight = variant.layer_count.unwrap_or(1) as f64;
        weighted_min += waves.iter().cloned().fold(f64::INFINITY, f64::min) * weight;
        weighted_max += waves.iter().cloned().fold(f64::NEG_INFINITY, f64::max) * weight;
        weight_sum += weight;
        variant_spectra.push(RopeVariantSpectrum {
            layer_type: variant.layer_type.clone(),
            wavelengths: waves,
            rho_lambda: ratio,
            theta_max,
            partial_rotary_factor: factor,
            effective_rope_dim: effective,
            layer_count: variant.layer_count,
        });
    }
    variant_spectra.sort_by(|left, right| left.layer_type.cmp(&right.layer_type));

    Ok(HybridRopeSpectrum {
        schema: crate::SCHEMA_HYBRID_ROPE_SPECTRUM.into(),
        weighted_wavelength_range: Some((weighted_min / weight_sum, weighted_max / weight_sum)),
        n_variants: variant_spectra.len(),
        variants: variant_spectra,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rope_wavelength_per_layer_type",
            "source": "formula_derivation",
            "inputs": "declared",
            "literature": ["Su et al. (2024), doi:10.48550/arXiv.2104.09864"],
            "note": "每种 layer_type 独立 λ_j = 2π/θ^{−2j/d_r}；不把混合 RoPE 压成单读数；\
                     加权范围按 layer_count（缺省等权）",
        }),
    })
}

/// 有效 RoPE 维度：`partial_rotary_factor × d_r`，向下取偶数（奇数 ⇒ 配对未定义）。
pub fn effective_rope_dim(rope_dim: u32, factor: f64) -> Result<u32, AttentionError> {
    if rope_dim == 0 || rope_dim % 2 != 0 {
        return Err(AttentionError::undetermined(format!(
            "rope_dim={rope_dim} 为 0 或奇数（频率配对未定义）"
        )));
    }
    if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
        return Err(AttentionError::undetermined(format!(
            "partial_rotary_factor={factor} ∉ (0,1]"
        )));
    }
    let raw = (rope_dim as f64 * factor).floor() as u32;
    let effective = raw - (raw % 2);
    if effective == 0 {
        return Err(AttentionError::undetermined(format!(
            "partial_rotary_factor={factor} × rope_dim={rope_dim} 的有效维度为 0"
        )));
    }
    Ok(effective)
}

/// 注意力输出门控读数（`atlas.attention_output_gate/1`，G2）。
///
/// Spark2_5 的 head-wise attention output gating：`sigmoid(g_proj(h))` 在每个头
/// 输出合并前施加逐头门控。它改变的是**有效头数**与**输出熵的容量上界**——
/// 门关闭的头等价于死头。本读数只算**结构性容量**（从声明的头数与门投影存在性），
/// 不执行前向、不读门权重。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AttentionOutputGate {
    /// 固定为 [`crate::SCHEMA_ATTENTION_OUTPUT_GATE`]。
    pub schema: String,
    /// 是否声明了 head-wise 门控。
    pub gate_declared: bool,
    /// 头数 `n_q`（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_heads: Option<u32>,
    /// 头维 `d_h`（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    /// 门投影参数量（`n_q × d_h`；SwiGLU 前的门是逐头标量时 = `n_q`）。
    ///
    /// 门粒度由调用方声明（`gate_granularity`：`per_head_scalar` = n_q，
    /// `per_head_vector` = n_q × d_h）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_parameters: Option<u64>,
    /// 相对每层注意力输出的参数占比（`gate_parameters / (4·d_hidden·n_q)`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_parameter_share: Option<f64>,
    /// 有效头数上界（= n_q；门关闭的头等价死头，实测需前向）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_head_upper_bound: Option<u32>,
    /// 状态。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 门粒度词表（调用方声明；不猜）。
pub const GATE_GRANULARITIES: [&str; 2] = ["per_head_scalar", "per_head_vector"];

/// 由架构声明 + 门声明产出门控读数（G2）。
///
/// `gate_declared` 与 `gate_granularity` 由调用方声明——Atlas 不按架构名推断
/// 门的存在（五禁止 #4：隐形硬编码）。
pub fn evaluate_attention_output_gate(
    declaration: &ArchDeclaration,
    gate_declared: bool,
    gate_granularity: &str,
) -> Result<AttentionOutputGate, AttentionError> {
    if !GATE_GRANULARITIES.contains(&gate_granularity) {
        return Err(AttentionError::undetermined(format!(
            "gate_granularity `{gate_granularity}` 不在词表 {:?}",
            GATE_GRANULARITIES
        )));
    }
    if !gate_declared {
        return Ok(AttentionOutputGate {
            schema: crate::SCHEMA_ATTENTION_OUTPUT_GATE.into(),
            gate_declared: false,
            num_heads: declaration.num_attention_heads,
            head_dim: declaration.head_dim,
            gate_parameters: None,
            gate_parameter_share: None,
            effective_head_upper_bound: None,
            status: "missing".into(),
            reason: Some("gate_not_declared: 未声明 head-wise 输出门控（不按架构名推断）".into()),
            provenance: json!({
                "estimator": "attention_output_gate_capacity",
                "source": "declared",
                "inputs": "declared",
            }),
        });
    }
    let num_heads = declaration.num_attention_heads.ok_or_else(|| {
        AttentionError::missing("num_attention_heads_absent: 门控读数需要头数声明")
    })?;
    let head_dim = declaration.head_dim.ok_or_else(|| {
        AttentionError::missing("head_dim_absent: 门控读数需要头维声明")
    })?;
    let hidden = declaration.hidden_size.ok_or_else(|| {
        AttentionError::missing("hidden_size_absent: 门控读数需要隐藏维声明（参数占比的分母）")
    })?;
    let gate_parameters: u64 = match gate_granularity {
        "per_head_scalar" => num_heads as u64,
        _ => num_heads as u64 * head_dim as u64,
    };
    // 注意力输出投影参数量 `n_q·d_h × d_hidden`（q/k/v/o 中的 o_proj）。
    let attn_output_parameters = num_heads as u64 * head_dim as u64 * hidden as u64;
    Ok(AttentionOutputGate {
        schema: crate::SCHEMA_ATTENTION_OUTPUT_GATE.into(),
        gate_declared: true,
        num_heads: Some(num_heads),
        head_dim: Some(head_dim),
        gate_parameters: Some(gate_parameters),
        gate_parameter_share: Some(gate_parameters as f64 / attn_output_parameters as f64),
        effective_head_upper_bound: Some(num_heads),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "attention_output_gate_capacity",
            "source": "declared",
            "inputs": "declared",
            "note": "只算结构容量；门关闭的头等价死头，实测有效头数需前向（L2/L3）",
        }),
    })
}
