//! 长度外推的注意力衰减与分布位移（K 系列 K71 裁决接入）。
//!
//! K71 的裁决是 `边`：对象是「ALiBi 的几何衰减梯（斜率、半质量距离、饱和长度、截断几何熵 /
//! 窗内质量）、RoPE 族外推的谱拉伸与可判别性位移、以及『RoPE 族在 iid 零模型下无编码决定的衰减』
//! 这一负结果」这组闭式函数。本模块把裁决落成：
//!
//! - 一份**外推声明** [`LengthExtrapolation`]（L0）与三份产物
//!   （[`AlibiDecay`] / [`RopeExtrapolation`] / [`AttentionLengthShift`]）；
//! - 一个 estimator 词表项：`length_extrapolation_shift`（与 `numeric_reduction`（K0）、
//!   `analytic_null_model`（K9）、`analytic_moe_load`（K69）、`local_rademacher`（K83）分列）；
//! - 三态 [`ExtrapError`]。
//!
//! # 零模型、零 payload
//!
//! 输入是 K3 已接入的架构声明字段（`n_heads` / `rope_theta` / `rope_dim` / YaRN 参数）
//! 加上**外推声明**（`method` / `l_train` / `l_test` / `eps_sat` / `window`）。
//! 本模块不读任何权重 payload，不加载任何模型，不执行前向。
//!
//! # 诚实边界
//!
//! `d` 奇 ⇒ `undetermined(rope_dim_odd)`；`b ≤ 0` / `b = 1` ⇒ `undetermined(degenerate_spectrum)`；
//! `s ≤ 0` ⇒ `undetermined(nonpositive_scale)`；NTK `d ≤ 2` ⇒ `undetermined(ntk_requires_d_gt_2)`；
//! `L_test < L_train` ⇒ `undetermined(not_extrapolation)`；YaRN `β_fast ≤ β_slow` ⇒
//! `undetermined(beta_order)`；真实模型的距离衰减 ⇒ `needs_backend`（负结果：零模型下
//! `Var(q·R(Δ)k) = d·σ⁴` 与 Δ 无关）。
//!
//! # 公式单一实现
//!
//! 可登记的标量闭式子集经 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式：
//! 均匀零模型熵 / 窗内质量 / TV（`length_null_entropy` / `length_null_mass` / `length_tv_null`）、
//! PI 与 NTK 的闭式几何平均拉伸（`length_geo_mean_stretch_pi` / `length_geo_mean_stretch_ntk`）、
//! 零模型分数方差 `d·σ⁴`（复用 K3 已登记的 `arch_logit_variance_unscaled`，不重复登记同义公式）。
//!
//! **仍然只能落在 Rust 的量**（`atlas-formula/tests/extrap.rs` 钉住未登记）：ALiBi 斜率
//! `2^{−8h/n}`、截断几何的 `r^Δ` 族（`E[Δ]` / `H` / `M(D)` / `D_{1/2}` / `L_sat` / TV）、
//! RoPE 的 `θ_j = b^{−2j/d}` 与 NTK/YaRN 逐频率拉伸（变量指数）、可判别性
//! `d(Δ) = 2√(Σ sin²(θ_jΔ/2))`（`sin` + 逐元素平方求和）、`L_sat` 的 `ceil`（语言无该内核）。
//! 这些是**唯一实现**，不是影子算式；`length_half_mass_asymptotic` 是 `i→∞` 端点，
//! 本 crate 报有限 `i` 的 `D_{1/2}`，不拿端点公式冒充。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ALIBI_DECAY, SCHEMA_ATTENTION_LENGTH_SHIFT, SCHEMA_ROPE_EXTRAPOLATION};

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ExtrapError> {
    atlas_compute::eval_scalar(name, args).map_err(ExtrapError::from)
}

impl From<atlas_compute::ExecFailure> for ExtrapError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ExtrapError::Undetermined(failure.reason().to_string())
    }
}

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum ExtrapError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 前提不成立（已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 权重或 L2 一次长上下文前向。
    NeedsBackend(String),
}

impl ExtrapError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        ExtrapError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        ExtrapError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        ExtrapError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            ExtrapError::Missing(reason)
            | ExtrapError::Undetermined(reason)
            | ExtrapError::NeedsBackend(reason) => reason,
        }
    }
}

/// 外推方法。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExtrapolationMethod {
    /// 不外推。
    None,
    /// Position Interpolation（均匀压缩）。
    Pi,
    /// NTK-aware scaling。
    Ntk,
    /// YaRN（带 ramp 的分段拉伸）。
    Yarn,
    /// ALiBi（加性偏置）。
    Alibi,
}

impl ExtrapolationMethod {
    /// 解析声明值。
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "pi" => Some(Self::Pi),
            "ntk" => Some(Self::Ntk),
            "yarn" => Some(Self::Yarn),
            "alibi" => Some(Self::Alibi),
            _ => None,
        }
    }
}

/// 外推声明（`atlas.length_extrapolation/1`，L0 声明对象）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LengthExtrapolation {
    /// 外推方法。
    pub method: String,
    /// 训练长度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l_train: Option<u32>,
    /// 测试长度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l_test: Option<u32>,
    /// 拉伸比 `= l_test/l_train`（可声明或由两者推导）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// ALiBi 饱和阈值 `ε`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps_sat: Option<f64>,
    /// 质量窗 `D`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    /// 头数（K3 架构声明字段）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_heads: Option<u32>,
    /// RoPE 基数 `b`（K3 架构声明字段）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    /// RoPE 维数 `d`（偶数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dim: Option<u32>,
    /// YaRN `beta_fast`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta_fast: Option<f64>,
    /// YaRN `beta_slow`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta_slow: Option<f64>,
    /// 可判别性扫描的距离格。
    #[serde(default)]
    pub deltas: Vec<f64>,
}

/// ALiBi 衰减读数（产物 `atlas.alibi_decay/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AlibiDecay {
    /// 产物 schema 标识。
    pub schema: String,
    /// 逐头斜率 `m_h = 2^{−8h/n}`。
    pub slopes: Vec<f64>,
    /// 逐头半质量距离。
    pub half_mass_distance: Vec<f64>,
    /// 逐头饱和长度。
    pub saturation_length: Vec<u32>,
    /// 训练长度下的截断几何熵。
    pub entropy_train: Vec<f64>,
    /// 测试长度下的截断几何熵。
    pub entropy_test: Vec<f64>,
    /// 窗内质量（训练 / 测试）。
    pub mass_within_window_train: Vec<f64>,
    pub mass_within_window_test: Vec<f64>,
    /// 逐头 TV 位移。
    pub tv_shift: Vec<f64>,
    /// 熵位移 `H_test − H_train`。
    pub delta_entropy: Vec<f64>,
    /// 总可达 `Σ_h Δ_{1/2}(h)`。
    pub total_reach: f64,
    /// 达到质量窗的头数。
    pub heads_reaching_window: u32,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// RoPE 外推读数（产物 `atlas.rope_extrapolation/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RopeExtrapolation {
    /// 产物 schema 标识。
    pub schema: String,
    /// 拉伸后的角频率 `θ'_j`。
    pub thetas_scaled: Vec<f64>,
    /// 拉伸后的波长 `λ'_j = 2π/θ'_j`。
    pub wavelengths_scaled: Vec<f64>,
    /// 逐频率拉伸比的首 / 末 / 最小 / 最大值。
    pub stretch_first: f64,
    pub stretch_last: f64,
    pub stretch_min: f64,
    pub stretch_max: f64,
    /// 几何平均拉伸（数值）。
    pub geo_mean_stretch: f64,
    /// 闭式几何平均（PI = s，NTK = √s；YaRN 无闭式 ⇒ `None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_mean_closed_form: Option<f64>,
    /// 初始可判别性斜率（基 / 拉伸后）。
    pub initial_slope_base: f64,
    pub initial_slope_scaled: f64,
    /// 可判别性网格。
    pub discriminability_grid: Vec<DiscriminabilityPoint>,
    /// 最近 pair 距离 `{N, d_base, d_scaled}`。
    pub min_pairwise_distance: MinPairwiseDistance,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 可判别性网格点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiscriminabilityPoint {
    /// 距离 `Δ`。
    pub delta: f64,
    /// 基可判别性 `d(Δ)`。
    pub d_base: f64,
    /// 拉伸后可判别性 `d'(Δ)`。
    pub d_scaled: f64,
    /// 比值。
    pub ratio: f64,
}

/// 最近 pair 距离。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MinPairwiseDistance {
    /// 扫描的 `Δ` 个数。
    pub n: u32,
    /// 基可判别性最小值。
    pub d_base: f64,
    /// 拉伸后可判别性最小值。
    pub d_scaled: f64,
}

/// 注意力长度位移读数（产物 `atlas.attention_length_shift/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttentionLengthShift {
    /// 产物 schema 标识。
    pub schema: String,
    /// 逐头 TV 位移。
    pub tv_shift: Vec<f64>,
    /// 均匀零模型 TV 参照。
    pub tv_null: f64,
    /// 逐头熵位移。
    pub entropy_shift: Vec<f64>,
    /// 逐头质量位移。
    pub mass_shift: Vec<f64>,
    /// 零模型参照。
    pub null_reference: NullReference,
    /// 逐头饱和判定。
    pub saturation_verdict: Vec<SaturationVerdict>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 零模型参照（均匀注意力）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullReference {
    /// 训练长度熵 `ln L_train`。
    pub h_train: f64,
    /// 测试长度熵 `ln L_test`。
    pub h_test: f64,
    /// 训练窗内质量。
    pub m_train: f64,
    /// 测试窗内质量。
    pub m_test: f64,
    /// TV 参照。
    pub tv: f64,
}

/// 逐头饱和判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SaturationVerdict {
    /// 头号（1 起）。
    pub head: u32,
    /// 饱和长度 `L_sat`。
    pub l_sat: u32,
    /// 是否饱和。
    pub saturated: bool,
}

/// ALiBi 斜率梯 `m_h = 2^{−8h/n}`，`h = 1..n`。
pub fn alibi_slopes(n_heads: u32) -> Result<Vec<f64>, ExtrapError> {
    if n_heads == 0 {
        return Err(ExtrapError::undetermined("n_heads_zero: 头数必须 ≥ 1"));
    }
    Ok((1..=n_heads)
        .map(|h| 2.0f64.powf(-8.0 * h as f64 / n_heads as f64))
        .collect())
}

/// 截断几何分布的 `r = e^{−m}`。
fn geo_r(m: f64) -> Result<f64, ExtrapError> {
    if !(m > 0.0 && m.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "m_invalid: m={m} 必须为正有限"
        )));
    }
    Ok((-m).exp())
}

/// `r^k`，用 `exp(−m·k)` 防止下溢路径上的精度损失。
fn geo_pow(r: f64, m: f64, k: f64) -> f64 {
    let _ = r;
    (-m * k).exp()
}

/// 截断几何均值距离 `E[Δ] = [r − (i+1)r^{i+1} + i·r^{i+2}]/[(1−r)(1−r^{i+1})]`。
pub fn truncated_geometric_mean(m: f64, i: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    if i < 0.0 {
        return Err(ExtrapError::undetermined("i_negative: 末位置 i ≥ 0"));
    }
    let ri1 = geo_pow(r, m, i + 1.0);
    let ri2 = geo_pow(r, m, i + 2.0);
    let numerator = r - (i + 1.0) * ri1 + i * ri2;
    let denominator = (1.0 - r) * (1.0 - ri1);
    if denominator == 0.0 {
        return Err(ExtrapError::undetermined(
            "geometric_degenerate: 分母为 0（m 过小导致抵消）",
        ));
    }
    Ok(numerator / denominator)
}

/// 截断几何熵 `H = −ln(1−r) − ln(r)·E[Δ] + ln(1−r^{i+1})`。
pub fn truncated_geometric_entropy(m: f64, i: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    let mean = truncated_geometric_mean(m, i)?;
    let ri1 = geo_pow(r, m, i + 1.0);
    Ok(-(1.0 - r).ln() - r.ln() * mean + (1.0 - ri1).ln())
}

/// 窗内质量 `M(D) = (1−r^{D+1})/(1−r^{i+1})`。
pub fn truncated_geometric_mass(m: f64, i: f64, d: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    if d < 0.0 {
        return Err(ExtrapError::undetermined("d_negative: 质量窗 D ≥ 0"));
    }
    let rd1 = geo_pow(r, m, d + 1.0);
    let ri1 = geo_pow(r, m, i + 1.0);
    Ok((1.0 - rd1) / (1.0 - ri1))
}

/// 半质量距离 `D_{1/2} = −ln((1+r^{i+1})/2)/m − 1`。
pub fn half_mass_distance(m: f64, i: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    let ri1 = geo_pow(r, m, i + 1.0);
    Ok(-((1.0 + ri1) / 2.0).ln() / m - 1.0)
}

/// 饱和长度 `L_sat = ceil(ln(2/ε)/m) − 1`。
pub fn saturation_length(m: f64, eps: f64) -> Result<u32, ExtrapError> {
    geo_r(m)?;
    if !(eps > 0.0 && eps < 2.0) {
        return Err(ExtrapError::undetermined(format!(
            "eps_out_of_range: ε={eps} 不在 (0,2)"
        )));
    }
    Ok(((2.0f64 / eps).ln() / m).ceil() as u32 - 1)
}

/// 训练/测试分布位移 `TV = 2(r^{i_t+1} − r^{i_x+1})/(1−r^{i_x+1})`。
pub fn tv_shift(m: f64, l_train: f64, l_test: f64) -> Result<f64, ExtrapError> {
    let r = geo_r(m)?;
    if l_train < 0.0 || l_test < 0.0 {
        return Err(ExtrapError::undetermined("length_negative: 长度必须 ≥ 0"));
    }
    let rt1 = geo_pow(r, m, l_train + 1.0);
    let rx1 = geo_pow(r, m, l_test + 1.0);
    Ok(2.0 * (rt1 - rx1) / (1.0 - rx1))
}

/// 零模型（均匀注意力）熵 `ln L`：数学定义唯一来源是公式 `length_null_entropy`，
/// 生产路径经求值器取值。
pub fn null_entropy(l: f64) -> Result<f64, ExtrapError> {
    if l <= 0.0 {
        return Err(ExtrapError::undetermined("length_nonpositive: L 必须为正"));
    }
    eval_scalar("length_null_entropy", &[atlas_formula::Value::Scalar(l)])
}

/// 零模型窗内质量 `(D+1)/L`：数学定义唯一来源是公式 `length_null_mass`，
/// 生产路径经求值器取值。
pub fn null_mass(d: f64, l: f64) -> Result<f64, ExtrapError> {
    if l <= 0.0 {
        return Err(ExtrapError::undetermined("length_nonpositive: L 必须为正"));
    }
    if d < 0.0 {
        return Err(ExtrapError::undetermined("d_negative: 质量窗 D ≥ 0"));
    }
    eval_scalar(
        "length_null_mass",
        &[
            atlas_formula::Value::Scalar(d),
            atlas_formula::Value::Scalar(l),
        ],
    )
}

/// 零模型 TV `2(1 − L_t/L_x)`：数学定义唯一来源是公式 `length_tv_null`，
/// 生产路径经求值器取值。
pub fn null_tv(l_train: f64, l_test: f64) -> Result<f64, ExtrapError> {
    if l_train <= 0.0 || l_test <= 0.0 {
        return Err(ExtrapError::undetermined("length_nonpositive: L 必须为正"));
    }
    eval_scalar(
        "length_tv_null",
        &[
            atlas_formula::Value::Scalar(l_train),
            atlas_formula::Value::Scalar(l_test),
        ],
    )
}

/// RoPE 基角频率 `θ_j = b^{−2j/d}`，`j = 0..d/2−1`。
pub fn rope_thetas(b: f64, d: u32) -> Result<Vec<f64>, ExtrapError> {
    if d == 0 || d % 2 != 0 {
        return Err(ExtrapError::undetermined(format!(
            "rope_dim_odd: d={d} 必须是正偶数"
        )));
    }
    if !(b > 0.0 && b != 1.0 && b.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "degenerate_spectrum: b={b} 必须为正且 ≠ 1"
        )));
    }
    let pairs = d / 2;
    Ok((0..pairs)
        .map(|j| b.powf(-2.0 * j as f64 / d as f64))
        .collect())
}

/// 波长 `λ_j = 2π/θ_j`。
pub fn rope_wavelengths(thetas: &[f64]) -> Vec<f64> {
    thetas.iter().map(|theta| 2.0 * std::f64::consts::PI / theta).collect()
}

/// PI 拉伸 `θ'_j = θ_j / s`。
pub fn pi_thetas(thetas: &[f64], scale: f64) -> Result<Vec<f64>, ExtrapError> {
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "nonpositive_scale: s={scale} 必须为正有限"
        )));
    }
    Ok(thetas.iter().map(|theta| theta / scale).collect())
}

/// NTK-aware 拉伸 `θ'_j = θ_j·s^{−2j/(d−2)}`。
pub fn ntk_thetas(thetas: &[f64], d: u32, scale: f64) -> Result<Vec<f64>, ExtrapError> {
    if d <= 2 {
        return Err(ExtrapError::undetermined(format!(
            "ntk_requires_d_gt_2: d={d} ≤ 2"
        )));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "nonpositive_scale: s={scale} 必须为正有限"
        )));
    }
    Ok(thetas
        .iter()
        .enumerate()
        .map(|(j, theta)| theta * scale.powf(-2.0 * j as f64 / (d - 2) as f64))
        .collect())
}

/// YaRN 拉伸 `θ'_j = θ_j·[(1−γ_j)/s + γ_j]`，`γ_j = ramp(L_train/λ_j; β_slow, β_fast)`。
pub fn yarn_thetas(
    thetas: &[f64],
    wavelengths: &[f64],
    scale: f64,
    l_train: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Result<Vec<f64>, ExtrapError> {
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(ExtrapError::undetermined(format!(
            "nonpositive_scale: s={scale} 必须为正有限"
        )));
    }
    if !(beta_fast > beta_slow) {
        return Err(ExtrapError::undetermined(format!(
            "beta_order: β_fast={beta_fast} 必须 > β_slow={beta_slow}"
        )));
    }
    if !(l_train > 0.0) {
        return Err(ExtrapError::missing(
            "l_train: YaRN 需要训练长度（ramp 的自变量）",
        ));
    }
    Ok(thetas
        .iter()
        .zip(wavelengths.iter())
        .map(|(theta, lambda)| {
            let x = l_train / lambda;
            let gamma = ((x - beta_slow) / (beta_fast - beta_slow)).clamp(0.0, 1.0);
            theta * ((1.0 - gamma) / scale + gamma)
        })
        .collect())
}

/// 初始可判别性斜率 `S = sqrt(Σ θ_j²)`。
pub fn initial_slope(thetas: &[f64]) -> f64 {
    thetas.iter().map(|theta| theta * theta).sum::<f64>().sqrt()
}

/// 成对可判别性 `d(Δ) = 2·sqrt(Σ sin²(θ_jΔ/2))`。
pub fn discriminability(thetas: &[f64], delta: f64) -> f64 {
    let sum: f64 = thetas
        .iter()
        .map(|theta| (theta * delta / 2.0).sin().powi(2))
        .sum();
    2.0 * sum.sqrt()
}

/// 零模型分数方差 `Var(q·R(Δ)k) = d·σ⁴`（**与 Δ 无关**，负结果）。
///
/// 数学定义唯一来源是公式 `arch_logit_variance_unscaled`（K3 已登记的同一个闭式 `d·σ⁴`，
/// 公式库全局唯一；本 crate 不再抄一份算式，也不重复登记第二条同义公式）。
pub fn zero_model_score_variance(d: f64, sigma2: f64) -> Result<f64, ExtrapError> {
    if d < 0.0 || sigma2 < 0.0 {
        return Err(ExtrapError::undetermined(
            "variance_invalid: d 与 σ² 必须非负",
        ));
    }
    eval_scalar(
        "arch_logit_variance_unscaled",
        &[
            atlas_formula::Value::Scalar(sigma2),
            atlas_formula::Value::Scalar(d),
        ],
    )
}

/// 由外推声明产出 ALiBi 衰减读数。
pub fn evaluate_alibi_decay(
    declaration: &LengthExtrapolation,
) -> Result<AlibiDecay, ExtrapError> {
    let method = ExtrapolationMethod::parse(&declaration.method)
        .ok_or_else(|| ExtrapError::undetermined(format!("method_unknown: {}", declaration.method)))?;
    if !matches!(method, ExtrapolationMethod::Alibi) {
        return Err(ExtrapError::undetermined(format!(
            "method_not_alibi: {} 不产 ALiBi 衰减读数",
            declaration.method
        )));
    }
    let n_heads = declaration
        .n_heads
        .ok_or_else(|| ExtrapError::missing("n_heads: ALiBi 需要头数"))?;
    let eps = declaration
        .eps_sat
        .ok_or_else(|| ExtrapError::missing("eps_sat: ALiBi 需要饱和阈值 ε"))?;
    let l_train = declaration
        .l_train
        .ok_or_else(|| ExtrapError::missing("l_train: ALiBi 需要训练长度"))?;
    let l_test = declaration
        .l_test
        .ok_or_else(|| ExtrapError::missing("l_test: ALiBi 需要测试长度"))?;
    if l_test < l_train {
        return Err(ExtrapError::undetermined(format!(
            "not_extrapolation: L_test={l_test} < L_train={l_train}"
        )));
    }
    let window = declaration.window.ok_or_else(|| {
        ExtrapError::missing("window: ALiBi 需要质量窗 D（heads_reaching_window 用）")
    })?;
    let slopes = alibi_slopes(n_heads)?;
    let mut half_mass = Vec::with_capacity(n_heads as usize);
    let mut l_sat = Vec::with_capacity(n_heads as usize);
    let mut h_train = Vec::with_capacity(n_heads as usize);
    let mut h_test = Vec::with_capacity(n_heads as usize);
    let mut m_train = Vec::with_capacity(n_heads as usize);
    let mut m_test = Vec::with_capacity(n_heads as usize);
    let mut tv = Vec::with_capacity(n_heads as usize);
    for &m in &slopes {
        half_mass.push(half_mass_distance(m, l_train as f64)?);
        l_sat.push(saturation_length(m, eps)?);
        h_train.push(truncated_geometric_entropy(m, l_train as f64)?);
        h_test.push(truncated_geometric_entropy(m, l_test as f64)?);
        m_train.push(truncated_geometric_mass(m, l_train as f64, window as f64)?);
        m_test.push(truncated_geometric_mass(m, l_test as f64, window as f64)?);
        tv.push(tv_shift(m, l_train as f64, l_test as f64)?);
    }
    let total_reach = half_mass.iter().sum();
    let heads_reaching = m_test
        .iter()
        .filter(|&&mass| mass >= 0.5)
        .count() as u32;
    Ok(AlibiDecay {
        schema: SCHEMA_ALIBI_DECAY.into(),
        delta_entropy: h_test
            .iter()
            .zip(h_train.iter())
            .map(|(a, b)| a - b)
            .collect(),
        slopes,
        half_mass_distance: half_mass,
        saturation_length: l_sat,
        entropy_train: h_train,
        entropy_test: h_test,
        mass_within_window_train: m_train,
        mass_within_window_test: m_test,
        tv_shift: tv,
        total_reach,
        heads_reaching_window: heads_reaching,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "length_extrapolation_shift",
            "source": "declared_inputs",
            "formula_bindings": {},
            "formulas": [],
            "note": "显式声明上的闭式算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     ALiBi 全部逐头量（斜率 2^{−8h/n}、r^Δ 截断几何的 E[Δ]/H/M(D)/D_{1/2}/L_sat/TV）\
                     含变量指数，公式语言未登记（atlas-formula/tests/extrap.rs 钉住），由本 crate 单一实现；\
                     length_half_mass_asymptotic 只是 i→∞ 端点，本读数不报它，故不列为绑定",
        }),
    })
}

/// 由外推声明产出 RoPE 外推读数。
pub fn evaluate_rope_extrapolation(
    declaration: &LengthExtrapolation,
) -> Result<RopeExtrapolation, ExtrapError> {
    let method = ExtrapolationMethod::parse(&declaration.method)
        .ok_or_else(|| ExtrapError::undetermined(format!("method_unknown: {}", declaration.method)))?;
    let b = declaration
        .rope_theta
        .ok_or_else(|| ExtrapError::missing("rope_theta: RoPE 需要基数 b"))?;
    let d = declaration
        .rope_dim
        .ok_or_else(|| ExtrapError::missing("rope_dim: RoPE 需要维数 d"))?;
    let l_train = declaration
        .l_train
        .ok_or_else(|| ExtrapError::missing("l_train: RoPE 外推需要训练长度"))?;
    let l_test = declaration
        .l_test
        .ok_or_else(|| ExtrapError::missing("l_test: RoPE 外推需要测试长度"))?;
    if l_test < l_train {
        return Err(ExtrapError::undetermined(format!(
            "not_extrapolation: L_test={l_test} < L_train={l_train}"
        )));
    }
    let scale = match declaration.scale {
        Some(scale) => scale,
        None => l_test as f64 / l_train as f64,
    };
    let thetas = rope_thetas(b, d)?;
    let wavelengths = rope_wavelengths(&thetas);
    let scaled: Vec<f64> = match method {
        ExtrapolationMethod::None => thetas.clone(),
        ExtrapolationMethod::Pi => pi_thetas(&thetas, scale)?,
        ExtrapolationMethod::Ntk => ntk_thetas(&thetas, d, scale)?,
        ExtrapolationMethod::Yarn => {
            let beta_fast = declaration
                .beta_fast
                .ok_or_else(|| ExtrapError::missing("beta_fast: YaRN 需要 β_fast"))?;
            let beta_slow = declaration
                .beta_slow
                .ok_or_else(|| ExtrapError::missing("beta_slow: YaRN 需要 β_slow"))?;
            yarn_thetas(&thetas, &wavelengths, scale, l_train as f64, beta_fast, beta_slow)?
        }
        ExtrapolationMethod::Alibi => {
            return Err(ExtrapError::undetermined(
                "method_not_rope: alibi 不产 RoPE 谱读数",
            ))
        }
    };
    let scaled_wavelengths = rope_wavelengths(&scaled);
    let stretches: Vec<f64> = thetas
        .iter()
        .zip(scaled.iter())
        .map(|(base, new)| base / new)
        .collect();
    let stretch_first = stretches.first().copied().unwrap_or(1.0);
    let stretch_last = stretches.last().copied().unwrap_or(1.0);
    let stretch_min = stretches.iter().copied().fold(f64::INFINITY, f64::min);
    let stretch_max = stretches.iter().copied().fold(0.0f64, f64::max);
    let log_sum: f64 = stretches.iter().map(|value| value.ln()).sum();
    let geo_mean = (log_sum / stretches.len() as f64).exp();
    // 闭式几何平均：PI = s、NTK = √s（K71 定理 4，与 d 无关）；数学定义唯一来源是公式
    // length_geo_mean_stretch_pi / length_geo_mean_stretch_ntk。YaRN 无闭式 ⇒ None。
    let mut formula_bindings = serde_json::Map::new();
    let geo_mean_closed_form = match method {
        ExtrapolationMethod::Pi => {
            formula_bindings.insert(
                "geo_mean_closed_form".into(),
                json!("length_geo_mean_stretch_pi"),
            );
            Some(eval_scalar(
                "length_geo_mean_stretch_pi",
                &[atlas_formula::Value::Scalar(scale)],
            )?)
        }
        ExtrapolationMethod::Ntk => {
            formula_bindings.insert(
                "geo_mean_closed_form".into(),
                json!("length_geo_mean_stretch_ntk"),
            );
            Some(eval_scalar(
                "length_geo_mean_stretch_ntk",
                &[atlas_formula::Value::Scalar(scale)],
            )?)
        }
        _ => None,
    };
    let slope_base = initial_slope(&thetas);
    let slope_scaled = initial_slope(&scaled);
    let deltas = if declaration.deltas.is_empty() {
        vec![1.0, 2.0, 4.0, 8.0, 16.0]
    } else {
        declaration.deltas.clone()
    };
    let mut grid = Vec::with_capacity(deltas.len());
    for &delta in &deltas {
        let base = discriminability(&thetas, delta);
        let new = discriminability(&scaled, delta);
        grid.push(DiscriminabilityPoint {
            delta,
            d_base: base,
            d_scaled: new,
            ratio: if base == 0.0 { 1.0 } else { new / base },
        });
    }
    let mut min_base = f64::INFINITY;
    let mut min_scaled = f64::INFINITY;
    for &delta in &deltas {
        min_base = min_base.min(discriminability(&thetas, delta));
        min_scaled = min_scaled.min(discriminability(&scaled, delta));
    }

    Ok(RopeExtrapolation {
        schema: SCHEMA_ROPE_EXTRAPOLATION.into(),
        thetas_scaled: scaled,
        wavelengths_scaled: scaled_wavelengths,
        stretch_first,
        stretch_last,
        stretch_min,
        stretch_max,
        geo_mean_stretch: geo_mean,
        geo_mean_closed_form,
        initial_slope_base: slope_base,
        initial_slope_scaled: slope_scaled,
        discriminability_grid: grid,
        min_pairwise_distance: MinPairwiseDistance {
            n: deltas.len() as u32,
            d_base: min_base,
            d_scaled: min_scaled,
        },
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "length_extrapolation_shift",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "note": "显式声明上的闭式算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     只有闭式几何平均（PI = s / NTK = √s）进了公式；θ_j = b^{−2j/d}、\
                     NTK/YaRN 逐频率拉伸、可判别性 d(Δ)=2√(Σ sin²(θ_jΔ/2)) 含变量指数与 sin，\
                     公式语言未登记（atlas-formula/tests/extrap.rs 钉住），由本 crate 单一实现",
        }),
    })
}

/// 由外推声明产出注意力长度位移读数（ALiBi 逐头 + 零模型参照）。
pub fn evaluate_length_shift(
    declaration: &LengthExtrapolation,
) -> Result<AttentionLengthShift, ExtrapError> {
    let l_train = declaration
        .l_train
        .ok_or_else(|| ExtrapError::missing("l_train: 长度位移需要训练长度"))?;
    let l_test = declaration
        .l_test
        .ok_or_else(|| ExtrapError::missing("l_test: 长度位移需要测试长度"))?;
    if l_test < l_train {
        return Err(ExtrapError::undetermined(format!(
            "not_extrapolation: L_test={l_test} < L_train={l_train}"
        )));
    }
    let window = declaration
        .window
        .ok_or_else(|| ExtrapError::missing("window: 长度位移需要质量窗 D"))?;
    let decay = evaluate_alibi_decay(declaration)?;
    let h_train = null_entropy(l_train as f64)?;
    let h_test = null_entropy(l_test as f64)?;
    let m_train = null_mass(window as f64, l_train as f64)?;
    let m_test = null_mass(window as f64, l_test as f64)?;
    let tv = null_tv(l_train as f64, l_test as f64)?;
    let entropy_shift = decay.entropy_test.iter().zip(decay.entropy_train.iter())
        .map(|(a, b)| a - b)
        .collect();
    let mass_shift = decay
        .mass_within_window_test
        .iter()
        .zip(decay.mass_within_window_train.iter())
        .map(|(a, b)| a - b)
        .collect();
    let saturation_verdict = decay
        .slopes
        .iter()
        .enumerate()
        .map(|(idx, _)| {
            // 复用 evaluate_alibi_decay 用显式 ε 算出的饱和长度；不再对 ε 做隐式默认。
            let sat = decay.saturation_length[idx];
            SaturationVerdict {
                head: idx as u32 + 1,
                l_sat: sat,
                saturated: l_train >= sat,
            }
        })
        .collect();

    Ok(AttentionLengthShift {
        schema: SCHEMA_ATTENTION_LENGTH_SHIFT.into(),
        tv_shift: decay.tv_shift.clone(),
        tv_null: tv,
        entropy_shift,
        mass_shift,
        null_reference: NullReference {
            h_train,
            h_test,
            m_train,
            m_test,
            tv,
        },
        saturation_verdict,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "length_extrapolation_shift",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "tv_null": "length_tv_null",
                "null_reference.h_train": "length_null_entropy",
                "null_reference.h_test": "length_null_entropy",
                "null_reference.m_train": "length_null_mass",
                "null_reference.m_test": "length_null_mass",
            },
            "formulas": ["length_tv_null", "length_null_entropy", "length_null_mass"],
            "note": "显式声明上的闭式算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     逐头 TV / 熵位移 / 质量位移来自 ALiBi 截断几何（变量指数 r^Δ），\
                     公式语言未登记，由本 crate 单一实现；length_half_mass_asymptotic 是 i→∞ 端点，\
                     本读数报的是有限 i 的 D_{1/2}，不冒充该公式的取值",
        }),
    })
}

