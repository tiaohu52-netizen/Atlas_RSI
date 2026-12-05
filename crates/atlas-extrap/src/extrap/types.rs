//! 外推声明与三类产物读数的类型契约。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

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
    /// 窗内质量（测试侧）：测试长度下落在前 `D` 个位置的注意力质量，与训练侧同口径。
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
    /// 最后一个频率（索引最大）的逐频率拉伸比。
    pub stretch_last: f64,
    /// 逐频率拉伸比的最小值。
    pub stretch_min: f64,
    /// 逐频率拉伸比的最大值。
    pub stretch_max: f64,
    /// 几何平均拉伸（数值）。
    pub geo_mean_stretch: f64,
    /// 闭式几何平均（PI = s，NTK = √s；YaRN 无闭式 ⇒ `None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_mean_closed_form: Option<f64>,
    /// 初始可判别性斜率（基 / 拉伸后）。
    pub initial_slope_base: f64,
    /// 拉伸后的频率范数 `√(Σ θ'_j²)`，即 `Δ→0` 处的可判别性斜率。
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

