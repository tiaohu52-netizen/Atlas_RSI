//! 曲率谱 / 稳定域 / 收敛率 / Adam 预条件的声明与产物契约类型。

use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(feature = "schema")]
use schemars::JsonSchema;

/// 曲率区间 `{mu, L}`（强凸常数与光滑常数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CurvatureBounds {
    /// 强凸常数 `mu > 0`。
    pub mu: f64,
    /// 光滑常数 `L >= mu`。
    pub l: f64,
}

/// Adam 参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AdamParams {
    /// 一阶动量系数。
    pub beta1: f64,
    /// 二阶动量系数。
    pub beta2: f64,
    /// 数值稳定项 `ε`（缺失 ⇒ `missing`）。
    pub epsilon: f64,
}

/// 曲率谱 / 区间声明（`atlas.curvature_spectrum/1`，L0 对象）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CurvatureSpectrum {
    /// 固定为 [`crate::SCHEMA_CURVATURE_SPECTRUM`]。
    pub schema: String,
    /// 显式谱 `λ_i`（与 `bounds` 二选一，缺失 ⇒ `missing`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambdas: Option<Vec<f64>>,
    /// 曲率区间 `{mu, L}`（与 `lambdas` 二选一）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<CurvatureBounds>,
    /// 递推形式（`gd` / `heavy_ball` / `nesterov` / `adam_diag` / `declared`）；数据，不是算子分支。
    pub recurrence_form: String,
    /// 步长 `η`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<f64>,
    /// 动量系数 `β`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// Adam 参数（`adam_diag` 时必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam: Option<AdamParams>,
    /// 线性化有效性假设声明（`true` / `false` / `"unknown"`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linearization_valid: Option<bool>,
}

/// 稳定域判定产物（`atlas.update_stability/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct UpdateStability {
    /// 固定为 [`crate::SCHEMA_UPDATE_STABILITY`]。
    pub schema: String,
    /// 是否稳定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable: Option<bool>,
    /// 到最近边界的距离。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// 是否落在临界边界上。
    pub critical: bool,
    /// Jury 条件（逐条）。
    #[serde(default)]
    pub jury_conditions: Vec<JuryCondition>,
    /// `ready` / `marginal` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源；不写「来自模型测量」。
    pub provenance: Value,
}

/// 一条 Jury 条件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct JuryCondition {
    /// 条件 id。
    pub id: String,
    /// 是否成立。
    pub holds: bool,
}

/// 最优参数 `(eta*, beta*, rate*)`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct OptimalParams {
    /// 最优步长。
    pub eta: f64,
    /// 最优动量。
    pub beta: f64,
    /// 最优率。
    pub rate: f64,
}

/// 收敛率产物（`atlas.convergence_rate/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ConvergenceRate {
    /// 固定为 [`crate::SCHEMA_CONVERGENCE_RATE`]。
    pub schema: String,
    /// 谱半径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    /// 达成目标率的步长窗口 `[lo, hi]`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_window: Option<[f64; 2]>,
    /// 最优参数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal: Option<OptimalParams>,
    /// 各模半径与 `rho*` 的最大偏差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flatness_dev: Option<f64>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 有效增益曲线上的一个点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct GainPoint {
    /// 曲率 `λ`。
    pub lambda: f64,
    /// 有效增益 `g_eff`。
    pub gain: f64,
}

/// Adam 预条件扭曲产物（`atlas.adam_precondition/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AdamPrecondition {
    /// 固定为 [`crate::SCHEMA_ADAM_PRECONDITION`]。
    pub schema: String,
    /// 有效增益曲线。
    #[serde(default)]
    pub gain_curve: Vec<GainPoint>,
    /// 有效条件数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_eff: Option<f64>,
    /// 噪声球半径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_ball_radius: Option<f64>,
    /// 原点是否局部稳定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_stable: Option<bool>,
    /// 半饱和曲率 `ε/|e|`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_saturation_lambda: Option<f64>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

