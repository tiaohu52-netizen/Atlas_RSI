//! 方法敏感性契约。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use super::identity::{NumberRef};

/// 一条观测在某个维度上取的值。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DimensionVariant {
    /// 维度名（`alignment` / `window` / `probe` / 任意自报名）。
    pub dimension: String,
    /// 该维度的取值（`next_token` / `double_shift` / 任意自报名）。
    pub value: String,
}

/// 方法协议声明的一个维度。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MethodDimension {
    /// 维度名。
    pub name: String,
    /// 测量方声明的 variant 清单；为空表示只按实际出现的取值归组。
    #[serde(default)]
    pub variants: Vec<String>,
}

/// 测量方法协议：有哪些维度、哪些 variant、哪些控制必须做。
///
/// 结论标签由测量方声明，`declared_tolerance` 也由测量方声明；Atlas 不从数值里生成
/// 阈值，也不用它来决定 `sensitive`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MethodProtocol {
    /// 契约 id；必须是 `atlas.method_protocol/1`。
    pub schema: String,
    /// 协议 id。
    pub id: String,
    /// 声明的维度与 variant。
    #[serde(default)]
    pub dimensions: Vec<MethodDimension>,
    /// 必须执行的控制名；每条观测都要声明它做了哪些。
    #[serde(default)]
    pub required_controls: Vec<String>,
    /// 声明容差；只用于报告数值跨度是否越界，不参与判定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_tolerance: Option<NumberRef>,
}

/// 方法网格里的一次观测。
///
/// `conclusion` 是**测量方声明的结论标签**，Atlas 只比较标签，不从 `value` 造结论。
/// `value` 可以缺失——不是每条观测都有数，缺失不用 0 冒充。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MethodObservation {
    /// 观测 id。
    pub id: String,
    /// 各维度取值；同一维度重复出现是声明错误。
    #[serde(default)]
    pub variant: Vec<DimensionVariant>,
    /// 这条观测所读的统计量 id。
    pub statistic: String,
    /// 读数；没有就留空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 测量方声明的结论标签；缺失即无法比较。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conclusion: Option<String>,
    /// 这条观测实际执行过的控制名。
    #[serde(default)]
    pub controls: Vec<String>,
}

/// `envelope.sensitivity` 的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SensitivityRequest {
    /// 契约 id；必须是 `atlas.sensitivity_request/1`。
    pub schema: String,
    /// 请求 id。
    pub id: String,
    /// 方法协议。
    pub protocol: MethodProtocol,
    /// 观测清单。
    #[serde(default)]
    pub observations: Vec<MethodObservation>,
}
/// 一个可比组：固定其他维度，只在 `dimension` 上取到多个 variant。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ComparisonGroup {
    /// 被变化的维度。
    pub dimension: String,
    /// 固定住的其他维度取值。
    #[serde(default)]
    pub held: Vec<DimensionVariant>,
    /// 组内出现的 variant（字典序）。
    #[serde(default)]
    pub variants: Vec<String>,
    /// 组内出现的结论标签（字典序）。
    #[serde(default)]
    pub labels: Vec<String>,
    /// 组内结论标签是否不一致。
    pub flipped: bool,
}

/// 一个没被采到的 cell：协议声明过的 variant 在某组里缺席。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MissingCell {
    /// 维度名。
    pub dimension: String,
    /// 缺席的 variant。
    pub variant: String,
    /// 该组固定住的其他维度取值。
    #[serde(default)]
    pub held: Vec<DimensionVariant>,
}

/// 一条观测缺少某个必需控制。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ControlGap {
    /// 观测 id。
    pub observation: String,
    /// 缺少的控制名。
    pub control: String,
}

/// 一个可比组内的数值跨度。
///
/// **只报告，不据此下结论**：`status` 与 `flips` 都不读这些数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValueSpread {
    /// 被变化的维度。
    pub dimension: String,
    /// 固定住的其他维度取值。
    #[serde(default)]
    pub held: Vec<DimensionVariant>,
    /// 组内最小读数。
    pub min_value: f64,
    /// 组内最大读数。
    pub max_value: f64,
    /// 极差。
    pub range: f64,
    /// 是否超过协议声明容差；协议没声明容差时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beyond_declared_tolerance: Option<bool>,
}

/// `envelope.sensitivity` 的判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SensitivityStatus {
    /// 至少一个可比组的结论标签翻转。
    Sensitive,
    /// 每个维度都有可比组、无翻转、cell 齐全、控制齐全。
    Stable,
    /// 一个可比组都没有（每个维度都不足两个 variant）。
    Untested,
    /// 缺结论标签 / 缺必需控制 / 存在 singleton 维度 / 有缺失 cell。
    Undetermined,
}

/// `envelope.sensitivity` 的产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MethodSensitivity {
    /// 复算依据：方法维度、变体、必需控制与声明的结论标签。
    pub request: SensitivityRequest,
    /// 契约 id；必须是 `atlas.method_sensitivity/1`。
    pub schema: String,
    /// 产物 id。
    pub id: String,
    /// 被检查的协议 id。
    pub protocol: String,
    /// 判定。
    pub status: SensitivityStatus,
    /// 出现结论翻转的维度名。
    #[serde(default)]
    pub flips: Vec<String>,
    /// 判定原因；每条判定都必须可读出为什么。
    #[serde(default)]
    pub reasons: Vec<String>,
    /// 全部可比组。
    #[serde(default)]
    pub groups: Vec<ComparisonGroup>,
    /// 找不到可比组的维度（不足两个 variant）。
    #[serde(default)]
    pub untested_dimensions: Vec<String>,
    /// 协议声明过但没有观测的 cell。
    #[serde(default)]
    pub missing_cells: Vec<MissingCell>,
    /// 缺少必需控制的观测。
    #[serde(default)]
    pub control_gaps: Vec<ControlGap>,
    /// 数值跨度报告；不参与判定。
    #[serde(default)]
    pub spreads: Vec<ValueSpread>,
    /// 这份产物不主张的东西。
    pub caveat: String,
    /// 判定消费了哪些声明。
    pub provenance: Value,
}
