//! 契约类型与视图常量：请求 / 报告数据模型与三态错误。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 视图：只看前沿与宽度。
pub const VIEW_FRONTIER: &str = "frontier";
/// 视图：只看反链与链分解。
pub const VIEW_ANTICHAIN: &str = "antichain";
/// 视图：只看逐对支配关系。
pub const VIEW_DOMINANCE: &str = "dominance";
/// 视图：完整报告。
pub const VIEW_STRUCTURE: &str = "structure";

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum OrderError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要上游读数或后端。
    NeedsBackend(String),
}

impl OrderError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        OrderError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        OrderError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        OrderError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            OrderError::Missing(reason)
            | OrderError::Undetermined(reason)
            | OrderError::NeedsBackend(reason) => reason,
        }
    }
}

/// 一条轴的声明。**没有任何默认值**：方向、量子必须逐项给出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AxisDecl {
    /// 轴标识（调用方命名；内核只用于寻址与报告）。
    pub id: String,
    /// 方向：`"max"` / `"min"`。
    pub direction: String,
    /// 分辨率量子，必须有限且 `> 0`。
    pub quantum: f64,
    /// 单位标识（原样进报告；内核不做单位换算）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// 一条轴读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReadingDecl {
    /// 轴标识。
    pub axis: String,
    /// 读数值。
    pub value: f64,
    /// 口径摘要（上游算好的 digest；内核只判字符串相等）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caliber: Option<String>,
}

/// 一个候选。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CandidateDecl {
    /// 候选 id。
    pub id: String,
    /// 逐轴读数（缺项 = 该轴不在该候选的剖面里，是 scope 边界，不是缺口）。
    #[serde(default)]
    pub readings: Vec<ReadingDecl>,
}

/// 请求（输入端口 `atlas.order_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OrderRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 预算 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 轴声明（非空、id 唯一）。
    pub axes: Vec<AxisDecl>,
    /// 候选集。
    #[serde(default)]
    pub candidates: Vec<CandidateDecl>,
    /// 切片枚举预算（轴子集 × 口径分组的总数上限）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slices: Option<u32>,
    /// 全局传递性三元组检查预算（`n^3` 上限）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_budget: Option<u32>,
    /// 可选参照（原样进 provenance）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Value>,
}

/// 一对候选的序关系。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PairReport {
    /// 左候选 id。
    pub left: String,
    /// 右候选 id。
    pub right: String,
    /// `dominates` / `dominated_by` / `tradeoff` / `indifferent` / `undetermined`。
    pub relation: String,
    /// 参与比较的公共轴。
    #[serde(default)]
    pub shared_axes: Vec<String>,
    /// 左严格更优的轴。
    #[serde(default)]
    pub left_better: Vec<String>,
    /// 右严格更优的轴。
    #[serde(default)]
    pub right_better: Vec<String>,
    /// 具名缺口（非有限读数、口径不等）。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 只在左剖面出现的轴（scope 边界，不是缺口）。
    #[serde(default)]
    pub left_only: Vec<String>,
    /// 只在右剖面出现的轴。
    #[serde(default)]
    pub right_only: Vec<String>,
    /// 是否存在真实缺口（为真时结论是条件结论）。
    pub conditional: bool,
}

/// 一个切片（轴子集 × 口径向量）的序报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SliceReport {
    /// 轴 id。
    pub axes: Vec<String>,
    /// 与 `axes` 一一对应的口径摘要。
    pub calibers: Vec<String>,
    /// 成员候选 id。
    pub members: Vec<String>,
    /// 极大元（前沿）。
    pub front: Vec<String>,
    /// 宽度 = 最大反链 = 最小链分解数。
    pub width: usize,
    /// 最大反链证书。
    pub antichain: Vec<String>,
    /// 最小链分解。
    pub chains: Vec<Vec<String>>,
    /// Mirsky 分层（每层都是反链）。
    pub layers: Vec<Vec<String>>,
    /// 高度 = 最长链长度。
    pub height: usize,
    /// 一个线性扩展。
    pub linear_extension: Vec<String>,
    /// 是否坍缩成一个同格等价类。
    pub collapsed_into_one_indifference_class: bool,
}

/// 读数（产物 `atlas.order_report/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OrderReport {
    /// 产物 schema 标识。
    pub schema: String,
    /// 视图回显。
    pub view: String,
    /// `ready` / `partial` / `undetermined`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 轴声明回显。
    #[serde(default)]
    pub axes: Vec<AxisDecl>,
    /// 候选数。
    pub candidate_count: usize,
    /// 全局极大元（前沿；只依赖一对一比较，不需要传递性）。
    #[serde(default)]
    pub front: Vec<String>,
    /// 所有关系都无真实缺口的极大元。
    #[serde(default)]
    pub front_certain: Vec<String>,
    /// 宽度（只在有序结论的子结构上；切片宽度的最大值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_known_only: Option<usize>,
    /// 宽度（含孤立候选；孤立点与一切不可比，可加入任何反链）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_including_isolated: Option<usize>,
    /// 因缺读数而孤立的候选。
    #[serde(default)]
    pub isolated: Vec<String>,
    /// 主切片的最大反链。
    #[serde(default)]
    pub antichain: Vec<String>,
    /// 主切片的最小链分解。
    #[serde(default)]
    pub chains: Vec<Vec<String>>,
    /// 主切片的 Mirsky 分层。
    #[serde(default)]
    pub layers: Vec<Vec<String>>,
    /// 主切片的高度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<usize>,
    /// 主切片的线性扩展。
    #[serde(default)]
    pub linear_extension: Vec<String>,
    /// 逐对关系。
    #[serde(default)]
    pub pairwise: Vec<PairReport>,
    /// 切片报告。
    #[serde(default)]
    pub slices: Vec<SliceReport>,
    /// 全局传递性是否已检查。
    pub transitivity_checked: bool,
    /// 全局关系是否构成偏序（未检查时为 `None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_partial_order: Option<bool>,
    /// 传递性反例 witness 三元组。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transitivity_witness: Option<Vec<String>>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 因预算未枚举的轴子集数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_slices: Option<usize>,
    /// 输入来源与级别。
    pub provenance: Value,
}
