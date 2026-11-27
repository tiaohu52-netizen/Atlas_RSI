//! 误差预算的输入/输出类型。
//!
//! 不确定性口径直接沿用 `atlas-compute` 的 [`Uncertainty`]（同一套 `Sd` / `Interval`
//! / `Quantiles` / `External`），本 crate 不另立字段。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub use atlas_compute::Uncertainty;

/// 调用方声明的一条误差分量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ErrorComponent {
    /// 分量名（在预算内唯一）。
    pub name: String,
    /// 分量种类；开放词表（`measurement` / `sampling` / `numerical` /
    /// `model_randomness` / `unidentifiable` / `missing` / 任意）。
    pub kind: String,
    /// 该分量作用于哪些名字（输入名或推导节点输出名）。
    #[serde(default)]
    pub applies_to: Vec<String>,
    /// 定量声明；缺省 = 没有可传播的数值不确定性（不编造）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 该分量能否进数值组合。`Some(false)` = 不可组合（如不可识别的语义缺口、
    /// 外部不确定性），它进 `excluded` / `unidentifiable`，不许被折进区间。
    /// 未声明 = 有数值声明就可组合。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combinable: Option<bool>,
    /// 定性等级（来自调用方声明的 `qualitative_scale`；没有分布时用它）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualitative: Option<String>,
    /// 分布声明：只有声明了分布族与覆盖倍数，才允许把标准差换成区间。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution: Option<DistributionDecl>,
    /// 分位数边界：声明用哪两个分位当区间端点（不声明就不取）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantile_bounds: Option<QuantileBounds>,
    /// 假设声明（线性化范围、近似条件等）。
    #[serde(default)]
    pub assumptions: Vec<String>,
    /// 溯源（哪个测量/哪次采样/哪个数值配置）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
}

/// 分布声明（数据）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DistributionDecl {
    /// 分布族（`normal` / `bootstrap` / `empirical` / 任意声明值）。
    pub family: String,
    /// 覆盖倍数：区间 = 值 ± multiplier × 标准差。未声明就不许从 sd 推区间。
    pub multiplier: f64,
    /// 该倍数的依据。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
}

/// 分位数边界声明（数据）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct QuantileBounds {
    /// 作下界的分位键。
    pub low: String,
    /// 作上界的分位键。
    pub high: String,
}

/// 成对相关系数声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorrelationDecl {
    /// 左名字。
    pub left: String,
    /// 右名字。
    pub right: String,
    /// 相关系数（必须在 `[-1, 1]`）。
    pub coefficient: f64,
    /// 依据（协方差来源、共享样本、同一后端……）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
}

/// 一个输入：值 + 单位 + 挂在它身上的分量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputDecl {
    /// 输入名（在预算内唯一，也是公式形参名）。
    pub name: String,
    /// 值；缺失不补 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 单位标签（`atlas-core` 的开放单位）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 作用于该输入的分量名。
    #[serde(default)]
    pub components: Vec<String>,
}

/// 推导 DAG 的一个节点。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DerivationNode {
    /// 节点 id（也是公式名）。
    pub id: String,
    /// 公式源：`formula id(a: scalar, b: scalar) -> scalar = …`。
    ///
    /// 区间与导数都由 `atlas-formula` 沿这棵 AST 推出；本 crate 不按算子名分支。
    pub formula: String,
    /// 输出单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 依赖的名字（输入名或其它节点 id）；只用于定序与检查。
    #[serde(default)]
    pub depends: Vec<String>,
}

/// 请求（`atlas.error_budget_request/1`）：`uncertainty.declare` 与
/// `uncertainty.propagate` 共用。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ErrorBudgetRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 预算 id。
    pub id: String,
    /// 目标量名（通常是某个推导节点的输出）。
    pub target: String,
    /// 输入声明。
    #[serde(default)]
    pub inputs: Vec<InputDecl>,
    /// 推导 DAG。
    #[serde(default)]
    pub derivation: Vec<DerivationNode>,
    /// 误差分量。
    #[serde(default)]
    pub components: Vec<ErrorComponent>,
    /// 相关性声明（未声明即不假设独立）。
    #[serde(default)]
    pub correlations: Vec<CorrelationDecl>,
    /// 额外公式源（被节点调用的辅助定义；数据）。
    #[serde(default)]
    pub formula_sources: Vec<String>,
    /// 定性等级刻度（有序，由调用方声明；本组件不自带「高/中/低」表）。
    #[serde(default)]
    pub qualitative_scale: Vec<String>,
    /// 适用域。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一条具名预算缺陷。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetIssue {
    /// 机器可读码：`missing_component` / `independence_not_declared` /
    /// `no_distribution` / `not_analyzable` / `unit_mismatch` / `cycle` / …
    pub code: String,
    /// 位置。
    pub path: String,
    /// 说明。
    pub message: String,
    /// 解锁条件。
    pub unlock: String,
}

impl BudgetIssue {
    /// 构造一条缺陷。
    pub fn new(
        code: impl Into<String>,
        path: impl Into<String>,
        message: impl Into<String>,
        unlock: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            path: path.into(),
            message: message.into(),
            unlock: unlock.into(),
        }
    }
}

/// 一条贡献（某个分量对目标量的量级贡献）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Contribution {
    /// 名字（分量名或输入/节点名）。
    pub name: String,
    /// 分量种类回显。
    pub kind: String,
    /// 一阶贡献量级 `|∂f/∂x|·σ`；不可算时为 `None`（不编造）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<f64>,
    /// 占总方差的比例；只在方差可算时给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share: Option<f64>,
    /// 依据说明。
    pub basis: String,
}

/// 区间记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IntervalRecord {
    /// 下界。
    pub low: f64,
    /// 上界。
    pub high: f64,
    /// 单位回显。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 得到该区间的方法（`ast_interval` / `declared_interval_bounds` / …）。
    pub method: String,
    /// 方法成立所需的假设（未声明的假设不会出现在这里）。
    #[serde(default)]
    pub assumptions: Vec<String>,
}

/// 分布记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DistributionRecord {
    /// 分布族（来自声明）。
    pub family: String,
    /// 组合标准差；未声明相关性时是 `None`，不给伪值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd: Option<f64>,
    /// 对任意相关结构都成立的标准差上界（Minkowski）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_upper_bound: Option<f64>,
    /// 覆盖水平（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<f64>,
    /// 方法。
    pub method: String,
}

/// 未计入项。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExcludedTerm {
    /// 名字。
    pub name: String,
    /// 为什么没进组合。
    pub reason: String,
}

/// 误差预算（`atlas.error_budget/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ErrorBudget {
    /// 契约标识。
    pub schema: String,
    /// 预算 id。
    pub id: String,
    /// 目标量名。
    pub target: String,
    /// 状态：`combined` / `partial` / `undetermined` / `declared` / `invalid`。
    pub status: String,
    /// 目标值（由 DAG 求值；缺输入不补 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 组合区间。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<IntervalRecord>,
    /// 组合分布。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution: Option<DistributionRecord>,
    /// 定性等级组合（只有声明了刻度时才可能给出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qualitative: Option<String>,
    /// 主导来源（只有贡献量级可算时才给）。
    #[serde(default)]
    pub dominant: Vec<String>,
    /// 主导来源不可判定时点名原因。
    #[serde(default)]
    pub dominant_unknown: Vec<String>,
    /// 逐条贡献。
    #[serde(default)]
    pub contributions: Vec<Contribution>,
    /// 未计入项。
    #[serde(default)]
    pub excluded: Vec<ExcludedTerm>,
    /// 没有声明任何误差分量的名字。
    #[serde(default)]
    pub missing_components: Vec<String>,
    /// 不可识别项。
    #[serde(default)]
    pub unidentifiable: Vec<String>,
    /// 精确性声明：`not_exact` / `bounded` / `exact_within_declared_inputs`。
    pub precision_claim: String,
    /// 相关性口径：`declared` / `not_assumed`（缺声明时绝不假设独立）。
    pub independence: String,
    /// 缺相关性的具体名字对。
    #[serde(default)]
    pub undeclared_pairs: Vec<String>,
    /// 适用域回显。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability: Option<String>,
    /// 具名缺陷。
    #[serde(default)]
    pub issues: Vec<BudgetIssue>,
    /// 结论边界。
    pub claim_boundary: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 解释产物（`atlas.uncertainty_explanation/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UncertaintyExplanation {
    /// 契约标识。
    pub schema: String,
    /// 被解释的预算 id。
    pub budget: String,
    /// 状态回显。
    pub status: String,
    /// 人话逐条说明。
    pub items: Vec<String>,
    /// 主导来源回显。
    pub dominant: Vec<String>,
    /// 未计入项回显。
    pub excluded: Vec<String>,
    /// 解锁条件（补什么才能收紧）。
    pub unlocks: Vec<String>,
    /// 说明本产物不改变任何数值。
    pub note: String,
}

/// 名字 → 分量的索引。
pub(crate) fn component_index(
    components: &[ErrorComponent],
) -> BTreeMap<String, Vec<&ErrorComponent>> {
    let mut index: BTreeMap<String, Vec<&ErrorComponent>> = BTreeMap::new();
    for component in components {
        index.entry(component.name.clone()).or_default().push(component);
        for target in &component.applies_to {
            index.entry(target.clone()).or_default().push(component);
        }
    }
    index
}
